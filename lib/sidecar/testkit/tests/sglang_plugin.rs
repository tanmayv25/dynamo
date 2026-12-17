// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SGLang plugin as a host drives it, against the fake SGLang server: the time budget of
//! `connect`, what a `connect` that fails or is dropped leaves running, `close` and the drop
//! of a connection, the KV event sources of the entry, the abort of a call, and the conformance
//! suite of a plugin.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::connection::{EnginePlugin, EngineTarget, HostKind, KvEventSource};
use dynamo_backend_common::host::accept::accept;
use dynamo_backend_common::host::hosted::connect_with_limit;
use dynamo_backend_common::host::limits::CONNECT_TIMER_MARGIN;
use dynamo_backend_common::host::report::{CapabilityReport, OnOff};
use dynamo_backend_common::testing::{
    ConformanceMode, mock_context, run_plugin_conformance, token_call, tokens_serving,
};
use dynamo_backend_common::{
    AsyncEngineContext, BackendError, DisaggregationMode, ErrorType, FinishReason, WorkerConfig,
};
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
use dynamo_sglang::{GrpcEndpoint, SglangEngineOptions, SglangPlugin};
use dynamo_sidecar_testkit::bounded;
use dynamo_sidecar_testkit::control::Controller;
use dynamo_sidecar_testkit::fixtures::{Outputs, request};
use futures::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::time::Instant;

#[allow(dead_code)]
mod support;

use support::sglang::Fixture;
use support::{DiscoveryFixture, FixtureConfig, ProcessFixture, SidecarFixture};

/// The tasks of this test's runtime that have not ended. The fake SGLang server runs on a
/// runtime of its own, so these are the tasks of the plugin and of the test.
fn alive_tasks() -> usize {
    tokio::runtime::Handle::current()
        .metrics()
        .num_alive_tasks()
}

/// Wait until the runtime has no more tasks than `baseline`: each task that the plugin
/// started has ended. The wait is shorter than the limit of [`bounded`], so that a task that
/// stays gives the count of this function and not the text of that limit.
async fn nothing_left_running(baseline: usize) {
    let ended = tokio::time::timeout(Duration::from_secs(5), async {
        while alive_tasks() > baseline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        ended.is_ok(),
        "{} tasks are alive, and {baseline} were before the connect",
        alive_tasks()
    );
}

/// The number of tasks once it does not change: a `connect` that returned can still have
/// tasks that end, for the channel of its first discovery.
async fn settled_tasks() -> usize {
    bounded("the tasks of the connect settle", async {
        loop {
            let before = alive_tasks();
            tokio::time::sleep(Duration::from_millis(200)).await;
            if alive_tasks() == before {
                return before;
            }
        }
    })
    .await
}

/// A call context with the request id `id`.
fn context(id: &str) -> Arc<dyn AsyncEngineContext> {
    Context::with_id_and_metadata((), id.to_string(), BTreeMap::new()).context()
}

/// An HTTP server that answers each request with 503, as a native HTTP server that never
/// becomes ready does.
async fn unready_http() -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            tokio::spawn(async move {
                let mut request = [0_u8; 1024];
                let _ = socket.read(&mut request).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
            });
        }
    });
    (port, server)
}

/// The budget of `connect` is the smaller one of the startup deadline of the transport and
/// the limit of the target. The native HTTP readiness wait uses what is left of it, so
/// `connect` returns with gRPC only before the timer of the host, which would end it with an
/// error.
#[tokio::test]
async fn connect_returns_inside_its_budget_with_grpc_only_when_native_http_is_never_ready() {
    bounded(
        "connect with a native HTTP server that is never ready",
        async {
            let (port, unready) = unready_http().await;
            let mut fixture = Fixture::start(Controller::default(), FixtureConfig::default()).await;
            fixture.set_http_port(port);
            let mut options = fixture.engine_options();
            // Much longer than the limit of the target, so the limit is the budget.
            options.transport.startup_deadline = Duration::from_secs(1800);
            let (plugin, target) = dynamo_sglang_sidecar::plugin_and_target(options);
            let limit = Duration::from_secs(2);
            let target = target.with_connect_timeout(limit);

            let started = Instant::now();
            let connection = connect_with_limit(&plugin, &target)
                .await
                .expect("connect must return before the timer of the host");
            let elapsed = started.elapsed();
            // The plugin ends its last wait at the limit. The timer of the host is one
            // margin later; a return in the second half of the margin is not from the
            // budget of the plugin.
            assert!(elapsed < limit + CONNECT_TIMER_MARGIN / 2, "{elapsed:?}");

            let entry = accept(HostKind::Sidecar, connection.entries())
                .map_err(|rejection| rejection.to_string())
                .unwrap()
                .served;
            assert!(
                !entry
                    .description
                    .runtime_data
                    .contains_key("sglang_generate")
            );
            let serving = tokens_serving(&entry);
            let call = token_call(
                &*serving,
                request("mocker-model", vec![11, 22, 33], 3),
                mock_context(),
            )
            .await
            .unwrap();
            let outputs: Outputs = call.stream.collect().await;
            let terminal = outputs.last().unwrap().as_ref().unwrap();
            assert_eq!(terminal.finish_reason, Some(FinishReason::Length));

            unready.abort();
            connection.close().await;
            fixture.shutdown().await;
        },
    )
    .await;
}

/// A server that accepts the connection and never answers, and a server whose HealthCheck
/// never answers: `connect` ends at its budget with the error of the wait that the budget
/// ended, and nothing that it started stays alive.
#[tokio::test]
async fn connect_gives_a_classed_error_inside_its_budget_when_the_server_never_answers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let silent_endpoint = format!("http://{}", listener.local_addr().unwrap());
    let silent = tokio::spawn(async move {
        let mut held = Vec::new();
        loop {
            held.push(listener.accept().await.unwrap().0);
        }
    });
    let mut fixture = Fixture::start(Controller::default(), FixtureConfig::default()).await;
    fixture.set_health(None);
    let baseline = alive_tasks();

    let limit = Duration::from_secs(1);
    for (endpoint, class, text) in [
        (
            silent_endpoint,
            BackendError::ConnectionTimeout,
            "exceeded the configured deadline",
        ),
        (
            fixture.endpoint(),
            BackendError::EngineShutdown,
            // The text has the budget, not the startup deadline of the transport.
            "SGLang did not become healthy within 1s",
        ),
    ] {
        let mut options =
            SglangEngineOptions::new(GrpcEndpoint::parse(&endpoint, "--grpc-endpoint").unwrap());
        options.transport.connect_attempt_timeout = Duration::from_secs(1);
        options.transport.retry_interval = Duration::from_secs(1);
        // The startup deadline of the transport stays at its default of 30 minutes.
        let (plugin, target) = dynamo_sglang_sidecar::plugin_and_target(options);
        let target = target.with_connect_timeout(limit);

        // No timer of a host: the plugin itself ends the `connect`.
        let ended = tokio::time::timeout(limit + CONNECT_TIMER_MARGIN, plugin.connect(&target))
            .await
            .expect("connect must end at its budget");
        let error = ended.err().expect("no server answered");
        assert_eq!(error.error_type(), ErrorType::Backend(class), "{error}");
        assert!(error.to_string().contains(text), "{error}");
        nothing_left_running(baseline).await;
    }
    silent.abort();
    fixture.shutdown().await;
}

/// A `connect` that waits for a healthy engine has its channels open. When its future is
/// dropped, their tasks end and no task of the plugin is left.
#[tokio::test]
async fn a_connect_dropped_in_the_middle_leaves_nothing_running() {
    bounded("a dropped connect", async {
        let mut fixture = Fixture::start(Controller::default(), FixtureConfig::default()).await;
        fixture.set_health(None);
        let (plugin, target) = fixture.plugin_and_target();
        let baseline = alive_tasks();

        let mut connecting = plugin.connect(&target);
        tokio::select! {
            _ = &mut connecting => panic!("connect ended with no healthy engine"),
            _ = fixture.health_check_received() => {}
        }
        assert!(
            alive_tasks() > baseline,
            "the connect must have a channel open"
        );
        drop(connecting);
        nothing_left_running(baseline).await;
        fixture.shutdown().await;
    })
    .await;
}

/// `close`, two times, and the drop of a connection with no `close` both end the watch task
/// that `connect` started and end the calls of the connection. The channels of the entry
/// stay for as long as the host has the entry.
#[tokio::test]
async fn close_two_times_and_a_drop_with_no_close_release_what_connect_started() {
    bounded("close and drop of a connection", async {
        let mut fixture = Fixture::start(
            Controller::default(),
            FixtureConfig {
                speedup_ratio: 0.1,
                ..Default::default()
            },
        )
        .await;
        let (plugin, target) = fixture.plugin_and_target();
        let baseline = alive_tasks();

        for closes in [true, false] {
            let connection = plugin.connect(&target).await.unwrap();
            let entry = connection.entries().remove(0);
            let serving = tokens_serving(&entry);
            let connected = settled_tasks().await;
            assert!(connected > baseline);

            let mut open = token_call(
                &*serving,
                request("mocker-model", vec![11, 22, 33], 10_000),
                mock_context(),
            )
            .await
            .unwrap()
            .stream;
            let first = bounded("first tokens", open.next()).await.unwrap().unwrap();
            assert!(first.finish_reason.is_none());

            let connection = if closes {
                bounded("close", connection.close()).await;
                bounded("the second close", connection.close()).await;
                Some(connection)
            } else {
                drop(connection);
                None
            };

            // The open call ends, and a later call does not reach the engine.
            let rest: Outputs = bounded("the open call ends", open.collect()).await;
            let last = rest.last().unwrap().as_ref().unwrap();
            assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
            let late: Outputs = token_call(
                &*serving,
                request("mocker-model", vec![11, 22, 33], 3),
                mock_context(),
            )
            .await
            .unwrap()
            .stream
            .collect()
            .await;
            assert_eq!(late.len(), 1);
            let late = late[0].as_ref().unwrap();
            assert_eq!(late.finish_reason, Some(FinishReason::Cancelled));

            // The watch task ended, with the entry still there.
            bounded("the watch task ends", async {
                while alive_tasks() >= connected {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await;
            assert!(alive_tasks() > baseline, "the entry has its channels");

            // The host lets the entry go: nothing of the connection is left.
            drop((entry, serving, connection));
            nothing_left_running(baseline).await;
            fixture.scheduler_idle().await;
        }
        fixture.shutdown().await;
    })
    .await;
}

/// The plugin gives the ZMQ KV event sources of the engine with KV routing off too. The host
/// decides with the switch, and its report says why the function is off.
#[tokio::test]
async fn the_entry_has_the_kv_event_sources_with_kv_routing_off_and_the_report_says_so() {
    bounded("KV event sources and the KV routing switch", async {
        let mut fixture = Fixture::start(Controller::default(), FixtureConfig::default()).await;
        for (enable_kv_routing, row) in [
            (true, OnOff::On),
            (false, OnOff::Off("KV routing is off".to_string())),
        ] {
            let (plugin, mut target) = fixture.plugin_and_target();
            target.worker.enable_kv_routing = enable_kv_routing;
            let connection = connect_with_limit(&plugin, &target).await.unwrap();
            let accepted = accept(target.host, connection.entries())
                .map_err(|rejection| rejection.to_string())
                .unwrap();
            let sources = &accepted.served.kv_events;
            assert_eq!(sources.len(), 1);
            assert!(matches!(
                &sources[0],
                KvEventSource::Zmq {
                    dp_rank: 0,
                    idempotent_stores: true,
                    ..
                }
            ));
            let report = CapabilityReport::for_connection("sglang", &target, &accepted).remove(0);
            assert_eq!(report.function("kv_events_zmq"), Some(&row));
            connection.close().await;
        }
        fixture.shutdown().await;
    })
    .await;
}

/// The plugin gives the abort of a call before `call` returns, and the abort goes to the
/// generation of that call on the engine: the other call runs on. The fake server takes each
/// request id one time, so the two calls have an id each; the Mocker suite has the case of
/// two calls with one request id.
#[tokio::test]
async fn the_abort_of_a_call_is_set_when_call_returns_and_reaches_its_own_generation() {
    bounded("the abort of one of two calls", async {
        let mut fixture = Fixture::start(
            Controller::default(),
            FixtureConfig {
                speedup_ratio: 0.1,
                ..Default::default()
            },
        )
        .await;
        let engine = fixture.engine().await;

        let mut calls = Vec::new();
        for id in ["the-aborted-call", "the-other-call"] {
            let (mut stream, abort) = engine
                .call(
                    request("mocker-model", vec![11, 22, 33], 10_000),
                    context(id),
                )
                .await
                .unwrap();
            // Before the first poll of the stream.
            assert!(abort.is_set());
            let first = bounded("first tokens", stream.next())
                .await
                .unwrap()
                .unwrap();
            assert!(first.finish_reason.is_none());
            calls.push((stream, abort));
        }
        let (mut other, other_abort) = calls.pop().unwrap();
        let (aborted, abort) = calls.pop().unwrap();

        abort.run().await;
        fixture.wait_aborts(1).await;
        let aborts = fixture.aborts();
        assert_eq!(aborts.len(), 1);
        let (rid, is_matched) = &aborts[0];
        assert!(rid.starts_with("the-aborted-call-"), "{rid}");
        assert!(is_matched, "the abort must find a running generation");
        let outputs: Outputs = bounded("the aborted call ends", aborted.collect()).await;
        let error = outputs.last().unwrap().as_ref().unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::Cancelled)
        );

        let next = bounded("the other call runs on", other.next())
            .await
            .unwrap()
            .unwrap();
        assert!(next.finish_reason.is_none());
        other_abort.run().await;
        fixture.wait_aborts(2).await;
        let (rid, is_matched) = &fixture.aborts()[1];
        assert!(rid.starts_with("the-other-call-"), "{rid}");
        assert!(is_matched, "the abort must find a running generation");
        let outputs: Outputs = bounded("the other call ends", other.collect()).await;
        assert!(outputs.last().unwrap().is_err());

        fixture.scheduler_idle().await;
        engine.close().await;
        fixture.shutdown().await;
    })
    .await;
}

/// The conformance suite of a plugin, for a language entry, on each host: the plugin and the
/// target that the sidecar makes from its command line, and the registered plugin with the
/// target of a frontend, which has no parameters. The Mocker suite runs it for an encode
/// entry too, against its fake native encoder.
/// `connect` gives the engine the fallback of the host kind of its target, for the bootstrap
/// host of a prefill engine. The fake server reports only loopback for its host and is dialed
/// at loopback, so the fallback decides: the direct target gives the host of the endpoint, and
/// the sidecar target gives the address of this process, never the loopback host of the
/// endpoint.
#[tokio::test]
async fn the_bootstrap_host_of_a_prefill_engine_follows_the_host_of_the_target() {
    bounded(
        "the bootstrap host of a prefill engine on each host",
        async {
            let mut fixture = Fixture::start(
                Controller::default(),
                FixtureConfig {
                    disaggregation_mode: DisaggregationMode::Prefill,
                    ..Default::default()
                },
            )
            .await;

            let direct = EngineTarget::new(
                fixture.endpoint(),
                HostKind::Direct,
                WorkerConfig::default(),
            );
            let connection = connect_with_limit(&SglangPlugin::default(), &direct)
                .await
                .expect("the direct target connects");
            let entry = accept(direct.host, connection.entries())
                .map_err(|rejection| rejection.to_string())
                .unwrap()
                .served;
            let tokens = entry.description.tokens.as_ref().unwrap();
            assert_eq!(tokens.bootstrap_host.as_deref(), Some("127.0.0.1"));
            connection.close().await;

            let (plugin, sidecar) = fixture.plugin_and_target();
            assert_eq!(sidecar.host, HostKind::Sidecar);
            // The address of this process is a fact of the machine of the test.
            let local = dynamo_runtime::utils::local_ip_for_advertise();
            let routable = local
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| !address.is_loopback() && !address.is_unspecified());
            match connect_with_limit(&plugin, &sidecar).await {
                Ok(connection) => {
                    assert!(
                        routable,
                        "the sidecar target gave a host with no routable address"
                    );
                    let entry = accept(sidecar.host, connection.entries())
                        .map_err(|rejection| rejection.to_string())
                        .unwrap()
                        .served;
                    let tokens = entry.description.tokens.as_ref().unwrap();
                    assert_eq!(tokens.bootstrap_host.as_deref(), Some(local.as_str()));
                    connection.close().await;
                }
                // A machine with no routable address: the sidecar rule refuses the loopback host
                // of the endpoint, which the direct rule gave.
                Err(error) => {
                    assert!(!routable, "{error}");
                    assert_eq!(
                        error.error_type(),
                        ErrorType::Backend(BackendError::InvalidArgument),
                        "{error}"
                    );
                    assert!(
                        error
                            .to_string()
                            .contains("could not derive a routable prefill bootstrap host"),
                        "{error}"
                    );
                }
            }
            fixture.shutdown().await;
        },
    )
    .await;
}

#[tokio::test]
async fn the_plugin_passes_the_conformance_suite_for_tokens() {
    bounded("the conformance suite", async {
        let mut fixture = Fixture::start(Controller::default(), FixtureConfig::default()).await;
        let (plugin, target) = fixture.plugin_and_target();
        assert_eq!(target.host, HostKind::Sidecar);
        run_plugin_conformance(&plugin, &target, ConformanceMode::Token)
            .await
            .expect("the token mode on the sidecar host");
        fixture.scheduler_idle().await;

        let target = EngineTarget::new(
            fixture.endpoint(),
            HostKind::Direct,
            WorkerConfig::default(),
        );
        run_plugin_conformance(&SglangPlugin::default(), &target, ConformanceMode::Token)
            .await
            .expect("the token mode on the direct host");
        fixture.scheduler_idle().await;
        fixture.shutdown().await;
    })
    .await;
}
