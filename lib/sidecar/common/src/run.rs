// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The runner of the sidecar host: one process hosts one engine through one connection of an
//! engine plugin.

use std::{future::Future, sync::Arc, time::Duration};

use dynamo_backend_common::connection::{EnginePlugin, EngineTarget, HostKind};
use dynamo_backend_common::error::{connection_timeout, invalid_argument};
use dynamo_backend_common::host::accept::{accept, accept_plugin, is_configuration_error};
use dynamo_backend_common::host::hosted::{HostedConnection, connect_with_limit};
use dynamo_backend_common::host::limits::{Backoff, CONNECT_LIMIT};
use dynamo_backend_common::host::report::CapabilityReport;
use dynamo_backend_common::{DynamoError, RuntimeConfig, Worker};
use dynamo_runtime::system_status_server::SystemProbePolicy;
use dynamo_runtime::{DistributedRuntime, Runtime, logging};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::SidecarStartupError;

/// Host the engine of `target` in this process, through one connection of `plugin`, until a
/// process signal stops the sidecar or the connection is lost.
///
/// - `engine` is the engine type, for example `sglang`. The capability report names the engine
///   by it.
/// - `target` has the address of the engine and the worker settings. The runner sets its
///   host kind, its runtime handle, its instance id and the time limit of each `connect`.
/// - `runtime` has the runtime settings. They take effect before the first `connect`,
///   including in an embedded Python launcher.
/// - `startup_deadline` is the time that the engine has to give its first connection. A value
///   that the clock cannot represent is an invalid argument.
///
/// Parse the command line before this call, so that help and argument errors need no listener
/// and no runtime connection.
///
/// What the runner does, in order:
///
/// - The plugin must list the sidecar host and take the parameters of the target. If not, the
///   runner returns the reason and makes no `connect`.
/// - The runtime starts, with the system status server. Its probes answer while the runner
///   waits for the engine.
/// - The connect loop. One `connect` has the limit `min(30 s, the time left)`. After an error
///   the runner waits 1 s, then double, to 30 s at most and never past the deadline, and calls
///   `connect` again. No `connect` starts when no time is left: the runner logs the last error
///   and returns it. An error with the class invalid argument is a configuration error: the
///   runner returns it at once. A process signal cancels `connect` and the wait, and the
///   result is `Ok`.
/// - The accept checks. The runner closes a connection that it rejects, and returns the
///   reason.
/// - The capability report: one log event for each entry.
/// - One [`Worker`] serves the entry that is on. A process signal stops it and the result is
///   `Ok`. When the connection is lost the result is the error of `lost`, so the process
///   exits with a failure and its supervisor starts it again. The worker closes the
///   connection one time on each path.
///
/// An error of the plugin, of the connect loop or of the accept checks is a
/// [`SidecarStartupError::Dynamo`], so that a launcher can tell a configuration that is not
/// valid from a failure of the runtime.
pub fn run(
    plugin: Arc<dyn EnginePlugin>,
    engine: &str,
    target: EngineTarget,
    runtime: RuntimeConfig,
    startup_deadline: Duration,
) -> anyhow::Result<()> {
    let sidecar = Sidecar {
        plugin,
        engine: engine.to_string(),
        target,
        runtime,
        startup_deadline,
    };
    run_task(
        |runtime, shutdown| async move { sidecar.run_until_shutdown(&runtime, shutdown).await },
    )
}

/// Run the task of a sidecar with the shared runtime and the process-signal lifecycle:
/// SIGTERM and SIGINT cancel the shutdown token of the task.
fn run_task<F, Fut>(task: F) -> anyhow::Result<()>
where
    F: FnOnce(Runtime, CancellationToken) -> Fut,
    Fut: Future<Output = anyhow::Result<()>>,
{
    logging::init();
    let runtime = Runtime::from_settings()?;
    let secondary = runtime.secondary();
    secondary.block_on(async move {
        let shutdown = CancellationToken::new();
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
        let signal_token = shutdown.clone();
        let signal_runtime = runtime.clone();
        let signal_handle = tokio::spawn(async move {
            tokio::select! {
                _ = sigterm.recv() => tracing::info!("SIGTERM received"),
                _ = sigint.recv() => tracing::info!("SIGINT received"),
            }
            signal_token.cancel();
            signal_runtime.mark_shutting_down();
        });

        let result = task(runtime.clone(), shutdown.clone()).await;
        shutdown.cancel();
        signal_handle.abort();
        let _ = signal_handle.await;
        runtime.shutdown();
        result
    })
}

/// What one sidecar process hosts: the inputs of [`run`].
struct Sidecar {
    plugin: Arc<dyn EnginePlugin>,
    engine: String,
    target: EngineTarget,
    runtime: RuntimeConfig,
    startup_deadline: Duration,
}

/// The first connection of the sidecar, on the runtime that it was made on.
struct Connected {
    drt: DistributedRuntime,
    /// The target of the `connect` calls: it has the runtime handle and the instance id.
    target: EngineTarget,
    connection: HostedConnection,
    /// How long the `connect` that gave the connection took.
    connect_time: Duration,
}

impl Sidecar {
    /// The sequence of [`run`], on `runtime`, until `shutdown` is cancelled.
    async fn run_until_shutdown(
        self,
        runtime: &Runtime,
        shutdown: CancellationToken,
    ) -> anyhow::Result<()> {
        let Self {
            plugin,
            engine,
            mut target,
            runtime: runtime_config,
            startup_deadline,
        } = self;
        target.host = HostKind::Sidecar;

        // Before the runtime: a plugin that the host refuses needs no runtime connection.
        accept_plugin(plugin.as_ref(), HostKind::Sidecar)
            .map_err(|rejection| SidecarStartupError::Dynamo(rejection.into()))?;
        plugin.validate(&target.parameters).map_err(|error| {
            SidecarStartupError::Dynamo(invalid_argument(format!("engine parameters: {error}")))
        })?;
        // The connect loop computes the end of the deadline when it starts. A deadline that
        // the clock cannot represent fails here, with no runtime connection.
        deadline_from_now(startup_deadline).map_err(SidecarStartupError::Dynamo)?;

        let startup = async {
            let distributed = runtime_config.to_distributed_config()?;
            let drt = DistributedRuntime::new_with_probe_policy(
                runtime.clone(),
                distributed,
                SystemProbePolicy::RuntimeOnly,
            )
            .await?;
            tracing::info!("Sidecar runtime connected; discovering engine metadata");
            let target = target
                .with_instance_id(drt.connection_id())
                .with_runtime(drt.clone());
            // Keep the errors of `connect` distinct from the failures of the runtime and of
            // the worker, for the error contracts of embedded launchers.
            let (connection, connect_time) =
                connect_until_deadline(plugin.as_ref(), &target, startup_deadline)
                    .await
                    .map_err(SidecarStartupError::Dynamo)?;
            Ok::<_, anyhow::Error>(Connected {
                drt,
                target,
                connection,
                connect_time,
            })
        };
        let runtime_shutdown = runtime.shutdown_started_token();
        // A process signal drops `startup`: that cancels a `connect` and a wait of the loop.
        let result = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return Ok(()),
            _ = runtime_shutdown.cancelled() => {
                Err(anyhow::anyhow!("runtime shut down during sidecar initialization"))
            },
            result = startup => result,
        };
        // The signal can arrive after its select arm was polled, including while
        // startup completes. Read runtime state before the signal token: the signal
        // handler always cancels that token before marking the runtime shutting down.
        if runtime.is_shutting_down() {
            // No worker gets a connection that the same poll gave: the runner ends it.
            if let Ok(connected) = &result {
                connected.connection.close().await;
            }
            if shutdown.is_cancelled() {
                return Ok(());
            }
            anyhow::bail!("runtime shut down during sidecar initialization");
        }
        let Connected {
            drt,
            target,
            connection,
            connect_time,
        } = result?;

        let accepted = match accept(HostKind::Sidecar, connection.entries()) {
            Ok(accepted) => accepted,
            Err(rejection) => {
                tracing::error!(
                    reason = %rejection,
                    "The sidecar host rejects the engine connection"
                );
                connection.close().await;
                return Err(SidecarStartupError::Dynamo(rejection.into()).into());
            }
        };
        // The runtime is up with the settings of the runner. An entry that names other
        // settings cannot be served on it.
        if accepted.served.description.worker.runtime != runtime_config {
            connection.close().await;
            anyhow::bail!("sidecar runtime settings changed during engine discovery");
        }
        for report in CapabilityReport::for_connection(&engine, &target, &accepted) {
            report.log();
        }
        let worker = match Worker::new(accepted.served, connection.clone()) {
            Ok(worker) => worker,
            Err(error) => {
                connection.close().await;
                return Err(SidecarStartupError::Dynamo(error).into());
            }
        };
        worker
            .with_connect_time(connect_time)
            .run_with_drt(drt, shutdown)
            .await
            .map_err(Into::into)
    }
}

/// The instant at which a startup deadline that starts now ends. An invalid argument if the
/// clock cannot represent that instant.
fn deadline_from_now(startup_deadline: Duration) -> Result<Instant, DynamoError> {
    Instant::now().checked_add(startup_deadline).ok_or_else(|| {
        invalid_argument(format!(
            "the startup deadline {startup_deadline:?} exceeds the supported monotonic clock range"
        ))
    })
}

/// The connect loop of the sidecar host: call `connect` until it gives a connection, a
/// configuration error, or the startup deadline ends. It gives the connection and how long its
/// `connect` took.
///
/// The deadline starts at this call. The timer of the host ends a `connect` one second after
/// the limit of the target, so the loop can pass the deadline by that margin at most. A
/// deadline that the clock cannot represent is an invalid argument, and no `connect` starts.
///
/// To cancel the loop, drop this future.
async fn connect_until_deadline(
    plugin: &dyn EnginePlugin,
    target: &EngineTarget,
    startup_deadline: Duration,
) -> Result<(HostedConnection, Duration), DynamoError> {
    let deadline = deadline_from_now(startup_deadline)?;
    let mut backoff = Backoff::new();
    let mut last_error = None;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        let attempt = target.clone().with_connect_timeout(left.min(CONNECT_LIMIT));
        let started = Instant::now();
        let error = match connect_with_limit(plugin, &attempt).await {
            Ok(connection) => return Ok((HostedConnection::new(connection), started.elapsed())),
            Err(error) => error,
        };
        if is_configuration_error(&error) {
            tracing::error!(%error, "Engine connect failed with a configuration error");
            return Err(error);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            last_error = Some(error);
            break;
        }
        let wait = backoff.next_wait().min(left);
        tracing::warn!(
            %error,
            ?wait,
            "Engine connect failed; the sidecar connects again after the wait"
        );
        last_error = Some(error);
        tokio::time::sleep(wait).await;
    }
    let error = last_error.unwrap_or_else(|| {
        connection_timeout(format!(
            "the startup deadline of {startup_deadline:?} left no time to connect to '{}'",
            target.url()
        ))
    });
    tracing::error!(
        %error,
        ?startup_deadline,
        "Engine connect failed and the startup deadline ended"
    );
    Err(error)
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, OnceLock};

    use dynamo_backend_common::WorkerConfig;
    use dynamo_backend_common::connection::{EngineConnection, EngineParameters};
    use dynamo_backend_common::connection::{EngineParametersError, PayloadKind};
    use dynamo_backend_common::error::{cannot_connect, engine_shutdown};
    use dynamo_backend_common::host::accept::{MORE_THAN_ONE_ENTRY, NO_ENTRIES};
    use dynamo_backend_common::host::limits::CONNECT_TIMER_MARGIN;
    use dynamo_backend_common::testing::{FAKE_MODEL, FakeEntry, FakePlugin};
    use dynamo_backend_common::{BackendError, ErrorType};
    use dynamo_runtime::discovery::DiscoveryQuery;

    use super::*;

    /// The address of the engine in each test. The fake does not dial it.
    const ENGINE_URL: &str = "http://engine:50051";

    /// A startup deadline that no test reaches unless it waits for it.
    const LONG_DEADLINE: Duration = Duration::from_secs(600);

    /// How long a sidecar of a test can run. A sidecar that does not end fails its test.
    const TEST_LIMIT: Duration = Duration::from_secs(30);

    /// The plugin of a test: a [`FakePlugin`] that also keeps the target of each `connect`,
    /// can run a hook inside each `connect`, and can refuse the parameters.
    struct TestPlugin {
        fake: FakePlugin,
        targets: Arc<Mutex<Vec<EngineTarget>>>,
        at_connect: Option<Box<dyn Fn() + Send + Sync>>,
        refuses_parameters: bool,
    }

    impl TestPlugin {
        fn new(fake: &FakePlugin) -> Self {
            Self {
                fake: fake.clone(),
                targets: Arc::default(),
                at_connect: None,
                refuses_parameters: false,
            }
        }

        fn at_connect(mut self, hook: impl Fn() + Send + Sync + 'static) -> Self {
            self.at_connect = Some(Box::new(hook));
            self
        }

        /// The targets that `connect` got, also after the plugin went to the runner.
        fn targets(&self) -> Arc<Mutex<Vec<EngineTarget>>> {
            self.targets.clone()
        }
    }

    #[async_trait::async_trait]
    impl EnginePlugin for TestPlugin {
        fn hosts(&self) -> &[HostKind] {
            self.fake.hosts()
        }

        fn validate(&self, _parameters: &EngineParameters) -> Result<(), EngineParametersError> {
            if self.refuses_parameters {
                return Err(EngineParametersError::new("unknown field `speed`"));
            }
            Ok(())
        }

        async fn connect(
            &self,
            target: &EngineTarget,
        ) -> Result<Box<dyn EngineConnection>, DynamoError> {
            self.targets.lock().unwrap().push(target.clone());
            if let Some(hook) = &self.at_connect {
                hook();
            }
            self.fake.connect(target).await
        }
    }

    fn local_runtime_vars() -> [(&'static str, Option<&'static str>); 6] {
        [
            ("DYN_SYSTEM_PORT", None),
            ("DYN_DISCOVERY_BACKEND", Some("mem")),
            ("DYN_REQUEST_PLANE", Some("tcp")),
            ("DYN_EVENT_PLANE", Some("zmq")),
            ("NATS_SERVER", None),
            ("DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS", Some("0")),
        ]
    }

    fn worker_config() -> WorkerConfig {
        WorkerConfig {
            namespace: "serving".to_string(),
            enable_kv_routing: false,
            enable_local_indexer: false,
            ..WorkerConfig::default()
        }
    }

    /// A sidecar for `plugin`, as a sidecar binary gives it to [`run`]: the target has no
    /// runtime handle and no instance id.
    fn sidecar(plugin: impl EnginePlugin, startup_deadline: Duration) -> Sidecar {
        Sidecar {
            plugin: Arc::new(plugin),
            engine: "fake".to_string(),
            target: EngineTarget::new(ENGINE_URL, HostKind::Sidecar, worker_config()),
            runtime: RuntimeConfig::default(),
            startup_deadline,
        }
    }

    /// Run the sidecar on a runtime of the test, with the settings of a local runtime. `drive`
    /// runs beside it: it gets the shutdown token of the sidecar.
    async fn host<D>(
        sidecar: Sidecar,
        drive: impl FnOnce(CancellationToken) -> D,
    ) -> anyhow::Result<()>
    where
        D: Future<Output = ()>,
    {
        host_within(TEST_LIMIT, sidecar, drive).await
    }

    /// [`host`] with its own limit, for a test whose paused clock passes [`TEST_LIMIT`].
    async fn host_within<D>(
        limit: Duration,
        sidecar: Sidecar,
        drive: impl FnOnce(CancellationToken) -> D,
    ) -> anyhow::Result<()>
    where
        D: Future<Output = ()>,
    {
        temp_env::async_with_vars(local_runtime_vars(), async {
            let runtime = Runtime::from_current().unwrap();
            let shutdown = CancellationToken::new();
            let (result, ()) = tokio::time::timeout(limit, async {
                tokio::join!(
                    sidecar.run_until_shutdown(&runtime, shutdown.clone()),
                    drive(shutdown.clone())
                )
            })
            .await
            .expect("the sidecar ends");
            runtime.shutdown();
            result
        })
        .await
    }

    /// Run the sidecar to its end with no shutdown.
    async fn host_to_its_end(sidecar: Sidecar) -> anyhow::Result<()> {
        host(sidecar, |_shutdown| async {}).await
    }

    /// Wait until `condition` holds. The sleep is short, so that a test with a paused clock
    /// does not pass a wait of the runner.
    async fn until(what: &str, condition: impl Fn() -> bool) {
        tokio::time::timeout(Duration::from_secs(20), async {
            while !condition() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
    }

    /// The runtime that the runner gave to the first `connect`.
    fn runtime_of(targets: &Mutex<Vec<EngineTarget>>) -> DistributedRuntime {
        targets.lock().unwrap()[0]
            .runtime
            .clone()
            .expect("the target has the runtime handle")
    }

    /// The number of instances of the endpoint of the fake entry in the discovery of `drt`.
    async fn registrations(drt: &DistributedRuntime) -> usize {
        let config = worker_config();
        drt.discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: config.namespace,
                component: config.component,
                endpoint: config.endpoint,
            })
            .await
            .unwrap()
            .len()
    }

    /// Wait until the worker of the sidecar serves: its endpoint is in discovery.
    async fn until_it_serves(targets: &Mutex<Vec<EngineTarget>>) {
        until("`connect` is called", || {
            !targets.lock().unwrap().is_empty()
        })
        .await;
        let drt = runtime_of(targets);
        tokio::time::timeout(Duration::from_secs(20), async {
            while registrations(&drt).await == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the worker registers its endpoint");
    }

    /// The error as the runner gives a startup error: a `DynamoError` of the sidecar.
    fn startup_error(error: &anyhow::Error) -> &DynamoError {
        match error.downcast_ref::<SidecarStartupError>() {
            Some(SidecarStartupError::Dynamo(error)) => error,
            _ => panic!("not a startup error of the sidecar: {error}"),
        }
    }

    fn is_invalid_argument(error: &DynamoError) -> bool {
        matches!(
            error.error_type(),
            ErrorType::InvalidArgument | ErrorType::Backend(BackendError::InvalidArgument)
        )
    }

    // Cancellation and bootstrap completion may occur in the same poll. A
    // process signal is clean shutdown; independent runtime failure is an error.
    // No worker starts in either case: a connection that the same poll gave is
    // closed one time, and a `connect` that is still open is dropped.
    //
    // The outcomes of the `connect` in that poll: "pending" does not return;
    // "success" gives a connection; "error" gives a configuration error, which
    // ends startup with an error in the same poll; "retry" gives an error that
    // the loop tries again, so startup is in its wait.
    #[tokio::test]
    async fn shutdown_during_bootstrap_distinguishes_signals_from_runtime_failure() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            for signal in [false, true] {
                for outcome in ["pending", "success", "error", "retry"] {
                    let runtime = Runtime::from_current().unwrap();
                    let shutdown = CancellationToken::new();
                    let fake = FakePlugin::new();
                    match outcome {
                        "pending" => fake.hang_connect(),
                        "success" => {}
                        "error" => fake.fail_next_connects([invalid_argument("bootstrap failed")]),
                        "retry" => fake.fail_next_connects([DynamoError::msg("bootstrap failed")]),
                        _ => unreachable!(),
                    }
                    let plugin = TestPlugin::new(&fake).at_connect({
                        let (runtime, shutdown) = (runtime.clone(), shutdown.clone());
                        move || {
                            if signal {
                                shutdown.cancel();
                            }
                            runtime.mark_shutting_down();
                        }
                    });
                    let result = tokio::time::timeout(
                        Duration::from_secs(5),
                        sidecar(plugin, LONG_DEADLINE)
                            .run_until_shutdown(&runtime, shutdown.clone()),
                    )
                    .await
                    .expect("runtime shutdown cancels metadata discovery");
                    if signal {
                        result.expect("a process signal exits cleanly");
                    } else {
                        assert!(
                            result
                                .unwrap_err()
                                .to_string()
                                .contains("runtime shut down")
                        );
                    }
                    assert_eq!(fake.connects(), 1, "{signal} {outcome}");
                    let (order, dropped): (&[&str], usize) = match outcome {
                        "pending" => (&["connect"], 1),
                        "success" => (&["connect", "close"], 0),
                        _ => (&["connect"], 0),
                    };
                    assert_eq!(fake.order(), order, "{signal} {outcome}");
                    assert_eq!(fake.dropped_connects(), dropped, "{signal} {outcome}");
                    runtime.shutdown();
                }
            }
        })
        .await;
    }

    // The runtime connection of the sidecar can wait for its discovery store. A process signal
    // in that wait is a clean shutdown; a failure of the runtime is an error. The runner makes
    // no `connect` in either case, so there is no connection to close.
    #[tokio::test]
    async fn shutdown_during_the_runtime_connection_distinguishes_signals_from_failure() {
        // An etcd address that accepts the connection and never answers its first call.
        let peer = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let etcd_url = format!("http://{}", peer.local_addr().unwrap());
        temp_env::async_with_vars(
            [
                ("DYN_DISCOVERY_BACKEND", Some("etcd")),
                ("DYN_REQUEST_PLANE", Some("tcp")),
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_SYSTEM_PORT", None),
                ("NATS_SERVER", None),
                ("ETCD_ENDPOINTS", Some(etcd_url.as_str())),
                ("ETCD_STARTUP_CONNECT_TIMEOUT_SECONDS", Some("30")),
                ("ETCD_AUTH_USERNAME", None),
                ("ETCD_AUTH_PASSWORD", None),
                ("ETCD_AUTH_CA", None),
                ("ETCD_AUTH_CLIENT_CERT", None),
                ("ETCD_AUTH_CLIENT_KEY", None),
            ],
            async {
                for signal in [false, true] {
                    let runtime = Runtime::from_current().unwrap();
                    let shutdown = CancellationToken::new();
                    let fake = FakePlugin::new();
                    let mut run = Box::pin(
                        sidecar(TestPlugin::new(&fake), LONG_DEADLINE)
                            .run_until_shutdown(&runtime, shutdown.clone()),
                    );
                    let (_connection, _) = tokio::select! {
                        result = &mut run => panic!("the sidecar ended before etcd answered: {result:?}"),
                        peer = tokio::time::timeout(Duration::from_secs(5), peer.accept()) => {
                            peer.unwrap().unwrap()
                        }
                    };
                    if signal {
                        // The token that the signal handler of the runner cancels.
                        shutdown.cancel();
                    } else {
                        runtime.mark_shutting_down();
                    }
                    let result = tokio::time::timeout(Duration::from_secs(5), run)
                        .await
                        .expect("the runtime connection that waits is cancelled");
                    if signal {
                        result.expect("a process signal before `connect` exits cleanly");
                    } else {
                        assert!(
                            result
                                .unwrap_err()
                                .to_string()
                                .contains("runtime shut down")
                        );
                    }
                    assert_eq!(fake.connects(), 0, "{signal}");
                    assert_eq!(fake.closes(), 0, "{signal}");
                    runtime.shutdown();
                }
            },
        )
        .await;
    }

    // The runner calls `connect` on its runtime, and not before its future is polled. The
    // target is a sidecar target with the address and the worker settings of the caller, and
    // the runner filled in the runtime handle and the instance id.
    #[tokio::test]
    async fn the_runner_calls_connect_with_a_sidecar_target_only_when_polled() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            let fake = FakePlugin::new();
            fake.fail_next_connects([invalid_argument("not built in this test")]);
            let plugin = TestPlugin::new(&fake);
            let targets = plugin.targets();
            let mut sidecar = sidecar(plugin, LONG_DEADLINE);
            // The runner sets the host kind: the caller cannot make a direct target of it.
            sidecar.target.host = HostKind::Direct;
            let runtime = Runtime::from_current().unwrap();
            let run = sidecar.run_until_shutdown(&runtime, CancellationToken::new());
            assert!(targets.lock().unwrap().is_empty());

            assert!(run.await.is_err());
            runtime.shutdown();
            let targets = targets.lock().unwrap();
            assert_eq!(targets.len(), 1);
            let target = &targets[0];
            assert_eq!(target.url(), ENGINE_URL);
            assert_eq!(target.host, HostKind::Sidecar);
            assert_eq!(target.worker.namespace, "serving");
            let drt = target.runtime.as_ref().expect("the runtime handle");
            assert_eq!(target.instance_id, drt.connection_id());
            assert_eq!(target.connect_timeout, CONNECT_LIMIT);
        })
        .await;
    }

    #[tokio::test]
    async fn a_plugin_that_does_not_list_the_sidecar_host_gets_no_connect() {
        let fake = FakePlugin::new().with_hosts([HostKind::Direct]);
        let error = host_to_its_end(sidecar(TestPlugin::new(&fake), LONG_DEADLINE))
            .await
            .unwrap_err();
        let error = startup_error(&error);
        assert!(is_invalid_argument(error), "{error}");
        assert!(
            error
                .to_string()
                .contains("the plugin does not support the sidecar host"),
            "{error}"
        );
        assert_eq!(fake.connects(), 0);
    }

    #[tokio::test]
    async fn a_plugin_that_refuses_the_parameters_gets_no_connect() {
        let fake = FakePlugin::new();
        let mut plugin = TestPlugin::new(&fake);
        plugin.refuses_parameters = true;
        let error = host_to_its_end(sidecar(plugin, LONG_DEADLINE))
            .await
            .unwrap_err();
        let error = startup_error(&error);
        assert!(is_invalid_argument(error), "{error}");
        assert!(
            error
                .to_string()
                .contains("engine parameters: unknown field `speed`"),
            "{error}"
        );
        assert_eq!(fake.connects(), 0);
    }

    // The engine does not serve before the startup deadline. The waits are 1 s, then double,
    // to 30 s; the last one is cut to the time left. Each `connect` has the time left as its
    // limit, 30 s at most. The loop ends at the deadline with the last error.
    #[tokio::test(start_paused = true)]
    async fn the_connect_loop_waits_and_doubles_to_the_startup_deadline() {
        let fake = FakePlugin::new();
        fake.set_up(false);
        let plugin = TestPlugin::new(&fake);
        let targets = plugin.targets();

        let startup_deadline = Duration::from_secs(100);
        let error = host_within(
            startup_deadline * 2,
            sidecar(plugin, startup_deadline),
            |_shutdown| async {},
        )
        .await
        .unwrap_err();
        let ended = Instant::now();

        let error = startup_error(&error);
        assert!(
            error.to_string().contains("the fake engine is down"),
            "{error}"
        );
        let times = fake.connect_times();
        let at: Vec<u64> = times
            .iter()
            .map(|time| (*time - times[0]).as_secs())
            .collect();
        assert_eq!(at, [0, 1, 3, 7, 15, 31, 61, 91]);
        assert_eq!(ended - times[0], startup_deadline);

        let drt = runtime_of(&targets);
        let targets = targets.lock().unwrap();
        let limits: Vec<u64> = targets
            .iter()
            .map(|target| target.connect_timeout.as_secs())
            .collect();
        assert_eq!(limits, [30, 30, 30, 30, 30, 30, 30, 9]);
        for target in targets.iter() {
            assert_eq!(target.host, HostKind::Sidecar);
            assert!(target.runtime.is_some());
            assert_eq!(target.instance_id, drt.connection_id());
        }
        assert_eq!(fake.closes(), 0);
    }

    // An engine that serves on a later `connect` gets its worker: the loop ends with the
    // first connection.
    #[tokio::test(start_paused = true)]
    async fn the_connect_loop_ends_with_the_first_connection() {
        let fake = FakePlugin::new();
        fake.fail_next_connects([cannot_connect("not yet"), cannot_connect("not yet")]);
        let target = EngineTarget::new(ENGINE_URL, HostKind::Sidecar, worker_config());
        let start = Instant::now();

        let (connection, connect_time) =
            connect_until_deadline(&fake, &target, Duration::from_secs(100))
                .await
                .unwrap();

        assert_eq!(fake.connects(), 3);
        assert_eq!(start.elapsed(), Duration::from_secs(3));
        assert_eq!(connect_time, Duration::ZERO);
        assert_eq!(connection.entries().len(), 1);
    }

    // A `connect` that does not end is stopped by the timer of the host, one second after its
    // limit. The deadline is then over, so no other `connect` starts.
    #[tokio::test(start_paused = true)]
    async fn no_connect_starts_when_no_time_is_left() {
        let fake = FakePlugin::new();
        fake.hang_connect();
        let plugin = TestPlugin::new(&fake);
        let targets = plugin.targets();
        let deadline = Duration::from_secs(5);

        let error = host_to_its_end(sidecar(plugin, deadline))
            .await
            .unwrap_err();
        let ended = Instant::now();

        let error = startup_error(&error);
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert!(
            error
                .to_string()
                .contains("did not end in 5s; the host stopped it"),
            "{error}"
        );
        assert_eq!(fake.connects(), 1);
        assert_eq!(fake.dropped_connects(), 1);
        assert_eq!(targets.lock().unwrap()[0].connect_timeout, deadline);
        assert_eq!(
            ended - fake.connect_times()[0],
            deadline + CONNECT_TIMER_MARGIN
        );
    }

    // A deadline with no time makes no `connect` at all.
    #[tokio::test(start_paused = true)]
    async fn a_startup_deadline_of_zero_makes_no_connect() {
        let fake = FakePlugin::new();
        let target = EngineTarget::new(ENGINE_URL, HostKind::Sidecar, worker_config());

        let error = connect_until_deadline(&fake, &target, Duration::ZERO)
            .await
            .err()
            .expect("no connection");

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert!(
            error
                .to_string()
                .contains("the startup deadline of 0ns left no time to connect"),
            "{error}"
        );
        assert_eq!(fake.connects(), 0);
    }

    // A startup deadline that the clock cannot represent is an invalid argument, not a
    // panic. The runner makes no `connect`.
    #[tokio::test]
    async fn a_startup_deadline_that_the_clock_cannot_represent_is_an_invalid_argument() {
        for startup_deadline in [Duration::MAX, Duration::from_secs(u64::MAX)] {
            let fake = FakePlugin::new();
            let error = host_to_its_end(sidecar(TestPlugin::new(&fake), startup_deadline))
                .await
                .unwrap_err();
            let error = startup_error(&error);
            assert!(is_invalid_argument(error), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("exceeds the supported monotonic clock range"),
                "{error}"
            );
            assert_eq!(fake.connects(), 0);

            // The connect loop has the same check for the deadline that it starts.
            let target = EngineTarget::new(ENGINE_URL, HostKind::Sidecar, worker_config());
            let error = connect_until_deadline(&fake, &target, startup_deadline)
                .await
                .err()
                .expect("no connection");
            assert!(is_invalid_argument(&error), "{error}");
            assert_eq!(fake.connects(), 0);
        }
    }

    // A configuration error: the operator must change something, so the runner does not wait
    // for the deadline.
    #[tokio::test(start_paused = true)]
    async fn an_invalid_argument_error_of_connect_exits_at_once() {
        let fake = FakePlugin::new();
        fake.fail_next_connects([invalid_argument("role changed since bootstrap")]);

        let error = host_to_its_end(sidecar(TestPlugin::new(&fake), LONG_DEADLINE))
            .await
            .unwrap_err();
        let ended = Instant::now();

        let error = startup_error(&error);
        assert!(is_invalid_argument(error), "{error}");
        assert!(
            error.to_string().contains("role changed since bootstrap"),
            "{error}"
        );
        assert_eq!(fake.connects(), 1);
        assert_eq!(ended, fake.connect_times()[0]);
        assert_eq!(fake.closes(), 0);
    }

    // A process signal while `connect` is open: the runner drops the `connect`. There is no
    // connection, so nothing is closed.
    #[tokio::test]
    async fn a_shutdown_during_connect_drops_it_and_does_not_call_close() {
        let fake = FakePlugin::new();
        fake.hang_connect();

        host(sidecar(TestPlugin::new(&fake), LONG_DEADLINE), |shutdown| {
            let fake = fake.clone();
            async move {
                until("`connect` is open", || fake.connects() == 1).await;
                assert_eq!(fake.dropped_connects(), 0);
                shutdown.cancel();
            }
        })
        .await
        .expect("a process signal exits cleanly");

        assert_eq!(fake.connects(), 1);
        assert_eq!(fake.dropped_connects(), 1);
        assert_eq!(fake.closes(), 0);
    }

    // A process signal while the runner waits before the next `connect`: the wait ends and no
    // other `connect` starts.
    #[tokio::test(start_paused = true)]
    async fn a_shutdown_during_the_wait_is_a_success() {
        let fake = FakePlugin::new();
        fake.set_up(false);
        let mut waited = Duration::ZERO;

        host(sidecar(TestPlugin::new(&fake), LONG_DEADLINE), |shutdown| {
            let fake = fake.clone();
            let waited = &mut waited;
            async move {
                // The third `connect` is 3 s after the first one. The wait after it is 4 s.
                until("the third `connect` failed", || fake.connects() == 3).await;
                tokio::time::sleep(Duration::from_secs(1)).await;
                shutdown.cancel();
                *waited = Instant::now() - fake.connect_times()[2];
            }
        })
        .await
        .expect("a process signal exits cleanly");

        assert!(waited < Duration::from_secs(4), "{waited:?}");
        assert_eq!(fake.connects(), 3);
        assert_eq!(fake.closes(), 0);
    }

    // The sidecar host of this branch does not build a connection with no entries. The runner
    // closes the connection one time and does not connect again.
    #[tokio::test]
    async fn a_connection_with_no_entries_is_closed_and_rejected() {
        let fake = FakePlugin::new().with_entries([]);
        let error = host_to_its_end(sidecar(TestPlugin::new(&fake), LONG_DEADLINE))
            .await
            .unwrap_err();
        let error = startup_error(&error);
        assert!(is_invalid_argument(error), "{error}");
        assert!(error.to_string().contains(NO_ENTRIES), "{error}");
        assert_eq!(fake.order(), ["connect", "close"]);
    }

    // The sidecar serves one entry for each engine.
    #[tokio::test]
    async fn a_connection_with_more_than_one_entry_is_closed_and_rejected() {
        let second = FakeEntry::tokens()
            .describe(|description| description.worker.endpoint = "second".to_string());
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens(), second]);
        let error = host_to_its_end(sidecar(TestPlugin::new(&fake), LONG_DEADLINE))
            .await
            .unwrap_err();
        let error = startup_error(&error);
        assert!(is_invalid_argument(error), "{error}");
        assert!(error.to_string().contains(MORE_THAN_ONE_ENTRY), "{error}");
        assert_eq!(fake.order(), ["connect", "close"]);
        assert_eq!(fake.served(), 0);
    }

    // The runtime of the sidecar is up before `connect`. An entry whose worker settings name
    // other runtime settings is not served, and its connection is closed.
    #[tokio::test]
    async fn an_entry_with_other_runtime_settings_is_closed_and_refused() {
        let entry = FakeEntry::tokens().describe(|description| {
            description.worker.runtime.request_plane = Some("nats".to_string())
        });
        let fake = FakePlugin::new().with_entries([entry]);
        let error = host_to_its_end(sidecar(TestPlugin::new(&fake), LONG_DEADLINE))
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("sidecar runtime settings changed during engine discovery"),
            "{error}"
        );
        assert_eq!(fake.order(), ["connect", "close"]);
    }

    /// The log of a test at the level info and above, from now until the guard is dropped.
    /// The events of the thread of the test are in it: a test with the default runtime runs
    /// the sidecar on that thread.
    fn capture_log() -> (Arc<Mutex<Vec<u8>>>, tracing::subscriber::DefaultGuard) {
        // A second dispatcher makes tracing ask each one if it wants an event. With one
        // dispatcher, a test of a different thread can turn the event of this test off.
        static IDLE_DISPATCHER: OnceLock<tracing::Dispatch> = OnceLock::new();
        IDLE_DISPATCHER
            .get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));

        #[derive(Clone)]
        struct Captured(Arc<Mutex<Vec<u8>>>);

        impl std::io::Write for Captured {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        let writer = Captured(captured.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .finish();
        (captured, tracing::subscriber::set_default(subscriber))
    }

    // One event for each entry of the connection: the entry that the worker serves, and an
    // entry that is off with the reason.
    #[tokio::test]
    async fn the_capability_report_has_one_event_for_each_entry() {
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens(), FakeEntry::frames()]);
        let plugin = TestPlugin::new(&fake);
        let targets = plugin.targets();
        let (log, guard) = capture_log();

        host(sidecar(plugin, LONG_DEADLINE), |shutdown| {
            let targets = targets.clone();
            async move {
                until_it_serves(&targets).await;
                shutdown.cancel();
            }
        })
        .await
        .expect("a process signal exits cleanly");
        drop(guard);

        let log = String::from_utf8(log.lock().unwrap().clone()).unwrap();
        let reports: Vec<&str> = log
            .lines()
            .filter(|line| line.contains("capability report"))
            .collect();
        assert_eq!(reports.len(), 2, "{log}");
        let instance_id = runtime_of(&targets).connection_id();
        for report in &reports {
            for text in [
                "INFO".to_string(),
                "engine=fake".to_string(),
                format!("instance_id={instance_id}"),
                "host=sidecar".to_string(),
                format!("model={FAKE_MODEL}"),
                r#""connect_again":"on: by a restart of the process""#.to_string(),
                r#""frames_payload":"off: not built on this branch""#.to_string(),
            ] {
                assert!(report.contains(&text), "'{text}' is not in: {report}");
            }
        }
        for text in ["endpoint=generate", "payload=tokens", "entry=on "] {
            assert!(
                reports[0].contains(text),
                "'{text}' is not in: {}",
                reports[0]
            );
        }
        for text in [
            "endpoint=frames",
            &format!("payload={}", PayloadKind::Frames),
            "entry=off: ",
        ] {
            assert!(
                reports[1].contains(text),
                "'{text}' is not in: {}",
                reports[1]
            );
        }
    }

    // The sidecar host reads the KV event sources of the entry only while KV routing is on.
    // With KV routing off it makes no publisher, so it does not call a source that the
    // plugin pushes.
    #[tokio::test]
    async fn the_kv_event_sources_are_read_only_while_kv_routing_is_on() {
        for (enable_kv_routing, publishers) in [(false, 0), (true, 1)] {
            let fake =
                FakePlugin::new().with_entries([FakeEntry::tokens().with_pushed_kv_events(0)]);
            let plugin = TestPlugin::new(&fake);
            let targets = plugin.targets();
            let mut sidecar = sidecar(plugin, LONG_DEADLINE);
            sidecar.target.worker.enable_kv_routing = enable_kv_routing;

            host(sidecar, |shutdown| {
                let (fake, targets) = (fake.clone(), targets.clone());
                async move {
                    until_it_serves(&targets).await;
                    assert_eq!(
                        fake.pushed_publishers(),
                        publishers,
                        "enable_kv_routing={enable_kv_routing}"
                    );
                    shutdown.cancel();
                }
            })
            .await
            .expect("a process signal exits cleanly");

            assert_eq!(
                fake.pushed_publishers(),
                publishers,
                "enable_kv_routing={enable_kv_routing}"
            );
        }
    }

    // A process signal while the worker serves: the worker withdraws and closes the
    // connection one time.
    #[tokio::test]
    async fn a_stop_is_a_success_and_closes_the_connection_one_time() {
        let fake = FakePlugin::new();
        let plugin = TestPlugin::new(&fake);
        let targets = plugin.targets();

        host(sidecar(plugin, LONG_DEADLINE), |shutdown| {
            let (fake, targets) = (fake.clone(), targets.clone());
            async move {
                until_it_serves(&targets).await;
                assert_eq!(fake.closes(), 0);
                shutdown.cancel();
            }
        })
        .await
        .expect("a process signal exits cleanly");

        assert_eq!(fake.order(), ["connect", "close"]);
        assert_eq!(registrations(&runtime_of(&targets)).await, 0);
    }

    // The engine is lost while the worker serves. The sidecar does not connect again: it
    // returns the error of the loss, so that the process exits with a failure.
    #[tokio::test]
    async fn when_the_engine_is_lost_the_sidecar_returns_its_error_and_cleans_up() {
        let fake = FakePlugin::new();
        let plugin = TestPlugin::new(&fake);
        let targets = plugin.targets();

        let error = host(sidecar(plugin, LONG_DEADLINE), |_shutdown| {
            let (fake, targets) = (fake.clone(), targets.clone());
            async move {
                until_it_serves(&targets).await;
                fake.lose(engine_shutdown("worker-a lost"));
            }
        })
        .await
        .unwrap_err();

        assert!(error.to_string().contains("worker-a lost"), "{error}");
        assert!(error.downcast_ref::<SidecarStartupError>().is_none());
        assert_eq!(fake.order(), ["connect", "close"]);
        assert_eq!(registrations(&runtime_of(&targets)).await, 0);
    }
}
