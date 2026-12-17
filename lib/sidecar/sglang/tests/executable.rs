// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::Command;

#[test]
fn executable_exposes_sglang_and_shared_sidecar_contracts() {
    let output = Command::new(env!("CARGO_BIN_EXE_dynamo-sglang-sidecar"))
        .arg("--help")
        .output()
        .expect("run dynamo-sglang-sidecar --help");

    assert!(
        output.status.success(),
        "--help failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("help output is UTF-8");
    for expected in [
        "--discovery-backend",
        "--request-plane",
        "--response-plane",
        "--event-plane",
        "--grpc-endpoint",
        "--encoder-model-path",
        "--encoder-advertise-endpoint",
        "--route-to-encoder",
        "DYN_SIDECAR_GRPC_ENDPOINT",
        "--grpc-connections",
        "DYN_SIDECAR_GRPC_CONNECTIONS",
        "--grpc-connect-attempt-timeout-secs",
        "DYN_SIDECAR_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS",
        "--grpc-retry-interval-secs",
        "DYN_SIDECAR_GRPC_RETRY_INTERVAL_SECS",
        "--grpc-startup-deadline-secs",
        "DYN_SIDECAR_GRPC_STARTUP_DEADLINE_SECS",
    ] {
        assert!(stdout.contains(expected), "help omits {expected}");
    }
}

#[test]
fn sidecar_requires_a_local_grpc_endpoint() {
    let output = Command::new(env!("CARGO_BIN_EXE_dynamo-sglang-sidecar"))
        .env_remove("DYN_SIDECAR_GRPC_ENDPOINT")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("the following required arguments were not provided"));
    assert!(stderr.contains("--grpc-endpoint <GRPC_ENDPOINT>"));
}

struct Sidecar(std::process::Child);

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn sidecar(engine: u16, logs: &std::fs::File, discovery: &std::path::Path) -> Sidecar {
    let mut command = Command::new(env!("CARGO_BIN_EXE_dynamo-sglang-sidecar"));
    // Keep these subprocess tests independent of the developer's runtime settings.
    for (key, _) in std::env::vars().filter(|(key, _)| {
        key.starts_with("DYN_") || key.starts_with("ETCD_") || key.starts_with("NATS_")
    }) {
        command.env_remove(key);
    }
    Sidecar(
        command
            .args([
                "--grpc-endpoint",
                &format!("http://127.0.0.1:{engine}"),
                "--grpc-startup-deadline-secs",
                "60",
                "--discovery-backend",
                "file",
                "--request-plane",
                "tcp",
                "--response-plane",
                "tcp",
                "--event-plane",
                "zmq",
            ])
            .env("DYN_SYSTEM_HOST", "127.0.0.1")
            .env("DYN_SYSTEM_PORT", "0")
            .env("DYN_LOG", "info")
            .env("DYN_LOGGING_CONSOLE_FORMAT", "jsonl")
            .stderr(logs.try_clone().unwrap())
            // Every CLI override must take effect before the runtime connects.
            .env("DYN_DISCOVERY_BACKEND", "invalid-backend")
            .env("DYN_REQUEST_PLANE", "invalid-transport")
            .env("DYN_RESPONSE_PLANE", "invalid-transport")
            .env("DYN_EVENT_PLANE", "invalid-transport")
            .env("DYN_FILE_KV", discovery)
            .env("DYN_ENABLE_OTEL", "false")
            .spawn()
            .expect("start sidecar"),
    )
}

async fn wait_status(child: &mut Sidecar, client: &reqwest::Client, url: &str, expected: u16) {
    tokio::time::timeout(std::time::Duration::from_secs(15), async {
        loop {
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "sidecar exited before {url} returned {expected}"
            );
            if let Ok(response) = client.get(url).send().await
                && response.status().as_u16() == expected
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("probe response within startup deadline");
}

async fn terminate(child: &mut Sidecar) {
    assert!(
        Command::new("kill")
            .args(["-TERM", &child.0.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let status = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("SIGTERM cancels initialization");
    assert!(status.success(), "sidecar shutdown failed: {status}");
}

// The system status server answers while the sidecar waits for its engine: the
// runtime is up before the first `connect`.
#[tokio::test]
async fn probes_work_before_engine_is_available() {
    let blackhole = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let unavailable_port = blackhole.local_addr().unwrap().port();
    let logs = tempfile::NamedTempFile::new().unwrap();
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();

    // No engine: runtime readiness must pass without metadata or registration.
    let discovery = tempfile::tempdir().unwrap();
    let mut child = sidecar(unavailable_port, logs.as_file(), discovery.path());
    let (_engine_connection, _) =
        tokio::time::timeout(std::time::Duration::from_secs(15), blackhole.accept())
            .await
            .expect("sidecar starts engine bootstrap")
            .unwrap();
    // DRT binds before engine bootstrap. Read the allocated port from its log;
    // the OS owns the reservation continuously, with no test/child bind race.
    let log = std::fs::read_to_string(logs.path()).unwrap();
    let address = log
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find_map(|event| {
            event["message"]
                .as_str()?
                .strip_prefix("[spawn_system_status_server] system status server bound to: ")?
                .parse::<std::net::SocketAddr>()
                .ok()
        })
        .unwrap_or_else(|| panic!("missing bound address in sidecar log: {log}"));
    assert_ne!(address.port(), 0);
    let base = format!("http://{address}");
    wait_status(&mut child, &client, &format!("{base}/live"), 200).await;
    wait_status(&mut child, &client, &format!("{base}/health"), 200).await;
    wait_status(&mut child, &client, &format!("{base}/metrics"), 200).await;
    terminate(&mut child).await;
}

#[test]
fn invalid_arguments_fail_before_runtime_configuration() {
    let mut command = Command::new(env!("CARGO_BIN_EXE_dynamo-sglang-sidecar"));
    for (key, _) in std::env::vars().filter(|(key, _)| {
        key.starts_with("DYN_") || key.starts_with("ETCD_") || key.starts_with("NATS_")
    }) {
        command.env_remove(key);
    }
    // A runtime configuration error must not mask a local argument error.
    let output = command
        .args([
            "--grpc-endpoint",
            "http://127.0.0.1:0",
            "--encoder-model-path",
            "model",
        ])
        .env("ETCD_ENDPOINTS", "://invalid")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("require --disaggregation-mode encode"),
        "{stderr}"
    );
}
