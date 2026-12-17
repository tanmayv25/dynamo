// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A sidecar whose engine is a [`FakePlugin`]. A process test starts it in place of a real
//! sidecar, on the runner that each sidecar uses, and drives the fake engine with signals:
//!
//! | Signal | The fake engine |
//! |---|---|
//! | `SIGUSR1` | The readiness of the entry goes false |
//! | `SIGUSR2` | The readiness of the entry goes true |
//! | `SIGHUP` | The connection is lost |
//!
//! `SIGTERM` and `SIGINT` stop the sidecar, as they stop each sidecar.

use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use dynamo_backend_common::CommonArgs;
use dynamo_backend_common::connection::{EngineTarget, HostKind};
use dynamo_backend_common::error::engine_shutdown;
use dynamo_backend_common::testing::{FakeEntry, FakePlugin};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::watch;

/// The engine type in the capability report.
const ENGINE_TYPE: &str = "fake";

/// The message of the loss that `SIGHUP` makes. A test reads it in the log of the process.
const LOSS: &str = "the fake engine is lost";

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    common: CommonArgs,

    /// The directory of the model. The model card is made from it, and its path is the model
    /// id of the entry.
    #[arg(long)]
    model_path: String,

    /// The time that the fake engine has to give its first connection, in seconds.
    #[arg(long, default_value_t = 5)]
    startup_deadline_secs: u64,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let mut worker = args.common.worker_config();
    worker.model_name = args.model_path.clone();

    let (ready, readiness) = watch::channel(true);
    let model = args.model_path;
    let entry = FakeEntry::tokens()
        .describe(move |description| description.model = model.clone())
        .with_readiness(readiness)
        .with_pushed_kv_events(0);
    let fake = FakePlugin::new()
        .with_hosts([HostKind::Sidecar])
        .with_entries([entry]);
    follow_signals(fake.clone(), ready)?;

    let runtime = worker.runtime.clone();
    let target = EngineTarget::new("fake://engine", HostKind::Sidecar, worker);
    dynamo_sidecar_common::run(
        Arc::new(fake),
        ENGINE_TYPE,
        target,
        runtime,
        Duration::from_secs(args.startup_deadline_secs),
    )
}

/// Start the thread that drives the fake engine from the signals of the process. The
/// handlers are in place when this returns, so a signal of the test does not end the process.
fn follow_signals(fake: FakePlugin, ready: watch::Sender<bool>) -> anyhow::Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()?;
    let (mut not_ready, mut ready_again, mut lost) = {
        let _context = runtime.enter();
        (
            signal(SignalKind::user_defined1())?,
            signal(SignalKind::user_defined2())?,
            signal(SignalKind::hangup())?,
        )
    };
    std::thread::spawn(move || {
        runtime.block_on(async move {
            loop {
                tokio::select! {
                    _ = not_ready.recv() => {
                        ready.send_replace(false);
                    }
                    _ = ready_again.recv() => {
                        ready.send_replace(true);
                    }
                    _ = lost.recv() => fake.lose(engine_shutdown(LOSS)),
                }
            }
        })
    });
    Ok(())
}
