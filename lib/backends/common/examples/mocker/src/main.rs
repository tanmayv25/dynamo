// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Entry point for the mocker backend example.

use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::EngineKind;
use dynamo_backend_common::connection::{EngineTarget, HostKind};
use dynamo_backend_common::legacy::LegacyPlugin;
use dynamo_backend_common::plugins::{EngineBuild, EngineFactory};

mod engine;

/// The engine type of the example. The capability report names the engine by it.
const ENGINE_TYPE: &str = "mocker";

/// The time that the engine has to start. The engine is in this process, so its `connect`
/// is the build of the engine and its `start`.
const STARTUP_DEADLINE: Duration = Duration::from_secs(30);

fn main() -> anyhow::Result<()> {
    // Parse here, so that an argument error needs no runtime.
    let (_, config) = engine::MockerBackend::from_args(None)?;
    // Each `connect` builds a new engine: an engine starts one time.
    let factory: EngineFactory = Arc::new(|_target| {
        Box::pin(async {
            let (engine, config) = engine::MockerBackend::from_args(None)?;
            Ok(EngineBuild::one(EngineKind::Llm(Arc::new(engine)), config))
        })
    });
    let plugin = LegacyPlugin::new([HostKind::Sidecar], factory);
    let runtime = config.runtime.clone();
    // The engine is in this process: the target has no address.
    let target = EngineTarget::new(String::new(), HostKind::Sidecar, config);
    dynamo_sidecar_common::run(
        Arc::new(plugin),
        ENGINE_TYPE,
        target,
        runtime,
        STARTUP_DEADLINE,
    )
}
