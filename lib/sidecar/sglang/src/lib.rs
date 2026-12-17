// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo SGLang sidecar.
//!
//! Hosts a connection of [`dynamo_sglang::SglangPlugin`] in a Dynamo worker
//! beside an out-of-process SGLang engine: it parses the sidecar's command
//! line into [`dynamo_sglang::SglangEngineOptions`], and gives the shared
//! sidecar runner the plugin, with those settings as its parameters, and the
//! target of the engine. The runner starts probes and connects the runtime,
//! then calls `connect` of the plugin.
//!
//! With `--disaggregation-mode encode` the sidecar instead fronts SGLang's
//! native HTTP encoder (`--encoder-only`) as a Dynamo encode worker, and
//! `--grpc-endpoint` names the encoder's HTTP listener.

use std::sync::Arc;

use clap::{CommandFactory, FromArgMatches};
use dynamo_backend_common::connection::{EngineTarget, HostKind};
use dynamo_sglang::plugin::{self, SglangParameters};
use dynamo_sglang::{SglangEngineOptions, SglangPlugin};
use dynamo_sidecar_common::SidecarStartupError;

use args::Args;

pub mod args;

/// Endpoint that SGLang's `--sidecar` launcher injects into the sidecar process.
const SGLANG_GRPC_ENDPOINT_ENV: &str = "SGLANG_GRPC_ENDPOINT";

/// Use the injected endpoint only when neither `--grpc-endpoint` nor its env var is set.
fn parse_args(argv: Vec<String>, injected_endpoint: Option<String>) -> clap::error::Result<Args> {
    let mut command = Args::command();
    if let Some(endpoint) = injected_endpoint {
        // Leaked once per process so clap can take it as `&'static str` without its
        // `string` feature, which would change the workspace's clap build.
        let endpoint: &'static str = endpoint.leak();
        command = command.mut_arg("grpc_endpoint", |arg| {
            arg.default_value(endpoint).required(false)
        });
    }
    Args::from_arg_matches(&command.try_get_matches_from(argv)?)
}

/// The plugin and the target that connect the sidecar to the engine of
/// `options`. The plugin carries every setting of the command line; the target
/// carries the engine's address and the worker settings.
pub fn plugin_and_target(options: SglangEngineOptions) -> (SglangPlugin, EngineTarget) {
    let plugin = SglangPlugin::with_parameters(SglangParameters::from_options(&options));
    let target = EngineTarget::new(options.endpoint.as_str(), HostKind::Sidecar, options.worker);
    (plugin, target)
}

/// Parse and run the sidecar for both the Python launcher and Rust executable.
/// Startup errors retain their type so callers can preserve CLI exit codes and
/// distinguish invalid configuration from runtime failures.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = parse_args(argv, std::env::var(SGLANG_GRPC_ENDPOINT_ENV).ok())
        .map_err(SidecarStartupError::from)?;
    let options = args.engine_options();
    options.validate().map_err(SidecarStartupError::from)?;
    let runtime = options.worker.runtime.clone();
    let startup_deadline = options.transport.startup_deadline;
    let (plugin, target) = plugin_and_target(options);
    dynamo_sidecar_common::run(
        Arc::new(plugin),
        plugin::ENGINE_TYPE,
        target,
        runtime,
        startup_deadline,
    )
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::connection::EnginePlugin;

    use super::*;

    #[test]
    fn help_retains_structured_cli_exit() {
        let error = run(vec!["sidecar".into(), "--help".into()]).unwrap_err();
        let error = error.downcast::<SidecarStartupError>().unwrap();
        assert!(matches!(error, SidecarStartupError::Cli(error)
            if error.kind() == clap::error::ErrorKind::DisplayHelp));
    }

    /// The runner checks the parameters before the first `connect`, with no worker settings.
    /// The plugin of an encode sidecar has the encoder options, and the role is in the target.
    #[test]
    fn the_runner_takes_the_parameters_of_an_encode_sidecar() {
        let argv = [
            "sidecar",
            "--grpc-endpoint",
            "encoder.example:30002",
            "--disaggregation-mode",
            "encode",
            "--encoder-model-path",
            "native-model",
        ];
        let argv = argv.iter().map(|arg| arg.to_string()).collect();
        let options = parse_args(argv, None).unwrap().engine_options();
        options.validate().unwrap();
        let (plugin, target) = plugin_and_target(options);
        assert!(target.worker.disaggregation_mode.is_encode());
        plugin.validate(&target.parameters).unwrap();
    }

    #[test]
    fn injected_grpc_endpoint_is_used_only_without_explicit_endpoint() {
        let endpoint = |argv: &[&str]| {
            let argv = argv.iter().map(|arg| arg.to_string()).collect();
            parse_args(argv, Some("127.0.0.1:31001".into()))
                .unwrap()
                .sidecar
                .grpc_endpoint
        };

        assert_eq!(endpoint(&["sidecar"]).as_str(), "http://127.0.0.1:31001");
        assert_eq!(
            endpoint(&["sidecar", "--grpc-endpoint", "127.0.0.1:31003"]).as_str(),
            "http://127.0.0.1:31003"
        );
    }
}
