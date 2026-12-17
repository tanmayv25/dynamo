// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang as an engine plugin: the `sglang` engine type, for both hosts. A frontend resolves it
//! by name and dials SGLang directly, with the parameters of its target; the SGLang sidecar makes
//! the plugin itself, with its command line as [`SglangParameters`]. Both connect the same way.

use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use dynamo_backend_common::DynamoError;
use dynamo_backend_common::connection::{EngineConnection, EnginePlugin, EngineTarget, HostKind};
use dynamo_backend_common::plugins::{
    EngineParameters, EnginePluginRegistry, EnginePluginRegistryError, EngineProviderError,
};
use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_backend_common::transport::GrpcTransportConfig;
use serde::Deserialize;

use crate::GrpcEndpoint;
use crate::engine::{self, BootstrapHostFallback, SglangEncoderOptions, SglangEngineOptions};

/// The engine type SGLang registers as.
pub const ENGINE_TYPE: &str = "sglang";

/// The SGLang settings a host passes beyond the engine's address and its worker configuration.
/// A field left unset keeps [`SglangEngineOptions::new`]'s default. The sidecar sets every field
/// from its command line ([`SglangParameters::from_options`]); a direct frontend passes none.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SglangParameters {
    #[serde(default)]
    pub transport: GrpcTransportConfig,
    pub bootstrap_host: Option<String>,
    pub native_http_max_event_bytes: Option<NonZeroUsize>,
    pub structural_tag: Option<StructuralTagFlag>,
    /// The model of an encode worker. Only the sidecar sets it: a frontend
    /// hosts no encode worker.
    #[serde(skip)]
    pub encoder: SglangEncoderOptions,
}

impl SglangParameters {
    /// The parameters that rebuild `options` in `connect`: every setting but the engine's
    /// address and the worker configuration, which the target carries, and the bootstrap-host
    /// fallback, which follows the host.
    pub fn from_options(options: &SglangEngineOptions) -> Self {
        // Exhaustive, so a new option fails to compile until it is carried.
        let SglangEngineOptions {
            endpoint: _,
            transport,
            bootstrap_host,
            bootstrap_host_fallback: _,
            native_http_max_event_bytes,
            structural_tag,
            encoder,
            worker: _,
        } = options;
        Self {
            transport: *transport,
            bootstrap_host: bootstrap_host.clone(),
            native_http_max_event_bytes: Some(*native_http_max_event_bytes),
            structural_tag: structural_tag.clone(),
            encoder: encoder.clone(),
        }
    }

    fn apply(self, options: &mut SglangEngineOptions) {
        // Exhaustive, so a new parameter fails to compile until it is applied.
        let Self {
            transport,
            bootstrap_host,
            native_http_max_event_bytes,
            structural_tag,
            encoder,
        } = self;
        options.transport = transport;
        options.bootstrap_host = bootstrap_host;
        if let Some(bytes) = native_http_max_event_bytes {
            options.native_http_max_event_bytes = bytes;
        }
        options.structural_tag = structural_tag;
        options.encoder = encoder;
    }

    /// What [`SglangEngineOptions::validate`] refuses for the parameters alone, checked before
    /// the first `connect`. The direct host connects again after a wait when `connect` returns
    /// an error, so only an error of `validate` fails its startup.
    ///
    /// The checks of `SglangEngineOptions::validate` that read the role of the worker are not
    /// here: the role is in the target, which `validate` does not get. `connect` makes them,
    /// with the class invalid argument.
    fn validate(&self) -> Result<(), DynamoError> {
        self.transport.validate()
    }
}

/// The plugin of the `sglang` engine type. Each `connect` asks SGLang what it serves: its role,
/// model, parsers, listeners and KV publishers.
#[derive(Clone, Debug, Default)]
pub struct SglangPlugin {
    /// The parameters of every `connect`. `None`: each target gives its own.
    parameters: Option<SglangParameters>,
}

impl SglangPlugin {
    /// A plugin that connects with `parameters`. It does not read the parameters of a target.
    pub fn with_parameters(parameters: SglangParameters) -> Self {
        Self {
            parameters: Some(parameters),
        }
    }
}

#[async_trait]
impl EnginePlugin for SglangPlugin {
    fn hosts(&self) -> &[HostKind] {
        &[HostKind::Direct, HostKind::Sidecar]
    }

    fn validate(&self, parameters: &EngineParameters) -> Result<(), EngineProviderError> {
        let parameters = match &self.parameters {
            Some(parameters) => parameters.clone(),
            None => parameters.deserialize()?,
        };
        Ok(parameters.validate()?)
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        let parameters = match &self.parameters {
            Some(parameters) => parameters.clone(),
            None => target.parameters_as()?,
        };
        let mut options =
            SglangEngineOptions::new(GrpcEndpoint::parse(target.url(), "--engine-url")?);
        parameters.apply(&mut options);
        options.bootstrap_host_fallback = bootstrap_host_fallback(target.host);
        options.worker = target.worker.clone();
        let connection = engine::connect(options, target.connect_timeout).await?;
        Ok(Box::new(connection))
    }
}

/// Register the `sglang` engine type for both hosts. The registered plugin takes the parameters
/// of each target.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(ENGINE_TYPE, Arc::new(SglangPlugin::default()))
}

/// A prefill engine's bootstrap host falls back to this process's address in a sidecar, which
/// runs beside SGLang, and to the host the engine is dialed at from a frontend, whose own address
/// is not SGLang's.
fn bootstrap_host_fallback(host: HostKind) -> BootstrapHostFallback {
    match host {
        HostKind::Direct => BootstrapHostFallback::EndpointHost,
        _ => BootstrapHostFallback::LocalAddress,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
    use dynamo_backend_common::{BackendError, ErrorType, WorkerConfig};

    use super::*;

    fn options() -> SglangEngineOptions {
        let mut options = SglangEngineOptions::new(
            GrpcEndpoint::parse("worker.example:30001", "--engine-url").unwrap(),
        );
        options.transport = GrpcTransportConfig {
            connections: NonZeroUsize::new(3).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            retry_interval: Duration::from_secs(2),
            startup_deadline: Duration::from_secs(11),
        };
        options.bootstrap_host = Some("prefill.example".to_string());
        options.native_http_max_event_bytes = NonZeroUsize::new(4096).unwrap();
        options.structural_tag = Some(StructuralTagFlag(None));
        options.encoder = SglangEncoderOptions {
            model_path: Some("native-model".to_string()),
            tokenizer_path: Some("native-tokenizer".to_string()),
            served_model_name: Some("chat-model".to_string()),
            advertise_endpoint: Some("encoder.example:30002".to_string()),
        };
        options
    }

    #[test]
    fn parameters_carry_every_sidecar_setting_into_the_connect_options() {
        let expected = options();
        let mut rebuilt = SglangEngineOptions::new(expected.endpoint.clone());
        SglangParameters::from_options(&expected).apply(&mut rebuilt);
        assert_eq!(rebuilt.transport, expected.transport);
        assert_eq!(rebuilt.bootstrap_host, expected.bootstrap_host);
        assert_eq!(
            rebuilt.native_http_max_event_bytes,
            expected.native_http_max_event_bytes
        );
        assert_eq!(rebuilt.structural_tag, expected.structural_tag);
        assert_eq!(rebuilt.encoder, expected.encoder);
    }

    #[test]
    fn no_parameters_keep_the_defaults() {
        let defaults = SglangEngineOptions::new(options().endpoint);
        let mut rebuilt = SglangEngineOptions::new(options().endpoint);
        // What a direct frontend passes: the registered plugin deserializes no parameters.
        let none: SglangParameters = EngineParameters::empty().deserialize().unwrap();
        assert_eq!(none, SglangParameters::default());
        none.apply(&mut rebuilt);
        assert_eq!(rebuilt.transport, defaults.transport);
        assert_eq!(
            rebuilt.native_http_max_event_bytes,
            defaults.native_http_max_event_bytes
        );
        assert_eq!(rebuilt.bootstrap_host, None);
        assert_eq!(rebuilt.structural_tag, None);
    }

    #[test]
    fn registry_parameters_reject_an_unknown_key() {
        // A misspelt key, and the encoder's, which only the sidecar sets.
        for json in [
            r#"{"bootstrap_hst": "x"}"#,
            r#"{"encoder": {"model_path": "x"}}"#,
        ] {
            let parameters = EngineParameters::from_json(json).unwrap();
            assert!(
                parameters.deserialize::<SglangParameters>().is_err(),
                "{json}"
            );
        }
        let parameters = EngineParameters::from_json(r#"{"bootstrap_host": "x"}"#).unwrap();
        assert_eq!(
            parameters
                .deserialize::<SglangParameters>()
                .unwrap()
                .bootstrap_host,
            Some("x".to_string())
        );
    }

    #[test]
    fn the_registry_refuses_parameters_that_connect_would_refuse() {
        let mut registry = EnginePluginRegistry::default();
        register(&mut registry).unwrap();
        let resolve = |json: &str| {
            let parameters = EngineParameters::from_json(json).unwrap();
            registry
                .resolve(HostKind::Direct, ENGINE_TYPE, &parameters)
                .map(|_| ())
        };
        resolve(r#"{}"#).unwrap();
        // It passes serde, and the clock cannot represent it.
        let error = resolve(r#"{"transport": {"startup_deadline_secs": 18446744073709551615}}"#)
            .unwrap_err();
        assert!(
            error.to_string().contains("gRPC startup deadline"),
            "{error}"
        );
    }

    /// A key that serde refuses.
    const UNKNOWN_KEY: &str = r#"{"bootstrap_hst": "x"}"#;

    fn invalid_argument(error: &DynamoError) -> bool {
        error.error_type() == ErrorType::Backend(BackendError::InvalidArgument)
    }

    #[test]
    fn validate_refuses_bad_parameters_with_no_connect() {
        let plugin = SglangPlugin::default();
        plugin.validate(&EngineParameters::empty()).unwrap();
        let unknown = EngineParameters::from_json(UNKNOWN_KEY).unwrap();
        let error = plugin.validate(&unknown).unwrap_err();
        assert!(error.to_string().contains("bootstrap_hst"), "{error}");
        // It passes serde, and the clock cannot represent it.
        let unrepresentable = EngineParameters::from_json(
            r#"{"transport": {"startup_deadline_secs": 18446744073709551615}}"#,
        )
        .unwrap();
        let error = plugin.validate(&unrepresentable).unwrap_err();
        assert!(
            error.to_string().contains("gRPC startup deadline"),
            "{error}"
        );
    }

    fn target(parameters: &str) -> EngineTarget {
        EngineTarget::new(
            "worker.example:30001",
            HostKind::Direct,
            WorkerConfig::default(),
        )
        .with_parameters(EngineParameters::from_json(parameters).unwrap())
    }

    /// Each `connect` below ends before it dials the address of the target.
    async fn connect_error(plugin: &SglangPlugin, target: &EngineTarget) -> DynamoError {
        let Err(error) = plugin.connect(target).await else {
            panic!("the parameters must be refused");
        };
        assert!(invalid_argument(&error), "{error}");
        error
    }

    #[tokio::test]
    async fn the_registered_plugin_reads_the_parameters_of_each_target() {
        let error = connect_error(&SglangPlugin::default(), &target(UNKNOWN_KEY)).await;
        assert!(error.to_string().contains("engine parameters"), "{error}");
        assert!(error.to_string().contains("bootstrap_hst"), "{error}");
    }

    #[tokio::test]
    async fn a_plugin_with_parameters_does_not_read_the_parameters_of_the_target() {
        // Good parameters of the plugin: the bad ones of a target are not read.
        let plugin = SglangPlugin::with_parameters(SglangParameters::default());
        plugin
            .validate(&EngineParameters::from_json(UNKNOWN_KEY).unwrap())
            .unwrap();

        // Bad parameters of the plugin: they are the ones that are refused.
        let mut parameters = SglangParameters::default();
        parameters.transport.retry_interval = Duration::ZERO;
        let plugin = SglangPlugin::with_parameters(parameters);
        for parameters in [UNKNOWN_KEY, "{}"] {
            let error = plugin
                .validate(&EngineParameters::from_json(parameters).unwrap())
                .unwrap_err();
            assert!(error.to_string().contains("retry_interval"), "{error}");
            let error = connect_error(&plugin, &target(parameters)).await;
            assert!(error.to_string().contains("retry_interval"), "{error}");
            assert!(!error.to_string().contains("engine parameters"), "{error}");
        }
    }

    /// The parameters of an encode sidecar carry the encoder options, and the role is in the
    /// worker settings of the target. `validate` gets the parameters only, so it does not
    /// refuse them. `connect` reads the two: the encoder options with a language role are a
    /// configuration error, and with the encode role they are not.
    #[tokio::test]
    async fn validate_accepts_the_parameters_of_an_encode_sidecar_and_connect_checks_the_role() {
        let options = options();
        assert!(options.encoder.model_path.is_some());
        let plugin = SglangPlugin::with_parameters(SglangParameters::from_options(&options));
        plugin.validate(&EngineParameters::empty()).unwrap();

        let language = EngineTarget::new(
            "worker.example:30001",
            HostKind::Sidecar,
            WorkerConfig::default(),
        );
        let error = connect_error(&plugin, &language).await;
        assert!(
            error
                .to_string()
                .contains("the --encoder-* options require --disaggregation-mode encode"),
            "{error}"
        );

        // The encode role with a model path passes the check of the role. The address has no
        // listener, so `connect` then fails with an error that is not a configuration error.
        let unused = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = unused.local_addr().unwrap().to_string();
        drop(unused);
        let mut plugin_options = options.clone();
        plugin_options.transport.startup_deadline = Duration::from_secs(1);
        plugin_options.transport.connect_attempt_timeout = Duration::from_millis(200);
        plugin_options.transport.retry_interval = Duration::from_millis(50);
        let plugin = SglangPlugin::with_parameters(SglangParameters::from_options(&plugin_options));
        let encode = EngineTarget::new(
            address,
            HostKind::Sidecar,
            WorkerConfig {
                disaggregation_mode: dynamo_backend_common::DisaggregationMode::Encode,
                ..Default::default()
            },
        );
        plugin.validate(&encode.parameters).unwrap();
        let Err(error) = plugin.connect(&encode).await else {
            panic!("no encoder listens at the address");
        };
        assert!(!invalid_argument(&error), "{error}");
    }

    #[test]
    fn the_bootstrap_host_fallback_follows_the_host() {
        assert_eq!(
            bootstrap_host_fallback(HostKind::Direct),
            BootstrapHostFallback::EndpointHost
        );
        assert_eq!(
            bootstrap_host_fallback(HostKind::Sidecar),
            BootstrapHostFallback::LocalAddress
        );
    }
}
