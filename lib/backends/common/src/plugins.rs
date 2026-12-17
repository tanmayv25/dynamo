// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine plugin registry: the engine types that are linked into an image, by name.
//!
//! An engine plugin connects Dynamo to an inference engine that runs in its own process. Its
//! crate implements [`EnginePlugin`] and registers one plugin object under the name of its
//! engine type. A host resolves the name when it starts, and then calls `connect` of the plugin:
//!
//! ```text
//!   plugin crate: register(&mut EnginePluginRegistry)
//!                          |
//!               "name" -> Arc<dyn EnginePlugin>           its hosts: plugin.hosts()
//!                          |
//!   host: resolve(HostKind, "name", &EngineParameters)    the plugin checks the parameters
//!                          |
//!          plugin.connect(&EngineTarget) -> connection -> entries
//!               |                                   |
//!   HostKind::Direct                        HostKind::Sidecar
//!   the frontend dials the engine itself    a worker process beside the engine
//! ```
//!
//! A plugin crate depends on `dynamo-backend-common` alone. Its plugin imports
//! [`crate::connection`], and its registration code imports this module:
//!
//! ```
//! use dynamo_backend_common::plugins::*;
//! ```
//!
//! # Stability
//!
//! This module can change in a minor release, and each change is listed in that release's
//! deprecation notes.
//!
//! # What belongs here
//!
//! - The registry, the parameters of an engine type, and their errors.
//! - No type that only a host names: those are in [`host`], and plugin crates do not import it.
//! - The names of the engine factory API, for an engine crate that registers a provider of an
//!   `LLMEngine` and not a plugin object. They are re-exports of the bridge module `legacy`,
//!   which makes a plugin from such a provider.

pub mod host;

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use thiserror::Error;

use crate::connection::{EnginePlugin, HostKind};

pub use crate::error::{BackendError, DynamoError, ErrorType};
pub use crate::worker::WorkerConfig;

// The engine factory API, at the path that an engine crate with a provider imports it from.
#[doc(hidden)]
pub use crate::engine::{LLMEngine, RawEngine};
#[doc(hidden)]
pub use crate::legacy::FactoryTarget as EngineTarget;
#[doc(hidden)]
pub use crate::legacy::{
    EngineBuild, EngineFactory, EngineHost, EngineKind, EngineProvider, NodeTask,
};
#[doc(hidden)]
pub use dynamo_runtime::DistributedRuntime;
#[doc(hidden)]
pub use tokio_util::sync::CancellationToken;

/// The operator's settings for one engine type. The plugin of the engine type checks them
/// ([`EnginePlugin::validate`]) and reads them from the target of each `connect`.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineParameters(serde_json::Value);

impl EngineParameters {
    /// No parameters: an empty mapping, which a struct whose fields all have defaults accepts.
    pub fn empty() -> Self {
        Self(serde_json::Value::Object(serde_json::Map::new()))
    }

    /// Parameters from a JSON object.
    pub fn from_json(json: &str) -> Result<Self, EngineProviderError> {
        let value: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| EngineProviderError::new(format!("parameters: {error}")))?;
        if !value.is_object() {
            return Err(EngineProviderError::new("parameters must be a JSON object"));
        }
        Ok(Self(value))
    }

    /// Deserialize into a plugin-owned type. Give it `#[serde(deny_unknown_fields)]` so a
    /// mistyped key fails at startup.
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, EngineProviderError> {
        T::deserialize(&self.0).map_err(|error| EngineProviderError::new(error.to_string()))
    }

    /// Reject any parameter, for an engine type that takes none.
    pub fn expect_none(&self) -> Result<(), EngineProviderError> {
        match &self.0 {
            serde_json::Value::Object(map) if map.is_empty() => Ok(()),
            _ => Err(EngineProviderError::new(
                "this engine type takes no parameters",
            )),
        }
    }
}

/// Why a plugin refuses the parameters of its engine type.
#[derive(Debug, Error)]
#[error("{message}")]
pub struct EngineProviderError {
    message: String,
}

impl EngineProviderError {
    /// Construct an error suitable for user-facing startup diagnostics.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// A plugin refuses parameters with the error that the options of its engine give.
impl From<DynamoError> for EngineProviderError {
    fn from(error: DynamoError) -> Self {
        Self::new(error.to_string())
    }
}

/// A well-formed engine address for a plugin to validate its parameters with, before any
/// target exists. An engine's options need an address, and their `validate` does not dial it.
pub const UNRESOLVED_ENGINE_URL: &str = "http://localhost:1";

/// An error from engine registration or startup resolution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EnginePluginRegistryError {
    #[error("engine type must not be empty")]
    EmptyName,
    #[error("engine type {name:?} is already registered")]
    Duplicate { name: String },
    #[error("engine type {name:?} must support at least one host")]
    NoHosts { name: String },
    #[error("unknown engine type {name:?}; available: {available}")]
    UnknownType { name: String, available: String },
    #[error(
        "engine type {engine_type:?} is not supported in {host} mode; it supports: {supported}"
    )]
    UnsupportedHost {
        engine_type: String,
        host: HostKind,
        supported: String,
    },
    #[error("invalid parameters for engine type {engine_type:?}: {source}")]
    Provider {
        engine_type: String,
        #[source]
        source: EngineProviderError,
    },
}

/// A startup-only registry of the engine plugins linked into an image.
#[derive(Clone, Default)]
pub struct EnginePluginRegistry {
    engines: BTreeMap<String, Registered>,
}

#[derive(Clone)]
struct Registered {
    plugin: Arc<dyn EnginePlugin>,
    /// The hosts that the plugin lists, each one time.
    hosts: Vec<HostKind>,
}

impl EnginePluginRegistry {
    /// Register the plugin of an engine type. The hosts that the engine type supports are the
    /// hosts that the plugin lists ([`EnginePlugin::hosts`]): a plugin lists
    /// [`HostKind::Direct`] only once the direct mode of its engine is built and tested. A
    /// host that the plugin lists twice counts once. A name that is already registered fails:
    /// the first plugin stays.
    pub fn register_plugin(
        &mut self,
        name: impl Into<String>,
        plugin: Arc<dyn EnginePlugin>,
    ) -> Result<(), EnginePluginRegistryError> {
        let name = name.into();
        if name.is_empty() {
            return Err(EnginePluginRegistryError::EmptyName);
        }
        let mut hosts = Vec::new();
        for host in plugin.hosts() {
            if !hosts.contains(host) {
                hosts.push(*host);
            }
        }
        if hosts.is_empty() {
            return Err(EnginePluginRegistryError::NoHosts { name });
        }
        if self.engines.contains_key(&name) {
            return Err(EnginePluginRegistryError::Duplicate { name });
        }
        self.engines.insert(name, Registered { plugin, hosts });
        Ok(())
    }

    /// The registered engine types, in name order.
    pub fn engine_types(&self) -> impl Iterator<Item = &str> {
        self.engines.keys().map(String::as_str)
    }

    /// The hosts the engine type `name` supports, if it is registered.
    pub fn hosts(&self, name: &str) -> Option<&[HostKind]> {
        self.engines.get(name).map(|engine| engine.hosts.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;

    use super::host::EnginePluginRegistryHostExt;
    use super::*;
    use crate::connection::{EngineConnection, EngineTarget};

    const BOTH: &[HostKind] = &[HostKind::Direct, HostKind::Sidecar];

    /// A plugin that takes no parameters and gives no connection.
    struct NoParameters {
        hosts: Vec<HostKind>,
    }

    #[async_trait]
    impl EnginePlugin for NoParameters {
        fn hosts(&self) -> &[HostKind] {
            &self.hosts
        }

        fn validate(&self, parameters: &EngineParameters) -> Result<(), EngineProviderError> {
            parameters.expect_none()
        }

        async fn connect(
            &self,
            _target: &EngineTarget,
        ) -> Result<Box<dyn EngineConnection>, DynamoError> {
            Err(crate::error::invalid_argument("not built in this test"))
        }
    }

    fn plugin(hosts: &[HostKind]) -> Arc<dyn EnginePlugin> {
        Arc::new(NoParameters {
            hosts: hosts.to_vec(),
        })
    }

    #[test]
    fn registration_rejects_an_empty_or_repeated_name() {
        let mut registry = EnginePluginRegistry::default();
        assert!(matches!(
            registry.register_plugin("", plugin(BOTH)),
            Err(EnginePluginRegistryError::EmptyName)
        ));
        registry.register_plugin("echo", plugin(BOTH)).unwrap();
        assert!(matches!(
            registry.register_plugin("echo", plugin(BOTH)),
            Err(EnginePluginRegistryError::Duplicate { name }) if name == "echo"
        ));
    }

    #[test]
    fn an_unknown_engine_type_lists_the_registered_ones() {
        let mut registry = EnginePluginRegistry::default();
        registry.register_plugin("b", plugin(BOTH)).unwrap();
        registry.register_plugin("a", plugin(BOTH)).unwrap();
        let Err(error) = registry.resolve(HostKind::Direct, "c", &EngineParameters::empty()) else {
            panic!("an unregistered engine type must not resolve");
        };
        assert_eq!(
            error.to_string(),
            r#"unknown engine type "c"; available: a, b"#
        );
    }

    #[test]
    fn an_unknown_engine_type_in_an_empty_registry_lists_none() {
        let registry = EnginePluginRegistry::default();
        let Err(error) = registry.resolve(HostKind::Direct, "c", &EngineParameters::empty()) else {
            panic!("an unregistered engine type must not resolve");
        };
        assert_eq!(
            error.to_string(),
            r#"unknown engine type "c"; available: <none>"#
        );
    }

    #[test]
    fn a_plugin_rejects_parameters_at_resolution() {
        let mut registry = EnginePluginRegistry::default();
        registry.register_plugin("echo", plugin(BOTH)).unwrap();
        assert!(
            registry
                .resolve(HostKind::Direct, "echo", &EngineParameters::empty())
                .is_ok()
        );
        let parameters = EngineParameters::from_json(r#"{"x": 1}"#).unwrap();
        let Err(error) = registry.resolve(HostKind::Sidecar, "echo", &parameters) else {
            panic!("an engine type that takes no parameters must reject one");
        };
        assert!(matches!(
            error,
            EnginePluginRegistryError::Provider { ref engine_type, .. } if engine_type == "echo"
        ));
    }

    #[test]
    fn resolution_gives_the_plugin_that_was_registered() {
        let mut registry = EnginePluginRegistry::default();
        let registered = plugin(BOTH);
        registry
            .register_plugin("echo", registered.clone())
            .unwrap();
        registry.register_plugin("other", plugin(BOTH)).unwrap();
        let Ok(resolved) = registry.resolve(HostKind::Direct, "echo", &EngineParameters::empty())
        else {
            panic!("a registered engine type must resolve");
        };
        assert!(Arc::ptr_eq(&resolved, &registered));
    }

    #[test]
    fn a_host_resolves_only_an_engine_type_that_supports_it() {
        let mut registry = EnginePluginRegistry::default();
        registry
            .register_plugin("sidecar-only", plugin(&[HostKind::Sidecar]))
            .unwrap();
        assert!(matches!(
            registry.register_plugin("nowhere", plugin(&[])),
            Err(EnginePluginRegistryError::NoHosts { .. })
        ));
        let parameters = EngineParameters::empty();
        assert!(
            registry
                .resolve(HostKind::Sidecar, "sidecar-only", &parameters)
                .is_ok()
        );
        let Err(error) = registry.resolve(HostKind::Direct, "sidecar-only", &parameters) else {
            panic!("direct mode must refuse a sidecar-only engine type");
        };
        assert_eq!(
            error.to_string(),
            r#"engine type "sidecar-only" is not supported in direct mode; it supports: sidecar"#
        );
    }

    #[test]
    fn a_host_listed_twice_is_supported_once() {
        let mut registry = EnginePluginRegistry::default();
        let hosts = [HostKind::Sidecar, HostKind::Sidecar];
        registry.register_plugin("echo", plugin(&hosts)).unwrap();
        assert_eq!(registry.hosts("echo"), Some(&[HostKind::Sidecar][..]));
        let Err(error) = registry.resolve(HostKind::Direct, "echo", &EngineParameters::empty())
        else {
            panic!("direct mode must refuse a sidecar-only engine type");
        };
        assert!(
            error.to_string().ends_with("it supports: sidecar"),
            "{error}"
        );
    }

    #[test]
    fn parameters_must_be_an_object() {
        assert!(EngineParameters::from_json("[1]").is_err());
        assert!(EngineParameters::from_json("not json").is_err());
    }
}
