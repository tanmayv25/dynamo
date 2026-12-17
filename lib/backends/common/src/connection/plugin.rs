// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The plugin and the target of one `connect`.

use std::time::Duration;

use async_trait::async_trait;
use dynamo_runtime::DistributedRuntime;
use serde::de::DeserializeOwned;

use super::connection::EngineConnection;
use crate::error::{DynamoError, invalid_argument};
use crate::plugins::{EngineParameters, EngineParametersError};
use crate::worker::WorkerConfig;

/// The time limit of one `connect`: 30 s, on each host. A host can give a shorter limit in
/// the target, never a longer one.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// The process that calls a plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HostKind {
    /// The frontend connects to the engine itself. No process is beside the engine.
    Direct,
    /// A worker process beside the engine connects to it and serves the request plane.
    Sidecar,
}

impl std::fmt::Display for HostKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            HostKind::Direct => "direct",
            HostKind::Sidecar => "sidecar",
        })
    }
}

/// One object for each engine type. It lives as long as the host.
///
/// A plugin implements `connect` only. The host owns each other step: it waits and connects
/// again after an error and after a loss, so a plugin has no code that connects again. On the
/// direct host the object lives through each connection and can keep state between two
/// connections. On the sidecar host it lives for one connection. The code of a plugin is the
/// same on the two hosts.
#[async_trait]
pub trait EnginePlugin: Send + Sync + 'static {
    /// The hosts that the plugin supports. A host refuses a plugin that does not list its kind
    /// when the host starts, and does not call [`connect`](Self::connect).
    fn hosts(&self) -> &[HostKind];

    /// Check the parameters of the operator. The host calls it when it starts, before a
    /// `connect`. An error stops the start of the host. The plugin does not connect to the
    /// engine here. The default accepts each parameter. A plugin that takes no parameters
    /// calls [`EngineParameters::expect_none`] here. A plugin that reads its parameters in
    /// `connect` ([`EngineTarget::parameters_as`]) reads them here too, so that a wrong
    /// parameter stops the start of the host and is not an error of each `connect`.
    ///
    /// It gets the parameters only. A check that also reads the worker settings of the target
    /// (the role, for example) is made in `connect`, with the class invalid argument.
    fn validate(&self, _parameters: &EngineParameters) -> Result<(), EngineParametersError> {
        Ok(())
    }

    /// Connect to the engine of `target` and read what it serves. The host calls it each time
    /// it has no connection. Each call reads the engine again, so no fact of an earlier
    /// connection stays.
    ///
    /// - It returns a whole connection or an error. Nothing half-built crosses the interface.
    /// - An error is normal while the engine starts. It says that the engine does not serve
    ///   yet. The host waits and calls `connect` again: 1 s, then double, to 30 s at most.
    ///   The sidecar host stops at its startup deadline.
    /// - An error with the class invalid argument is a configuration error. The host prints
    ///   the reason. The direct host waits 30 s and calls `connect` again. The sidecar host
    ///   exits.
    /// - Give each error one class. An error with no class counts as cannot connect.
    /// - It ends at [`EngineTarget::connect_timeout`] at the latest: 30 s at most. The host
    ///   stops a `connect` that is longer.
    /// - The host can drop the future at an await: at the time limit, and when the host
    ///   stops. The plugin must then release what it started. A task that `connect` starts
    ///   lives on after the drop: start it after the last await, or give it a guard that
    ///   stops it on drop.
    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError>;
}

/// One engine that a host asks a plugin to connect to.
#[derive(Clone)]
#[non_exhaustive]
pub struct EngineTarget {
    /// The addresses of the engine: one, or a list for an engine with more than one
    /// listener. The plugin parses them.
    pub addresses: Vec<String>,
    /// The settings of the operator for this engine: those of its group and of the member.
    pub parameters: EngineParameters,
    /// The worker settings of the host. The plugin returns them in each
    /// [`Description`](super::Description), with the facts of the engine filled in.
    pub worker: WorkerConfig,
    /// The host that calls.
    pub host: HostKind,
    /// The id of this replica. It is the same for each entry of the connection. The direct
    /// host makes it from the first address, so it is the same after each `connect` and in
    /// each frontend. The sidecar host takes it from the discovery of the runtime.
    pub instance_id: u64,
    /// The time limit of this `connect`: [`DEFAULT_CONNECT_TIMEOUT`], or less when the host
    /// has less time left.
    pub connect_timeout: Duration,
    /// The runtime of the host. Only the sidecar host sets it. A connection with no entries
    /// (a follower node) runs its task on it. A plugin that needs it supports the sidecar
    /// host only.
    pub runtime: Option<DistributedRuntime>,
}

impl EngineTarget {
    /// A target with one address, no parameters and the default time limit.
    pub fn new(address: impl Into<String>, host: HostKind, worker: WorkerConfig) -> Self {
        Self {
            addresses: vec![address.into()],
            parameters: EngineParameters::empty(),
            worker,
            host,
            instance_id: 0,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            runtime: None,
        }
    }

    /// Set all the addresses. The first one is [`url`](Self::url).
    pub fn with_addresses(mut self, addresses: Vec<String>) -> Self {
        self.addresses = addresses;
        self
    }

    /// Set the settings of the operator for the engine.
    pub fn with_parameters(mut self, parameters: EngineParameters) -> Self {
        self.parameters = parameters;
        self
    }

    /// Set the id of the replica. The host does it before `connect`.
    pub fn with_instance_id(mut self, instance_id: u64) -> Self {
        self.instance_id = instance_id;
        self
    }

    /// Set the time limit of the `connect`.
    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
        self
    }

    /// Set the runtime of the host. The sidecar host does it before `connect`.
    pub fn with_runtime(mut self, runtime: DistributedRuntime) -> Self {
        self.runtime = Some(runtime);
        self
    }

    /// The first address. Empty if the target has no address.
    pub fn url(&self) -> &str {
        self.addresses.first().map(String::as_str).unwrap_or("")
    }

    /// Read the parameters as the type of the plugin. An error has the class invalid
    /// argument, so `connect` can return it as it is: the host then reads a wrong parameter
    /// as a configuration error, and not as an engine that does not serve yet. Give the type
    /// `#[serde(deny_unknown_fields)]`, so that a key with a wrong name is an error.
    pub fn parameters_as<T: DeserializeOwned>(&self) -> Result<T, DynamoError> {
        self.parameters
            .deserialize()
            .map_err(|error| invalid_argument(format!("engine parameters: {error}")))
    }
}

impl std::fmt::Debug for EngineTarget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EngineTarget")
            .field("addresses", &self.addresses)
            .field("parameters", &self.parameters)
            .field("worker", &self.worker)
            .field("host", &self.host)
            .field("instance_id", &self.instance_id)
            .field("connect_timeout", &self.connect_timeout)
            .field("has_runtime", &self.runtime.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_target_has_one_address_and_the_default_limit() {
        let target = EngineTarget::new(
            "http://localhost:50051",
            HostKind::Sidecar,
            WorkerConfig::default(),
        );
        assert_eq!(target.url(), "http://localhost:50051");
        assert_eq!(target.addresses.len(), 1);
        assert_eq!(target.connect_timeout, DEFAULT_CONNECT_TIMEOUT);
        assert_eq!(target.instance_id, 0);
        assert!(target.runtime.is_none());
        assert_eq!(target.parameters, EngineParameters::empty());
    }

    #[test]
    fn the_first_address_is_the_url() {
        let target = EngineTarget::new("ignored", HostKind::Direct, WorkerConfig::default())
            .with_addresses(vec!["http://a:1".into(), "http://b:2".into()])
            .with_instance_id(7)
            .with_connect_timeout(Duration::from_secs(1));
        assert_eq!(target.url(), "http://a:1");
        assert_eq!(target.instance_id, 7);
        assert_eq!(target.connect_timeout, Duration::from_secs(1));
        assert_eq!(
            EngineTarget::new("x", HostKind::Direct, WorkerConfig::default())
                .with_addresses(Vec::new())
                .url(),
            ""
        );
    }

    #[derive(Debug, PartialEq, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ToyParameters {
        #[serde(default)]
        retries: u32,
    }

    #[test]
    fn a_plugin_reads_its_parameters_and_a_wrong_one_is_an_invalid_argument() {
        let target = EngineTarget::new("http://a:1", HostKind::Direct, WorkerConfig::default());
        // No parameters: each field has its default.
        assert_eq!(
            target.parameters_as::<ToyParameters>().unwrap(),
            ToyParameters { retries: 0 }
        );

        let target =
            target.with_parameters(EngineParameters::from_json(r#"{"retries": 3}"#).unwrap());
        assert_eq!(
            target.parameters_as::<ToyParameters>().unwrap(),
            ToyParameters { retries: 3 }
        );

        let target =
            target.with_parameters(EngineParameters::from_json(r#"{"retry": 3}"#).unwrap());
        let error = target.parameters_as::<ToyParameters>().unwrap_err();
        assert_eq!(
            error.error_type(),
            crate::ErrorType::Backend(crate::BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("engine parameters"), "{error}");
        assert!(error.to_string().contains("retry"), "{error}");
    }

    #[test]
    fn a_host_kind_prints_its_name() {
        assert_eq!(HostKind::Direct.to_string(), "direct");
        assert_eq!(HostKind::Sidecar.to_string(), "sidecar");
    }
}
