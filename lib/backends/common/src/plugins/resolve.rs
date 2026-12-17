// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What only a host names: the resolution of an engine type to its plugin. Plugin crates do
//! not import this module.

use std::sync::Arc;

use super::{EngineParameters, EnginePluginRegistry, EnginePluginRegistryError, Registered};
use crate::connection::{EnginePlugin, HostKind};

mod sealed {
    /// Only the registry implements the host extension, so plugin crates cannot.
    pub trait Sealed {}

    impl Sealed for crate::plugins::EnginePluginRegistry {}
}

/// Startup resolution of a registered engine type, for hosts. Sealed: only
/// [`EnginePluginRegistry`] implements it.
pub trait EnginePluginRegistryHostExt: sealed::Sealed {
    /// The plugin of the engine type `name`, for `host`, after the plugin took `parameters`
    /// ([`EnginePlugin::validate`]). An engine type that does not list `host` is refused, so
    /// the host makes no `connect` to it.
    fn resolve(
        &self,
        host: HostKind,
        name: &str,
        parameters: &EngineParameters,
    ) -> Result<Arc<dyn EnginePlugin>, EnginePluginRegistryError>;
}

impl EnginePluginRegistryHostExt for EnginePluginRegistry {
    fn resolve(
        &self,
        host: HostKind,
        name: &str,
        parameters: &EngineParameters,
    ) -> Result<Arc<dyn EnginePlugin>, EnginePluginRegistryError> {
        let Some(Registered { plugin, hosts }) = self.engines.get(name) else {
            return Err(EnginePluginRegistryError::UnknownType {
                name: name.to_string(),
                available: if self.engines.is_empty() {
                    "<none>".to_string()
                } else {
                    self.engine_types().collect::<Vec<_>>().join(", ")
                },
            });
        };
        if !hosts.contains(&host) {
            return Err(EnginePluginRegistryError::UnsupportedHost {
                engine_type: name.to_string(),
                host,
                supported: hosts
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
            });
        }
        plugin
            .validate(parameters)
            .map_err(|source| EnginePluginRegistryError::Parameters {
                engine_type: name.to_string(),
                source,
            })?;
        Ok(plugin.clone())
    }
}
