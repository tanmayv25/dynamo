// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The interface between Dynamo and an inference engine.
//!
//! The engine is a service. A plugin connects to it. The connection lists entries. Each entry
//! serves one model through one call.
//!
//! ```text
//!   host ── connect(target) ──> EnginePlugin
//!                                   │
//!                                   └─> EngineConnection ── entries() ──> Entry, Entry, ...
//!                                         lost()                            │
//!                                         close()                           ├─ Description
//!                                                                           ├─ readiness, loras
//!                                                                           ├─ kv_events, load,
//!                                                                           │  controls, canary
//!                                                                           └─ EntryServing
//!                                                                                Serving<P>::call
//! ```
//!
//! - [`EnginePlugin`]: one object for each engine type. It lives as long as the host.
//! - [`EngineConnection`]: one connection to one engine.
//! - [`Entry`]: one model on one payload.
//! - [`Serving`]: the one serving trait. The payload ([`Tokens`], [`Frames`] or [`Json`]) sets
//!   the types of a call. It does not set how many items a stream has.
//!
//! A plugin crate implements [`EnginePlugin`], [`EngineConnection`] and [`Serving`] for the
//! payloads that its engine has. The hosts (the sidecar worker and the direct frontend) call
//! them. `lib/backends/DESIGN.md` has the rules of each interface.
//!
//! The host owns the loop. A plugin has no code that connects again.
//!
//! 1. The host calls [`EnginePlugin::connect`]. An error says that the engine does not serve
//!    yet: the host waits and connects again.
//! 2. The host takes the entries one time ([`EngineConnection::entries`]) and checks them. It
//!    makes one model card for each entry.
//! 3. The router calls [`Serving::call`] for each request. The host follows the readiness of
//!    each entry: false is a hold.
//! 4. [`EngineConnection::lost`] resolves. The host withdraws each entry, ends the open calls,
//!    calls [`EngineConnection::close`] and connects again.
//!
//! `tests/connection_toy_plugin.rs` has a whole plugin for the tokens payload, and tests that
//! play the host.

// The file has the name of its unit, as `plugin.rs` and `entry.rs` have.
#[allow(clippy::module_inception)]
mod connection;
mod entry;
mod payload;
mod plugin;
mod serving;

pub use connection::{EngineConnection, EntryList};
pub use entry::{
    Canary, ComponentSnapshot, ControlHandler, ControlInfo, ControlKind, Controls, Description,
    Entry, EntryServing, FramesDescription, HEALTH_CHECK_KEY, KvEventSource, LoadSource,
    LoadStream, LoraAdapter, MetricsText, OnPublisherReady, Operation, PayloadKind, ReleaseRule,
    Shapes, StreamShape, TokenDescription,
};
pub use payload::{
    Frame, FrameHead, FrameKind, FrameReplyHead, Frames, Json, JsonHead, TokenHead, TokenInput,
    Tokens,
};
pub use plugin::{DEFAULT_CONNECT_TIMEOUT, EnginePlugin, EngineTarget, HostKind};
pub use serving::{AbortSlot, CallContext, ItemStream, Payload, ReplyStream, Serving};

// The two types of the plugin trait that are not of this module, so that the author of a
// plugin imports from one place.
pub use crate::plugins::{EngineParameters, EngineParametersError};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn crosses_threads<T: Send + Sync + 'static>() {}
    fn moves_to_a_thread<T: Send + 'static>() {}

    /// The hosts keep the three units as trait objects and use them from many tasks. An entry
    /// holds parts that are used one time, so it moves and is not shared.
    #[test]
    fn the_units_are_trait_objects_that_cross_threads() {
        crosses_threads::<Arc<dyn EnginePlugin>>();
        crosses_threads::<Box<dyn EngineConnection>>();
        crosses_threads::<Arc<dyn Serving<Tokens>>>();
        crosses_threads::<Arc<dyn Serving<Frames>>>();
        crosses_threads::<Arc<dyn Serving<Json>>>();
        crosses_threads::<Arc<dyn ControlHandler>>();
        crosses_threads::<EntryServing>();
        crosses_threads::<EngineTarget>();
        crosses_threads::<Description>();
        crosses_threads::<CallContext>();
        crosses_threads::<AbortSlot>();
        crosses_threads::<EntryList>();
        moves_to_a_thread::<Entry>();
        moves_to_a_thread::<ItemStream<TokenInput>>();
        moves_to_a_thread::<TokenHead>();
    }
}
