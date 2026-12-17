// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The code that the two hosts of a plugin share: the sidecar host (a worker process beside the
//! engine) and the direct host (the frontend process).
//!
//! A host owns the loop of the connection interface ([`crate::connection`]): it connects,
//! checks what the connection gives, registers the entries, follows the loss, closes and
//! connects again. This module has the parts of that loop that are the same on each host.
//!
//! - [`limits`]: the time limits, and the wait before the next `connect`.
//! - [`hosted`]: one `connect` under the timer of the host, and the connection as a host holds
//!   it, with the token that ends its open calls.
//! - [`accept`]: what a host accepts from a plugin and from a connection.
//! - [`report`]: the capability report of an entry.

pub mod accept;
pub mod hosted;
pub mod limits;
pub mod report;

/// What a capability report and a rejection say of a part of the interface that the hosts of
/// this branch do not serve.
pub const NOT_BUILT: &str = "not built on this branch";
