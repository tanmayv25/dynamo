// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One connection to one engine.

use async_trait::async_trait;
use parking_lot::Mutex;

use super::entry::Entry;
use crate::error::DynamoError;

/// One connection to one engine. A plugin returns it from
/// [`connect`](super::EnginePlugin::connect). A plugin sees the same calls on each host:
/// `connect`, then `lost` or `close`.
///
/// If the host drops a connection with no `close`, the connection must release what it
/// started. Put the release in the `Drop` of the connection type, or of a value that only the
/// connection owns. A value that an entry shares lives as long as the host has the entry or an
/// open call, so its `Drop` is too late.
#[async_trait]
pub trait EngineConnection: Send + Sync + 'static {
    /// What the engine serves. The list is for the life of the connection. It can be empty,
    /// for a follower node. Two entries of one connection have different endpoint names.
    ///
    /// The host calls it one time, after `connect`. An [`Entry`] holds parts that cannot be
    /// copied, so a second call gives an empty list. [`EntryList`] does this for a plugin.
    fn entries(&self) -> Vec<Entry>;

    /// Resolves one time: when the connection ends, or when what `connect` reported can be
    /// stale, for example when the engine started again or its identity changed. It is for
    /// the whole engine. The host follows it while it serves. Then it withdraws each entry,
    /// ends the open calls with an engine-shutdown error, calls [`close`](Self::close) and
    /// connects again. On the sidecar host the next `connect` is in a new process: the
    /// process exits with the code 1. The default never resolves.
    ///
    /// The host drops the future when it stops for a different reason. Do not use it to
    /// release a resource.
    async fn lost(&self) -> DynamoError {
        std::future::pending().await
    }

    /// Close the client. It does not stop the engine. The host calls it after a loss, when
    /// the host stops, and for a connection that it rejects. It has a time limit of 10 s. The
    /// call wrapper of the host ends each open call before the host calls `close`, so `close`
    /// does not end them. A second call does nothing.
    async fn close(&self);
}

/// Holds the entries of a connection until the host takes them.
#[derive(Default)]
pub struct EntryList(Mutex<Vec<Entry>>);

impl EntryList {
    /// Hold the entries that `connect` made.
    pub fn new(entries: Vec<Entry>) -> Self {
        Self(Mutex::new(entries))
    }

    /// The entries, one time. A later call gives an empty list.
    pub fn take(&self) -> Vec<Entry> {
        std::mem::take(&mut *self.0.lock())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::stream::BoxStream;

    use super::*;
    use crate::connection::{
        CallContext, Description, EntryServing, Json, JsonHead, ReplyStream, Serving,
    };
    use crate::worker::WorkerConfig;

    struct NoReply;

    #[async_trait]
    impl Serving<Json> for NoReply {
        async fn call(
            &self,
            _head: JsonHead,
            _input: BoxStream<'static, serde_json::Value>,
            _ctx: CallContext,
        ) -> Result<((), ReplyStream<serde_json::Value>), DynamoError> {
            Err(crate::error::invalid_argument("not served in this test"))
        }
    }

    struct OneEntry(EntryList);

    #[async_trait]
    impl EngineConnection for OneEntry {
        fn entries(&self) -> Vec<Entry> {
            self.0.take()
        }

        async fn close(&self) {}
    }

    #[tokio::test]
    async fn a_connection_gives_its_entries_one_time() {
        let entry = Entry::new(
            Description::new("model", WorkerConfig::default()),
            EntryServing::Json(Arc::new(NoReply)),
        );
        let connection: Box<dyn EngineConnection> = Box::new(OneEntry(EntryList::new(vec![entry])));
        assert_eq!(connection.entries().len(), 1);
        assert!(connection.entries().is_empty());
        connection.close().await;
    }

    #[tokio::test(start_paused = true)]
    async fn the_default_lost_does_not_resolve() {
        let connection = OneEntry(EntryList::default());
        let lost = tokio::time::timeout(std::time::Duration::from_millis(20), connection.lost());
        assert!(lost.await.is_err());
    }
}
