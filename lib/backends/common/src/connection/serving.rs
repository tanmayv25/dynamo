// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one serving trait and the context of a call.

use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Deref;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::error::DynamoError;
use crate::first_token::FirstTokenNotifier;
use dynamo_runtime::engine::AsyncEngineContext;

/// What one item of a call is, and how much of it Dynamo reads.
///
/// A payload does not set the shape of a call: each stream has one item or many.
pub trait Payload: Send + Sync + 'static {
    /// What goes in before the stream.
    type Head: Send + 'static;
    /// One item of the stream in.
    type In: Send + 'static;
    /// What comes out before the stream.
    type ReplyHead: Send + 'static;
    /// One item of the stream out.
    type Out: Send + 'static;
}

/// The stream in of a call.
pub type ItemStream<T> = BoxStream<'static, T>;

/// The stream out of a call. An `Err` item ends the stream.
pub type ReplyStream<T> = BoxStream<'static, Result<T, DynamoError>>;

/// The serving object of an entry. A head and a stream go in. A head and a stream come out.
/// The payload `P` sets the four types. One plugin code serves the two hosts.
#[async_trait]
pub trait Serving<P: Payload>: Send + Sync + 'static {
    /// Serve one call. The router calls it after it selects the entry of the request. Calls
    /// run at the same time. No reply changes the state of an entry.
    ///
    /// - Give each error one class. An error before the first item out with one of these
    ///   classes says that the engine did not take the call: cannot connect, disconnected,
    ///   connection timeout, response timeout, engine shutdown, stream incomplete, worker
    ///   unavailable. An error with no class counts as cannot connect. The router then passes
    ///   over the replica for the inhibition time of the runtime (5 s by default), and a token
    ///   request goes to a different replica.
    /// - Worker overloaded says that this replica is full: the router passes over it for the
    ///   overload time of the runtime (1 s by default), and a token request goes to a
    ///   different replica.
    /// - Capacity exhausted and pool exhausted say that each replica is full: the client gets
    ///   the error, and the router passes over nothing.
    /// - Invalid argument says that the request is wrong: the client gets the error, and the
    ///   router passes over nothing.
    /// - Request cancelled and deadline exceeded: the stream ends, and the router passes over
    ///   nothing.
    /// - An `Err` item ends the stream out. After the first item, engine shutdown,
    ///   disconnected and stream incomplete make a token request migrate to a different
    ///   replica. A token call with many items in does not migrate: it ends with the error.
    /// - A cancel is the context of the call: the stream out reads `ctx.is_stopped()` or
    ///   `ctx.stopped()` between two items and ends. If the engine has a call that stops a
    ///   request, put it into the context with [`CallContext::on_abort`] before `call`
    ///   returns. The host runs it.
    /// - When the connection ends, the call wrapper of the host ends each open call with an
    ///   engine-shutdown error. A plugin does not make that error.
    /// - The plugin pulls the stream in. That is the backpressure of the call.
    /// - The stream out is `'static`: move what it needs into it.
    async fn call(
        &self,
        head: P::Head,
        input: ItemStream<P::In>,
        ctx: CallContext,
    ) -> Result<(P::ReplyHead, ReplyStream<P::Out>), DynamoError>;
}

type AbortFn = Arc<dyn Fn() -> BoxFuture<'static, ()> + Send + Sync + 'static>;

#[derive(Default)]
struct AbortState {
    abort: Option<AbortFn>,
    /// The host ran the slot when it had no abort.
    ran_empty: bool,
}

/// Where a plugin puts the abort of one call. The host keeps a copy and runs it after a cancel.
///
/// The host owns the order and the limit: for a decode call it waits for the first chunk, so
/// that the KV transfer of the prefill peer does not stay open, and one run has a time limit
/// of 5 s.
#[derive(Clone, Default)]
pub struct AbortSlot(Arc<Mutex<AbortState>>);

impl AbortSlot {
    /// True if the plugin gave an abort for the call.
    pub fn is_set(&self) -> bool {
        self.0.lock().abort.is_some()
    }

    /// Run the abort of the call. It does nothing if the plugin gave none.
    pub async fn run(&self) {
        let abort = {
            let mut state = self.0.lock();
            state.ran_empty |= state.abort.is_none();
            state.abort.clone()
        };
        if let Some(abort) = abort {
            abort().await;
        }
    }

    /// Put `abort` into the slot. True if it is too late: the host ran the slot before, when
    /// the slot had no abort, and does not run it again for that cancel.
    fn set(&self, abort: AbortFn) -> bool {
        let mut state = self.0.lock();
        state.abort = Some(abort);
        state.ran_empty
    }
}

/// The context of one call: the request id, the cancel signal, the trace context, the signal
/// for the first token and the probe mark.
///
/// It `Deref`s to `dyn AsyncEngineContext`: `id()` is the request id, and `is_stopped()`,
/// `stopped()` and `killed()` are the cancel signal. The host makes one for each call.
pub struct CallContext {
    inner: Arc<dyn AsyncEngineContext>,
    first_token: Option<FirstTokenNotifier>,
    metadata: BTreeMap<String, String>,
    abort: AbortSlot,
    is_probe: bool,
}

impl CallContext {
    /// A context with no trace context. `first_token` is the sender that
    /// [`notify_first_token`](Self::notify_first_token) fires; a call that is not a decode call
    /// has none.
    pub fn new(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<watch::Sender<bool>>,
    ) -> Self {
        Self::with_metadata(inner, first_token, BTreeMap::new())
    }

    /// A context with the metadata of the request, which has the trace context.
    pub fn with_metadata(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<watch::Sender<bool>>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        Self::with_first_token_notifier(
            inner,
            FirstTokenNotifier::for_request(first_token, None, "", None),
            metadata,
        )
    }

    /// A context with the first-token notifier of the host. The call wrapper of the host uses
    /// it, so that the abort hold and the prefill completion share one signal.
    #[doc(hidden)]
    pub fn with_first_token_notifier(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<FirstTokenNotifier>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        Self {
            inner,
            first_token,
            metadata,
            abort: AbortSlot::default(),
            is_probe: false,
        }
    }

    /// Mark the call as a probe of the host (a canary).
    pub fn with_probe(mut self, is_probe: bool) -> Self {
        self.is_probe = is_probe;
        self
    }

    /// True for a canary call of the host.
    pub fn is_probe(&self) -> bool {
        self.is_probe
    }

    /// Clone the runtime context, for a task that lives longer than `call`. It is the same
    /// `Arc` for the whole call, so its address can be the key of the call.
    pub fn inner_arc(&self) -> Arc<dyn AsyncEngineContext> {
        self.inner.clone()
    }

    /// Give the abort of this call: the engine call that stops the request. The host runs it
    /// after a cancel, at most one time for each cancel, with a time limit of 5 s. A second
    /// `on_abort` replaces the first. The host does not run it when the stream out is only
    /// dropped: release what the call holds in the `Drop` of the stream.
    ///
    /// Call it before [`Serving::call`] returns. It can come after an await of `call`. An
    /// abort that the stream out gives later can be lost: a cancel that comes first finds an
    /// empty slot, and the host does not run the slot again. `on_abort` then logs a warning.
    pub fn on_abort<F, Fut>(&self, abort: F)
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        if self.abort.set(Arc::new(move || abort().boxed())) {
            tracing::warn!(
                request_id = self.inner.id(),
                "the abort of the call came after its cancel; the engine was not told to stop"
            );
        }
    }

    /// The abort slot of this call. The host takes a copy before it gives the context to
    /// [`Serving::call`].
    pub fn abort_slot(&self) -> AbortSlot {
        self.abort.clone()
    }

    /// Tell the host that the first token is out. This releases the held abort of a decode
    /// call and publishes prefill completion when configured. A plugin normally does not call
    /// it: the host does at the first chunk that is not empty. A plugin that sees the first
    /// token on a path of its own, after it gave the context away, takes the notifier with
    /// [`first_token_notifier`](Self::first_token_notifier).
    pub fn notify_first_token(&self) {
        if let Some(notifier) = &self.first_token {
            notifier.notify();
        }
    }

    /// The sender that releases the held abort of a decode call, if the call has one.
    pub fn first_token_sender(&self) -> Option<&watch::Sender<bool>> {
        self.first_token
            .as_ref()
            .and_then(FirstTokenNotifier::abort_sender)
    }

    /// The first-token notifier of the host, if the call has one. A clone fires the same
    /// signal as [`notify_first_token`](Self::notify_first_token), one time for the call.
    pub fn first_token_notifier(&self) -> Option<&FirstTokenNotifier> {
        self.first_token.as_ref()
    }

    /// The metadata of the request. It has the trace context: the trace headers of the
    /// caller.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

impl Deref for CallContext {
    type Target = dyn AsyncEngineContext;

    fn deref(&self) -> &Self::Target {
        &*self.inner
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use dynamo_runtime::engine::AsyncEngineContextProvider;
    use dynamo_runtime::pipeline::Context;

    use super::*;

    fn context() -> CallContext {
        CallContext::new(Context::new(()).context(), None)
    }

    #[tokio::test]
    async fn an_empty_abort_slot_does_nothing() {
        let ctx = context();
        let slot = ctx.abort_slot();
        assert!(!slot.is_set());
        slot.run().await;
    }

    #[tokio::test]
    async fn the_host_runs_the_abort_that_the_plugin_gave() {
        let ctx = context();
        let slot = ctx.abort_slot();
        let runs = Arc::new(AtomicUsize::new(0));
        let counter = runs.clone();
        ctx.on_abort(move || {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        // The context goes to the plugin; the host keeps the slot.
        drop(ctx);
        assert!(slot.is_set());
        slot.run().await;
        slot.run().await;
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_second_abort_replaces_the_first() {
        let ctx = context();
        let slot = ctx.abort_slot();
        let first = Arc::new(AtomicUsize::new(0));
        let second = Arc::new(AtomicUsize::new(0));
        let counter = first.clone();
        ctx.on_abort(move || {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        let counter = second.clone();
        ctx.on_abort(move || {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        slot.run().await;
        assert_eq!(first.load(Ordering::SeqCst), 0);
        assert_eq!(second.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn an_abort_that_comes_after_the_host_ran_the_slot_is_late_and_does_not_run() {
        fn counting(runs: &Arc<AtomicUsize>) -> AbortFn {
            let runs = runs.clone();
            Arc::new(move || {
                let runs = runs.clone();
                async move {
                    runs.fetch_add(1, Ordering::SeqCst);
                }
                .boxed()
            })
        }

        // In time: the host did not run the slot yet.
        let in_time = Arc::new(AtomicUsize::new(0));
        let slot = AbortSlot::default();
        assert!(!slot.set(counting(&in_time)));
        slot.run().await;
        assert_eq!(in_time.load(Ordering::SeqCst), 1);
        // A run with an abort does not make the next abort late.
        assert!(!slot.set(counting(&in_time)));

        // Late: the cancel came first, and the host ran an empty slot.
        let late = Arc::new(AtomicUsize::new(0));
        let ctx = context();
        let slot = ctx.abort_slot();
        slot.run().await;
        assert!(slot.set(counting(&late)));
        // The abort is in the slot, and nothing ran it.
        assert!(slot.is_set());
        assert_eq!(late.load(Ordering::SeqCst), 0);
        // `on_abort` takes a late abort with no error for the plugin.
        ctx.on_abort(|| async {});
    }

    #[test]
    fn a_context_has_the_metadata_and_fires_the_first_token_signal_one_time() {
        let (sender, mut first_token) = watch::channel(false);
        let metadata = BTreeMap::from([("traceparent".to_string(), "00-trace".to_string())]);
        let ctx = CallContext::with_metadata(Context::new(()).context(), Some(sender), metadata);

        assert_eq!(ctx.metadata()["traceparent"], "00-trace");
        assert!(ctx.first_token_sender().is_some());
        assert!(!*first_token.borrow_and_update());

        // The notifier that a plugin takes fires the signal of the context.
        let notifier = ctx.first_token_notifier().expect("a notifier").clone();
        notifier.notify();
        assert!(first_token.has_changed().unwrap());
        assert!(*first_token.borrow_and_update());

        // The signal fires one time for the call.
        ctx.notify_first_token();
        assert!(!first_token.has_changed().unwrap());

        // The host gives its own notifier to the context.
        let (sender, first_token) = watch::channel(false);
        let ctx = CallContext::with_first_token_notifier(
            Context::new(()).context(),
            FirstTokenNotifier::for_request(Some(sender), None, "request", None),
            BTreeMap::new(),
        );
        ctx.notify_first_token();
        assert!(*first_token.borrow());
    }

    #[test]
    fn a_context_reads_the_cancel_and_the_probe_mark() {
        let ctx = context().with_probe(true);
        assert!(ctx.is_probe());
        assert!(!ctx.is_stopped());
        ctx.stop_generating();
        assert!(ctx.is_stopped());
        assert!(ctx.metadata().is_empty());
        assert!(ctx.first_token_sender().is_none());
    }
}
