// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One `connect` under the timer of the host, and the connection as a host holds it.

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use super::limits::{CLOSE_LIMIT, CONNECT_LIMIT, CONNECT_TIMER_MARGIN};
use crate::connection::{EngineConnection, EnginePlugin, EngineTarget, Entry};
use crate::error::{DynamoError, connection_timeout};

/// Call `connect` of the plugin under the timer of the host.
///
/// The limit of the `connect` is `target.connect_timeout`, and [`CONNECT_LIMIT`] at most. The
/// timer ends [`CONNECT_TIMER_MARGIN`] after it: the host then drops the `connect` and gives an
/// error with the class connection timeout. A plugin that keeps the limit returns before that,
/// and the host gives its result as it is.
///
/// To cancel the `connect`, drop this future.
pub async fn connect_with_limit(
    plugin: &dyn EnginePlugin,
    target: &EngineTarget,
) -> Result<Box<dyn EngineConnection>, DynamoError> {
    let limit = target.connect_timeout.min(CONNECT_LIMIT);
    match tokio::time::timeout(limit + CONNECT_TIMER_MARGIN, plugin.connect(target)).await {
        Ok(result) => result,
        Err(_) => Err(connection_timeout(format!(
            "connect to '{}' did not end in {limit:?}; the host stopped it",
            target.url()
        ))),
    }
}

/// How the `close` of a connection ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseOutcome {
    /// `close` of the plugin returned.
    Closed,
    /// `close` of the plugin did not return: the host stopped it at [`CLOSE_LIMIT`], or the
    /// task that called it stopped first.
    NotEnded,
}

/// A connection as a host holds it. A clone is the same connection: the tasks of a host share
/// it.
///
/// It has the calls token of the connection. The call wrapper of the host ends each open call
/// when the token fires. [`close`](Self::close) fires it before it calls `close` of the
/// plugin, so a plugin does not end its open calls.
#[derive(Clone)]
pub struct HostedConnection {
    inner: Arc<Inner>,
}

struct Inner {
    connection: Box<dyn EngineConnection>,
    calls: CancellationToken,
    /// `None` until `close` starts. `close` holds the lock to its end, so a second caller
    /// waits for the first one and gets its outcome.
    closed: tokio::sync::Mutex<Option<CloseOutcome>>,
}

impl HostedConnection {
    /// Hold a connection that `connect` gave.
    pub fn new(connection: Box<dyn EngineConnection>) -> Self {
        Self {
            inner: Arc::new(Inner {
                connection,
                calls: CancellationToken::new(),
                closed: tokio::sync::Mutex::new(None),
            }),
        }
    }

    /// The entries of the connection, one time. A later call gives an empty list.
    pub fn entries(&self) -> Vec<Entry> {
        self.inner.connection.entries()
    }

    /// The calls token. It fires when the connection ends: the open calls then end with an
    /// engine-shutdown error.
    pub fn calls_token(&self) -> CancellationToken {
        self.inner.calls.clone()
    }

    /// Resolves when the plugin reports the loss of the connection.
    pub async fn lost(&self) -> DynamoError {
        self.inner.connection.lost().await
    }

    /// End the connection: fire the calls token, then call `close` of the plugin under
    /// [`CLOSE_LIMIT`]. `close` of the plugin runs one time for the connection. A later call
    /// waits for the first one and gives its outcome.
    pub async fn close(&self) -> CloseOutcome {
        let mut closed = self.inner.closed.lock().await;
        if let Some(outcome) = *closed {
            return outcome;
        }
        self.inner.calls.cancel();
        // Set before the await: if the caller is dropped inside `close` of the plugin, a later
        // caller does not call it a second time.
        *closed = Some(CloseOutcome::NotEnded);
        let outcome = match tokio::time::timeout(CLOSE_LIMIT, self.inner.connection.close()).await {
            Ok(()) => CloseOutcome::Closed,
            Err(_) => {
                tracing::warn!(
                    limit = ?CLOSE_LIMIT,
                    "close of the engine connection did not end in its time limit; the host stopped it"
                );
                CloseOutcome::NotEnded
            }
        };
        *closed = Some(outcome);
        outcome
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use futures::FutureExt;
    use tokio::time::Instant;

    use super::*;
    use crate::connection::HostKind;
    use crate::error::{BackendError, ErrorType, cannot_connect, engine_shutdown};
    use crate::testing::FakePlugin;
    use crate::worker::WorkerConfig;

    fn target() -> EngineTarget {
        EngineTarget::new(
            "http://127.0.0.1:30001",
            HostKind::Sidecar,
            WorkerConfig::default(),
        )
    }

    async fn hosted(fake: &FakePlugin) -> HostedConnection {
        let connection = connect_with_limit(fake, &target())
            .await
            .expect("the fake engine is up");
        HostedConnection::new(connection)
    }

    #[tokio::test(start_paused = true)]
    async fn a_connect_inside_the_limit_gives_the_connection() {
        let fake = FakePlugin::new();
        let start = Instant::now();

        let connection = connect_with_limit(&fake, &target()).await;

        assert!(connection.is_ok());
        assert_eq!(start.elapsed(), Duration::ZERO);
        assert_eq!(fake.connects(), 1);
        assert_eq!(fake.dropped_connects(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_host_stops_a_connect_that_passes_the_limit_and_drops_it() {
        let fake = FakePlugin::new();
        fake.hang_connect();
        let start = Instant::now();

        let error = connect_with_limit(&fake, &target())
            .await
            .err()
            .expect("the timer of the host ends the connect");

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert_eq!(
            error.message(),
            "connect to 'http://127.0.0.1:30001' did not end in 30s; the host stopped it"
        );
        assert_eq!(start.elapsed(), CONNECT_LIMIT + CONNECT_TIMER_MARGIN);
        assert_eq!(fake.dropped_connects(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn the_timer_follows_a_shorter_limit_of_the_target() {
        let fake = FakePlugin::new();
        fake.hang_connect();
        let target = target().with_connect_timeout(Duration::from_secs(5));
        let start = Instant::now();

        let error = connect_with_limit(&fake, &target).await.err().unwrap();

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert_eq!(
            start.elapsed(),
            Duration::from_secs(5) + CONNECT_TIMER_MARGIN
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_longer_limit_of_the_target_is_cut_to_thirty_seconds() {
        let fake = FakePlugin::new();
        fake.hang_connect();
        let target = target().with_connect_timeout(Duration::from_secs(120));
        let start = Instant::now();

        let error = connect_with_limit(&fake, &target).await.err().unwrap();

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert_eq!(start.elapsed(), CONNECT_LIMIT + CONNECT_TIMER_MARGIN);
    }

    /// A plugin that keeps the limit of the target fails at the limit with its own class. The
    /// timer of the host ends one second later, so the error of the plugin is the result.
    #[tokio::test(start_paused = true)]
    async fn the_error_of_the_plugin_wins_inside_the_margin() {
        let fake = FakePlugin::new();
        fake.hang_connect();
        let engine = fake.clone();
        tokio::spawn(async move {
            tokio::time::sleep(CONNECT_LIMIT).await;
            engine.fail_next_connects([cannot_connect("the engine does not serve yet")]);
            engine.release_connect();
        });
        let start = Instant::now();

        let error = connect_with_limit(&fake, &target()).await.err().unwrap();

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        assert_eq!(error.message(), "the engine does not serve yet");
        assert_eq!(start.elapsed(), CONNECT_LIMIT);
        assert_eq!(fake.dropped_connects(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_caller_cancels_a_connect_when_it_drops_it() {
        let fake = FakePlugin::new();
        fake.hang_connect();
        let target = target();

        tokio::select! {
            _ = connect_with_limit(&fake, &target) => panic!("the connect hangs"),
            _ = tokio::time::sleep(Duration::from_secs(2)) => {}
        }

        assert_eq!(fake.connects(), 1);
        assert_eq!(fake.dropped_connects(), 1);
    }

    #[tokio::test]
    async fn the_entries_come_out_one_time() {
        let fake = FakePlugin::new();
        let hosted = hosted(&fake).await;

        assert_eq!(hosted.entries().len(), 1);
        assert!(hosted.entries().is_empty());
    }

    #[tokio::test]
    async fn close_fires_the_calls_token_before_close_of_the_plugin() {
        let fake = FakePlugin::new();
        let hosted = hosted(&fake).await;
        let calls = hosted.calls_token();
        let fired_at_close = Arc::new(AtomicBool::new(false));
        fake.at_close({
            let calls = calls.clone();
            let fired_at_close = fired_at_close.clone();
            move || fired_at_close.store(calls.is_cancelled(), Ordering::SeqCst)
        });
        assert!(!calls.is_cancelled());

        assert_eq!(hosted.close().await, CloseOutcome::Closed);

        assert!(
            fired_at_close.load(Ordering::SeqCst),
            "the calls token fires before close of the plugin"
        );
        assert!(calls.is_cancelled());
    }

    #[tokio::test]
    async fn close_of_the_plugin_runs_one_time() {
        let fake = FakePlugin::new();
        let hosted = hosted(&fake).await;
        let shared = hosted.clone();

        let (first, second) = tokio::join!(hosted.close(), shared.close());
        let third = hosted.close().await;

        assert_eq!(
            [first, second, third],
            [CloseOutcome::Closed; 3],
            "each caller gets the outcome of the one close"
        );
        assert_eq!(fake.closes(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn the_host_stops_a_close_that_hangs_at_ten_seconds() {
        let fake = FakePlugin::new();
        fake.hang_close();
        let hosted = hosted(&fake).await;
        let start = Instant::now();

        assert_eq!(hosted.close().await, CloseOutcome::NotEnded);
        assert_eq!(start.elapsed(), CLOSE_LIMIT);
        assert!(hosted.calls_token().is_cancelled());

        // A later call does not wait and does not call the plugin again.
        assert_eq!(hosted.close().await, CloseOutcome::NotEnded);
        assert_eq!(start.elapsed(), CLOSE_LIMIT);
        assert_eq!(fake.closes(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_close_whose_caller_stops_is_not_called_again() {
        let fake = FakePlugin::new();
        fake.hang_close();
        let hosted = hosted(&fake).await;

        tokio::select! {
            _ = hosted.close() => panic!("the close hangs"),
            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
        }

        assert_eq!(hosted.close().await, CloseOutcome::NotEnded);
        assert_eq!(fake.closes(), 1);
    }

    #[tokio::test]
    async fn lost_gives_the_error_of_the_connection() {
        let fake = FakePlugin::new();
        let hosted = hosted(&fake).await;
        assert!(
            hosted.lost().now_or_never().is_none(),
            "a connection that serves is not lost"
        );

        fake.lose(engine_shutdown("the engine stopped"));

        let error = hosted.lost().await;
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert_eq!(error.message(), "the engine stopped");
    }

    #[test]
    fn the_tasks_of_a_host_share_a_hosted_connection() {
        fn crosses_threads<T: Clone + Send + Sync + 'static>() {}
        crosses_threads::<HostedConnection>();
    }
}
