// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The time limits of a host, and the wait of its loop.
//!
//! | Limit | Value |
//! |---|---|
//! | One `connect` | [`CONNECT_LIMIT`], and the timer of the host ends [`CONNECT_TIMER_MARGIN`] later |
//! | The wait before the next `connect` | [`Backoff`]: [`FIRST_WAIT`], then double, to [`LONGEST_WAIT`] |
//! | The wait after a rejected connection or a configuration error | [`REJECTED_WAIT`] |
//! | `close` | [`CLOSE_LIMIT`] |

use std::time::Duration;

use crate::connection::DEFAULT_CONNECT_TIMEOUT;

/// The time limit of one `connect`, on each host. A host gives it to the plugin in the target,
/// or less when it has less time left.
pub const CONNECT_LIMIT: Duration = DEFAULT_CONNECT_TIMEOUT;

/// How long after the limit of the target the host stops a `connect`. A plugin that keeps the
/// limit returns its own error, with its class, before the timer of the host ends.
pub const CONNECT_TIMER_MARGIN: Duration = Duration::from_secs(1);

/// The time limit of one `close`.
pub const CLOSE_LIMIT: Duration = Duration::from_secs(10);

/// The first wait before the next `connect`, after an error or a loss.
pub const FIRST_WAIT: Duration = Duration::from_secs(1);

/// The longest wait before the next `connect`.
pub const LONGEST_WAIT: Duration = Duration::from_secs(30);

/// The wait before the next `connect` after a rejected connection or a configuration error.
/// The operator must change something first, so the host does not try at the short wait.
pub const REJECTED_WAIT: Duration = Duration::from_secs(30);

/// The wait before the next `connect`: [`FIRST_WAIT`], then double for each wait, to
/// [`LONGEST_WAIT`] at most. A connection that registers sets it to [`FIRST_WAIT`] again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backoff {
    next: Duration,
}

impl Backoff {
    /// A backoff whose first wait is [`FIRST_WAIT`].
    pub fn new() -> Self {
        Self { next: FIRST_WAIT }
    }

    /// The wait before the next `connect`. The wait after it is two times as long.
    pub fn next_wait(&mut self) -> Duration {
        let wait = self.next;
        self.next = (wait * 2).min(LONGEST_WAIT);
        wait
    }

    /// A connection registered: the next wait is [`FIRST_WAIT`] again.
    pub fn reset(&mut self) {
        self.next = FIRST_WAIT;
    }
}

impl Default for Backoff {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limits_have_the_values_of_the_design() {
        assert_eq!(CONNECT_LIMIT, Duration::from_secs(30));
        assert_eq!(CONNECT_LIMIT, DEFAULT_CONNECT_TIMEOUT);
        assert_eq!(CONNECT_TIMER_MARGIN, Duration::from_secs(1));
        assert_eq!(CLOSE_LIMIT, Duration::from_secs(10));
        assert_eq!(FIRST_WAIT, Duration::from_secs(1));
        assert_eq!(LONGEST_WAIT, Duration::from_secs(30));
        assert_eq!(REJECTED_WAIT, Duration::from_secs(30));
    }

    #[test]
    fn the_wait_doubles_from_one_second_to_thirty_seconds() {
        let mut backoff = Backoff::new();
        let waits: Vec<u64> = (0..8).map(|_| backoff.next_wait().as_secs()).collect();
        assert_eq!(waits, [1, 2, 4, 8, 16, 30, 30, 30]);
    }

    #[test]
    fn a_connection_that_registers_sets_the_wait_to_one_second() {
        let mut backoff = Backoff::default();
        for _ in 0..4 {
            backoff.next_wait();
        }
        assert_eq!(backoff.next_wait(), Duration::from_secs(16));

        backoff.reset();
        assert_eq!(backoff.next_wait(), FIRST_WAIT);
        assert_eq!(backoff.next_wait(), Duration::from_secs(2));
    }

    /// A loop that sleeps for each wait is at the time that the waits add up to. The clock of
    /// the test is paused, so no wait is a real sleep.
    #[tokio::test(start_paused = true)]
    async fn a_loop_that_waits_is_at_the_sum_of_the_waits() {
        let start = tokio::time::Instant::now();
        let mut backoff = Backoff::new();
        let mut woke_at = Vec::new();
        for _ in 0..7 {
            tokio::time::sleep(backoff.next_wait()).await;
            woke_at.push(start.elapsed().as_secs());
        }
        assert_eq!(woke_at, [1, 3, 7, 15, 31, 61, 91]);

        backoff.reset();
        tokio::time::sleep(backoff.next_wait()).await;
        assert_eq!(start.elapsed().as_secs(), 92);
    }
}
