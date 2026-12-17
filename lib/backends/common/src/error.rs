// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error type re-exports and constructors.
//!
//! Backends use [`DynamoError`] (the workspace-wide standardized error) with
//! [`ErrorType`] categorization. Engine-originated failures are
//! `ErrorType::Backend(BackendError::X)`. Build one with the constructor for
//! its category, or with [`backend_error`] for a category that has none:
//!
//! ```ignore
//! use dynamo_backend_common::BackendError;
//! use dynamo_backend_common::error::{backend_error, invalid_argument};
//!
//! return Err(invalid_argument(format!("bad param: {reason}")));
//! return Err(backend_error(BackendError::Unknown, "engine returned no output"));
//! ```

pub use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

/// A [`DynamoError`] for an engine-originated failure of `kind`.
pub fn backend_error(kind: BackendError, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(kind))
        .message(message)
        .build()
}

pub fn invalid_argument(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::InvalidArgument, message)
}

pub fn engine_shutdown(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::EngineShutdown, message)
}

pub fn cannot_connect(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::CannotConnect, message)
}

pub fn connection_timeout(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::ConnectionTimeout, message)
}

pub fn stream_incomplete(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::StreamIncomplete, message)
}

/// A [`DynamoError`] with the class worker unavailable: the engine is on hold and does not
/// take the call. The router passes over the replica, and the request goes to a different one.
///
/// The class is `ErrorType::WorkerUnavailable`. It has no [`BackendError`] category, so
/// [`backend_error`] cannot build it.
pub fn worker_unavailable(message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::WorkerUnavailable)
        .message(message)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_unavailable_has_the_top_level_class() {
        let error = worker_unavailable("the engine is on hold");
        assert_eq!(error.error_type(), ErrorType::WorkerUnavailable);
        assert_eq!(error.message(), "the engine is on hold");
    }

    #[test]
    fn each_backend_constructor_has_its_category() {
        let errors = [
            (invalid_argument("m"), BackendError::InvalidArgument),
            (engine_shutdown("m"), BackendError::EngineShutdown),
            (cannot_connect("m"), BackendError::CannotConnect),
            (connection_timeout("m"), BackendError::ConnectionTimeout),
            (stream_incomplete("m"), BackendError::StreamIncomplete),
        ];
        for (error, category) in errors {
            assert_eq!(error.error_type(), ErrorType::Backend(category));
            assert_eq!(error.message(), "m");
        }
    }
}
