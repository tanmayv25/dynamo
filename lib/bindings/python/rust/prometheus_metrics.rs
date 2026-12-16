// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PyO3 bindings for registering Prometheus exposition callbacks.

use pyo3::prelude::*;
use std::sync::Arc;

use crate::rs::metrics::{MetricsHierarchy, PrometheusExpositionFormatCallback};

/// Wrap a Python callable into the Rust expfmt callback shape. Logs and
/// returns an empty string on Python-side failures so a single broken
/// callback can't poison the scrape.
fn wrap_py_expfmt_callback(
    callback: Py<PyAny>,
    source: &'static str,
) -> PrometheusExpositionFormatCallback {
    Arc::new(move || {
        Python::attach(|py| match callback.call0(py) {
            Ok(result) => match result.extract::<String>(py) {
                Ok(text) => Ok(text),
                Err(e) => {
                    tracing::error!(error = %e, source, "expfmt callback must return a string");
                    Ok(String::new())
                }
            },
            Err(e) => {
                tracing::error!(error = %e, source, "expfmt callback raised");
                Ok(String::new())
            }
        })
    })
}

/// What a typed callback returns: `[(name, help, type, [(sample, [(k, v)], value)])]`.
///
/// Extracted natively by pyo3 -- deliberately not JSON or any other string, so
/// the structure never round-trips through text on either side of the boundary.
type PyTypedFamilies = Vec<(
    String,
    String,
    String,
    String,
    Vec<(String, Vec<(String, String)>, f64, Option<f64>)>,
)>;

/// Wrap a Python callable returning typed families into the Rust callback shape.
fn wrap_py_typed_callback(
    callback: Py<PyAny>,
    source: &'static str,
) -> crate::rs::metrics::PrometheusTypedCallback {
    Arc::new(move || {
        // Hold the GIL only for the call and the extraction. Building families
        // is pure Rust, and the point of the typed contract is to give the
        // engine its GIL time back.
        let typed: PyTypedFamilies = Python::attach(|py| {
            let result = callback
                .call0(py)
                .map_err(|e| anyhow::anyhow!("{source} typed callback raised: {e}"))?;
            result.extract(py).map_err(|e| {
                anyhow::anyhow!("{source} typed callback returned an unexpected shape: {e}")
            })
        })?;

        Ok(crate::rs::metrics::prom_typed::build_families(
            typed
                .into_iter()
                .map(|(name, help, kind, unit, samples)| {
                    crate::rs::metrics::prom_typed::TypedFamily {
                        name,
                        help,
                        kind,
                        unit,
                        samples: samples
                            .into_iter()
                            .map(|(name, labels, value, timestamp)| {
                                crate::rs::metrics::prom_typed::TypedSample {
                                    name,
                                    labels: labels.into_iter().collect(),
                                    value,
                                    timestamp,
                                }
                            })
                            .collect(),
                    }
                })
                .collect(),
        ))
    })
}

/// Callback-registration handle exposed as `endpoint.metrics` in Python.
#[pyclass]
#[derive(Clone)]
pub struct RuntimeMetrics {
    hierarchy: Arc<dyn MetricsHierarchy>,
}

impl RuntimeMetrics {
    /// Create from Endpoint
    pub fn from_endpoint(endpoint: dynamo_runtime::component::Endpoint) -> Self {
        Self {
            hierarchy: Arc::new(endpoint),
        }
    }
}

#[pymethods]
impl RuntimeMetrics {
    /// Register a callback that returns Prometheus exposition text. The
    /// returned text is appended to the `/metrics` endpoint output.
    fn register_prometheus_expfmt_callback(&self, callback: Py<PyAny>) -> PyResult<()> {
        // Register on this hierarchy level only — combined scrapes traverse
        // children, so registering on parents would double-count.
        self.hierarchy
            .get_metrics_registry()
            .add_expfmt_callback(wrap_py_expfmt_callback(callback, "RuntimeMetrics"));
        Ok(())
    }

    /// Register a callback returning typed metric families, which feed the
    /// OTLP export. Independent of the exposition-text callback above: a
    /// registry that should reach both surfaces registers both.
    fn register_prometheus_typed_callback(&self, callback: Py<PyAny>) -> PyResult<()> {
        self.hierarchy
            .get_metrics_registry()
            .add_typed_callback(wrap_py_typed_callback(callback, "RuntimeMetrics"));
        Ok(())
    }
}
