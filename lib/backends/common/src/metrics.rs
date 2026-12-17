// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`EngineMetrics`]: the metrics handle of the sidecar host for one entry. It has the
//! labels of the entry. [`LifecycleGauges`]: the gauges that the host owns for each entry
//! (cleanup_time, drain_time, model_load_time). A plugin does not set them.
//!
//! `Worker` makes an `EngineMetrics` from the [`MetricsHierarchy`] of the endpoint and from
//! the model id and the served name of the entry, and makes the lifecycle gauges with it.

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_runtime::metrics::{MetricsHierarchy, create_metric, prometheus_names::labels};

use crate::error::{BackendError, DynamoError, ErrorType};

/// A metrics hierarchy with the labels of one entry. Not `Clone`: keep the instruments that
/// are made with it, not this object.
pub(crate) struct EngineMetrics {
    hierarchy: Arc<dyn MetricsHierarchy>,
    auto_labels: Arc<HashMap<String, String>>,
}

impl EngineMetrics {
    /// Wrap a hierarchy plus a model identity: the model id, and the served
    /// name that the engine reports, if it reports one.
    pub(crate) fn with_model<H>(hierarchy: H, model: &str, served_model_name: Option<&str>) -> Self
    where
        H: MetricsHierarchy + 'static,
    {
        let arc: Arc<dyn MetricsHierarchy> = Arc::new(hierarchy);
        let labels = compute_auto_labels(&*arc, Some(model), served_model_name);
        Self {
            hierarchy: arc,
            auto_labels: Arc::new(labels),
        }
    }

    /// The hierarchy that the instruments are made in.
    pub(crate) fn hierarchy(&self) -> &Arc<dyn MetricsHierarchy> {
        &self.hierarchy
    }

    /// The labels of the entry: the levels of the hierarchy, the worker id, and the model.
    pub(crate) fn auto_labels(&self) -> &Arc<HashMap<String, String>> {
        &self.auto_labels
    }
}

/// Helper: build the `const_labels` slice that goes into `create_metric`
/// — strips out the auto-injected hierarchy labels (namespace, component,
/// endpoint, worker_id) so the runtime can re-inject them. Keeps
/// model/model_name and anything else engine-specific.
fn const_labels(metrics: &EngineMetrics) -> Vec<(&str, &str)> {
    let auto_injected = [
        labels::NAMESPACE,
        labels::COMPONENT,
        labels::ENDPOINT,
        labels::WORKER_ID,
    ];
    metrics
        .auto_labels()
        .iter()
        .filter(|(k, _)| !auto_injected.contains(&k.as_str()))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

fn gauge_err(name: &str, e: anyhow::Error) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::Unknown))
        .message(format!("gauge create {name}: {e}"))
        .build()
}

/// The lifecycle gauges of the sidecar host. `Worker` emits them for each
/// entry, with no part of the plugin: operators see the close and drain
/// timing and the connect time in `/metrics`. The gauge names land in the
/// `dynamo_component_*` namespace via the runtime's
/// `build_component_metric_name`.
pub(crate) struct LifecycleGauges {
    cleanup_time_seconds: prometheus::Gauge,
    drain_time_seconds: prometheus::Gauge,
    #[allow(dead_code)]
    model_load_time_seconds: prometheus::Gauge,
}

impl LifecycleGauges {
    /// Construct + register the three lifecycle gauges. `model_load_time`
    /// is seeded with the time that `connect` took; cleanup and
    /// drain start at 0 and are populated during shutdown.
    pub(crate) fn new(
        metrics: &EngineMetrics,
        model_load_time_seconds: f64,
    ) -> Result<Self, DynamoError> {
        let labels = const_labels(metrics);
        let hierarchy = metrics.hierarchy().as_ref();
        let build = |name: &str, help: &str| {
            create_metric::<prometheus::Gauge, _>(hierarchy, name, help, &labels, None, None)
                .map_err(|e| gauge_err(name, e))
        };
        let cleanup = build(
            "cleanup_time_seconds",
            "Time spent releasing engine resources during shutdown. Set \
             by the framework once after the close of the engine connection returns.",
        )?;
        let drain = build(
            "drain_time_seconds",
            "Time spent draining in-flight work before the engine connection is closed. \
             Stays at 0 for a worker that is not a prefill worker.",
        )?;
        let model_load = build(
            "model_load_time_seconds",
            "Time the connect to the engine took to return. Set once at Worker setup.",
        )?;
        model_load.set(model_load_time_seconds);
        Ok(Self {
            cleanup_time_seconds: cleanup,
            drain_time_seconds: drain,
            model_load_time_seconds: model_load,
        })
    }

    /// Record cleanup latency. `Worker` calls this exactly once during
    /// shutdown after `close` of the connection returns.
    pub(crate) fn observe_cleanup_time(&self, seconds: f64) {
        self.cleanup_time_seconds.set(seconds);
    }

    /// Record drain latency. `Worker` calls this exactly once during
    /// graceful shutdown after the prefill drain wait returns.
    pub(crate) fn observe_drain_time(&self, seconds: f64) {
        self.drain_time_seconds.set(seconds);
    }
}

/// `served_model_name` wins over `model` for the `model_name` label;
/// both default to `model` otherwise.
fn compute_auto_labels(
    hierarchy: &dyn MetricsHierarchy,
    model: Option<&str>,
    served_model_name: Option<&str>,
) -> HashMap<String, String> {
    let mut out = HashMap::new();

    // Hierarchy chain is [DRT, namespace, component, endpoint]; chain[0]
    // is the DRT basename which doesn't correspond to a labelled level.
    let parents = hierarchy.parent_hierarchies();
    let mut chain: Vec<String> = parents.iter().map(|p| p.basename()).collect();
    chain.push(hierarchy.basename());

    let mut put = |idx: usize, key: &str| {
        if let Some(v) = chain.get(idx).filter(|s| !s.is_empty()) {
            out.insert(key.to_string(), v.clone());
        }
    };
    put(1, labels::NAMESPACE);
    put(2, labels::COMPONENT);
    put(3, labels::ENDPOINT);

    if let Some(id) = hierarchy.connection_id() {
        out.insert(labels::WORKER_ID.to_string(), format!("{:x}", id));
    }

    if let Some(m) = model.filter(|s| !s.is_empty()) {
        out.insert(labels::MODEL.to_string(), m.to_string());
        out.insert(labels::MODEL_NAME.to_string(), m.to_string());
    }
    if let Some(s) = served_model_name.filter(|s| !s.is_empty()) {
        out.insert(labels::MODEL_NAME.to_string(), s.to_string());
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standalone hierarchy for tests — no parent, no DRT, no connection_id.
    #[derive(Default)]
    struct TestHierarchy {
        registry: dynamo_runtime::metrics::MetricsRegistry,
    }

    impl TestHierarchy {
        fn new() -> Self {
            Self::default()
        }
    }

    impl MetricsHierarchy for TestHierarchy {
        fn basename(&self) -> String {
            "test".to_string()
        }
        fn parent_hierarchies(&self) -> Vec<&dyn MetricsHierarchy> {
            Vec::new()
        }
        fn get_metrics_registry(&self) -> &dynamo_runtime::metrics::MetricsRegistry {
            &self.registry
        }
    }

    #[test]
    fn with_model_populates_model_labels() {
        let labels =
            EngineMetrics::with_model(TestHierarchy::new(), "/local/path/qwen", Some("qwen3-0.6b"))
                .auto_labels()
                .clone();
        assert_eq!(labels.get("model").unwrap(), "/local/path/qwen");
        // served_model_name wins over model for the `model_name` label.
        assert_eq!(labels.get("model_name").unwrap(), "qwen3-0.6b");
    }

    #[test]
    fn empty_model_strings_do_not_emit_labels() {
        let labels = EngineMetrics::with_model(TestHierarchy::new(), "", Some(""))
            .auto_labels()
            .clone();
        assert!(!labels.contains_key("model"));
        assert!(!labels.contains_key("model_name"));
    }

    /// Multi-level test hierarchy. Mirrors production's
    /// [drt, namespace, component, endpoint] chain so
    /// `compute_auto_labels` emits dynamo_namespace / dynamo_component /
    /// dynamo_endpoint — the entries that collide with `create_metric`'s
    /// auto-injection if `LifecycleGauges::new` doesn't filter them out.
    struct NamedHierarchy {
        registry: dynamo_runtime::metrics::MetricsRegistry,
        name: String,
        parents: Vec<NamedHierarchy>,
    }

    impl MetricsHierarchy for NamedHierarchy {
        fn basename(&self) -> String {
            self.name.clone()
        }
        fn parent_hierarchies(&self) -> Vec<&dyn MetricsHierarchy> {
            self.parents
                .iter()
                .map(|p| p as &dyn MetricsHierarchy)
                .collect()
        }
        fn get_metrics_registry(&self) -> &dynamo_runtime::metrics::MetricsRegistry {
            &self.registry
        }
    }

    fn leaf(name: &str) -> NamedHierarchy {
        NamedHierarchy {
            registry: Default::default(),
            name: name.to_string(),
            parents: Vec::new(),
        }
    }

    /// Regression: `LifecycleGauges::new` must filter auto-injected
    /// hierarchy labels out of `metrics.auto_labels()` before handing to
    /// `create_metric` — otherwise `create_metric` rejects with "Label
    /// already auto-added" and the gauges silently fail to register.
    #[test]
    fn lifecycle_gauges_register_and_observe() {
        let endpoint = NamedHierarchy {
            registry: Default::default(),
            name: "generate".to_string(),
            parents: vec![leaf("drt"), leaf("dyn"), leaf("backend")],
        };
        let metrics = EngineMetrics::with_model(endpoint, "test-model", None);
        // Sanity: auto_labels contains the entries that would collide with
        // create_metric's auto-injection.
        let auto = metrics.auto_labels();
        assert_eq!(auto.get(labels::NAMESPACE).map(String::as_str), Some("dyn"));
        assert_eq!(
            auto.get(labels::COMPONENT).map(String::as_str),
            Some("backend")
        );
        assert_eq!(
            auto.get(labels::ENDPOINT).map(String::as_str),
            Some("generate")
        );

        let lifecycle = LifecycleGauges::new(&metrics, 0.0).expect("construct lifecycle gauges");
        lifecycle.observe_cleanup_time(1.5);
        lifecycle.observe_drain_time(0.25);

        let text = metrics
            .hierarchy()
            .get_metrics_registry()
            .prometheus_expfmt_combined()
            .expect("expfmt");
        // Find the data row for each gauge (skip HELP/TYPE comment lines)
        // and assert the observed value is the trailing token. Per-line
        // matching avoids false-positives where some other gauge on the
        // registry happens to read the same value.
        let data_line = |gauge: &str| -> Option<&str> {
            text.lines()
                .find(|l| l.starts_with(gauge) && !l.starts_with('#'))
        };
        let cleanup = data_line("dynamo_component_cleanup_time_seconds")
            .unwrap_or_else(|| panic!("cleanup gauge data row missing: {text}"));
        let drain = data_line("dynamo_component_drain_time_seconds")
            .unwrap_or_else(|| panic!("drain gauge data row missing: {text}"));
        assert!(cleanup.ends_with(" 1.5"), "cleanup value wrong: {cleanup}");
        assert!(drain.ends_with(" 0.25"), "drain value wrong: {drain}");
    }
}
