// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native engine sidecar launchers for Python.
//!
//! Exposed under `dynamo._core.backend`: `_run_sglang_sidecar` runs the
//! SGLang sidecar in the current process, and `HEALTH_CHECK_KEY` is the
//! marker key that a health-check (canary) payload carries.

use dynamo_sidecar_common::SidecarStartupError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

fn sidecar_startup_to_pyerr(error: SidecarStartupError) -> PyErr {
    match error {
        SidecarStartupError::Cli(error) => {
            let _ = error.print();
            pyo3::exceptions::PySystemExit::new_err(error.exit_code())
        }
        SidecarStartupError::Dynamo(error) => {
            pyo3::exceptions::PyValueError::new_err(error.to_string())
        }
    }
}

fn sidecar_run_to_pyerr(error: anyhow::Error) -> PyErr {
    match error.downcast::<SidecarStartupError>() {
        Ok(error) => sidecar_startup_to_pyerr(error),
        Err(error) => pyo3::exceptions::PyRuntimeError::new_err(error.to_string()),
    }
}

/// Register `dynamo._core.backend` on the parent `_core` module.
pub fn add_to_module(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent.py();
    let m = PyModule::new(py, "backend")?;
    m.add_function(wrap_pyfunction!(_run_sglang_sidecar, &m)?)?;
    m.add("HEALTH_CHECK_KEY", dynamo_backend_common::HEALTH_CHECK_KEY)?;
    parent.add_submodule(&m)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("dynamo._core.backend", &m)?;
    Ok(())
}

const SGLANG_SIDECAR_PROGRAM_NAME: &str = "dynamo-sglang-sidecar";

fn sglang_sidecar_argv(argv: Vec<String>) -> Vec<String> {
    let mut cli_argv = Vec::with_capacity(argv.len() + 1);
    cli_argv.push(SGLANG_SIDECAR_PROGRAM_NAME.to_string());
    cli_argv.extend(argv);
    cli_argv
}

/// Run the native SGLang sidecar in the current process.
///
/// SGLang's sidecar module contract passes only option arguments, while clap's
/// `try_parse_from` expects the program name at index zero. Add that stable
/// name here so Python callers use ordinary `sys.argv[1:]` semantics.
#[pyfunction]
#[pyo3(signature = (argv=None))]
fn _run_sglang_sidecar(py: Python<'_>, argv: Option<Vec<String>>) -> PyResult<()> {
    let cli_argv = sglang_sidecar_argv(argv.unwrap_or_default());
    py.detach(move || dynamo_sglang_sidecar::run(cli_argv))
        .map_err(sidecar_run_to_pyerr)
}
