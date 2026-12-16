# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the helpers of ``dynamo.common.backend.engine``.

Only tests that exercise actual logic: generation-stage gating. Pure
TypedDict mechanics are not tested because those are Python-language
guarantees.
"""

import pytest

from dynamo.common.backend.engine import is_generation_stage
from dynamo.common.constants import DisaggregationMode

# Framework-agnostic: routed to sample-unified-test via
# `pre_merge and gpu_0 and unified`.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.unified,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (DisaggregationMode.AGGREGATED, True),
        (DisaggregationMode.DECODE, True),
        (DisaggregationMode.PREFILL, False),
        (DisaggregationMode.ENCODE, False),
    ],
)
def test_is_generation_stage(mode, expected):
    assert is_generation_stage(mode) is expected
