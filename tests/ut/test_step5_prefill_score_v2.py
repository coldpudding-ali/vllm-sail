# SPDX-License-Identifier: Apache-2.0
"""CPU merge-gate tests for Step-5 prefill score routing."""

import sys
from types import SimpleNamespace

import pytest

from vllm_sail.models.step5.ops import score_pipeline


@pytest.mark.parametrize(
    ("rows", "regions", "groups", "heads", "compact", "expected"),
    [
        (4095, 4096, 1, 4, True, (32, 16, False)),
        (4096, 4096, 1, 4, True, (16, 16, True)),
        (8191, 4096, 1, 4, True, (16, 16, True)),
        (8192, 4095, 1, 4, True, (16, 16, True)),
        (8192, 4096, 1, 4, True, (16, 32, True)),
        (8192, 8192, 1, 4, True, (16, 32, True)),
        (8192, 8193, 1, 4, True, (32, 16, False)),
        (8192, 8192, 2, 4, True, (32, 16, False)),
        (8192, 8192, 1, 8, True, (32, 8, False)),
        (8192, 8192, 1, 4, False, (32, 16, False)),
    ],
)
@pytest.mark.parametrize("capability", [(8, 0), (8, 9)])
def test_prefill_score_plan(
    monkeypatch, rows, regions, groups, heads, compact, expected, capability
):
    tensor = SimpleNamespace(
        reshape=lambda *_: tensor, pin_memory=lambda: tensor, to=lambda *_, **__: tensor
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            int32=object(),
            tensor=lambda *_, **__: tensor,
            cuda=SimpleNamespace(get_device_capability=lambda _: capability),
        ),
    )
    monkeypatch.setattr(score_pipeline, "_layer_compact", lambda *_: compact)
    monkeypatch.setattr(score_pipeline, "_layer_runtime_key", lambda *_: ())
    runtime = [None] * 9
    runtime[2] = regions
    runtime[4] = [SimpleNamespace(lengths=object(), block_table=object())]
    query = SimpleNamespace(
        shape=(rows, groups, heads, 256), device="test", stride=lambda _: 256
    )
    plan = score_pipeline.LayerScorePlan(
        runtime, (0, rows), [(0, rows, ())], query, groups, "v2"
    )
    if capability == (8, 0):
        expected = (8, 4, False)
    assert (plan.grid_cap, plan.group_rows, plan.unit_scales_h4) == expected
