# SPDX-License-Identifier: Apache-2.0
"""The pinned planner now refits measured KV capacity without a PPU patch."""

from types import SimpleNamespace as NS

import pytest

from tests.support.source import function


@pytest.mark.upstream_source
@pytest.mark.parametrize("auto", [True, False])
@pytest.mark.parametrize("measured,expected", [([9, 7], 7), ([12, None], 10), ([], 10)])
def test_final_capacity_refits_auto_context(
    upstream_source_root, auto, measured, expected
):
    calls = []
    scheduler = NS(
        num_blocks=10,
        kv_cache_groups=[32],
        pipeline_stages=[
            NS(layers={"layer0"}, bytes_per_block=16),
            NS(layers=set(), bytes_per_block=0),
        ],
        stage_groups=lambda layers: [16] if "layer0" in layers else [],
    )
    config = NS(
        cache_config=NS(), model_config=NS(original_max_model_len=-1 if auto else 1000)
    )
    planner = upstream_source_root / "vllm/v1/core/kv_cache_planning.py"
    namespace = {
        "get_kv_cache_config_builder": lambda cfg: "builder",
        "_auto_fit_max_model_len": lambda *a: calls.append(("fit", *a)),
        "_check_enough_kv_cache_memory": lambda *a: calls.append(("check", *a)),
        "update_kv_cache_capacity": lambda *a: calls.append(("update", *a)),
    }
    function(planner, "_fit_and_check_kv_cache_memory", namespace)
    finalize = function(planner, "finalize_extensible_kv_cache", namespace)
    times = [NS(num_kv_blocks=v) for v in measured]
    assert finalize(config, scheduler, times) == expected
    available = (expected - 1) * 16
    if auto:
        assert calls.pop(0) == (
            "fit",
            "builder",
            config,
            [[16], []],
            [available, 0],
            True,
        )
    assert calls == [
        ("check", "builder", config, [16], available, True),
        ("update", config, scheduler),
    ]
    assert scheduler.num_blocks == expected
    assert config.cache_config.num_gpu_blocks == expected
