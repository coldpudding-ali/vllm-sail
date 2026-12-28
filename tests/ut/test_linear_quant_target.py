# SPDX-License-Identifier: Apache-2.0
"""A grouped projection must retain the checkpoint's INT8 scale parameter."""

import re
from types import MappingProxyType
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

pytestmark = pytest.mark.upstream_source


@pytest.fixture
def matching(upstream_source_root):
    class LinearBase:
        pass

    class ColumnParallelLinear(LinearBase):
        pass

    class DeepseekV4GroupedWoA(ColumnParallelLinear):
        pass

    root = upstream_source_root / "vllm/model_executor/layers/quantization"
    namespace = {"re": re, "MappingProxyType": MappingProxyType}
    function(root / "utils/config_utils.py", "is_equal_or_regex_match", namespace)
    for name in ("_find_first_match", "_match_fused_layer", "find_matched_target"):
        function(root / "compressed_tensors/utils.py", name, namespace)
    return NS(match=namespace["find_matched_target"], layer=DeepseekV4GroupedWoA())


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("targets", [("Linear",), ("re:^Linear$",), ()])
def test_inherited_linear_target(matching, linear, targets):
    layer = matching.layer if linear else object()
    result = matching.match("layers.0.attn.wo_a", layer, targets)
    assert result == ("Linear" if linear and "Linear" in targets else None)


@pytest.mark.parametrize("target", ["layers.0.attn.wo_a", "re:.*wo_a", "Grouped"])
def test_existing_specific_target_wins(matching, target):
    assert (
        matching.match("layers.0.attn.wo_a", matching.layer, ("Linear", target))
        == target
    )


@pytest.mark.parametrize("ignored", [False, True])
def test_real_scheme_lookup_preserves_ignore(matching, upstream_source_root, ignored):
    path = upstream_source_root / (
        "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py"
    )
    get_scheme = function(
        path,
        "CompressedTensorsConfig.get_scheme_dict",
        {
            "find_matched_target": matching.match,
            "should_ignore_layer": lambda *args, **kwargs: ignored,
        },
    )
    scheme = {"weights": object(), "format": "int-quantized"}
    config = NS(
        ignore=[], packed_modules_mapping={}, target_scheme_map={"Linear": scheme}
    )
    result = get_scheme(config, matching.layer, "layers.0.attn.wo_a")
    assert result is (None if ignored else scheme)
