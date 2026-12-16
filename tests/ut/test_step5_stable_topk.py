# SPDX-License-Identifier: Apache-2.0
"""CPU merge-gate tests for Step-5 stable Top-K dispatch."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_sail.models.step5.ops import selector_v2


@pytest.mark.parametrize(
    ("rows", "regions", "k", "sort", "paged_prefill", "expected"),
    [
        (64, 131072, 512, False, None, True),
        (128, 16385, 512, False, None, True),
        (129, 16385, 512, False, None, False),
        (128, 16384, 512, False, None, False),
        (64, 131072, 511, False, None, False),
        (64, 131072, 512, True, None, False),
        (64, 131072, 512, False, object(), False),
    ],
)
def test_stable_topk_decode_dispatch(rows, regions, k, sort, paged_prefill, expected):
    assert (
        selector_v2._use_decode_stabilization(rows, regions, k, sort, paged_prefill)
        is expected
    )


@pytest.mark.parametrize(
    ("module", "function", "expected_stride"),
    [
        ("selector_v2", "select_regions", 529),
        ("selector_decode", "_stable_decode_regions", 513),
        ("selector_prefill", "_stable_prefill_regions", 513),
    ],
)
def test_upstream_stabilization_receives_output_geometry(
    module, function, expected_stride
):
    """Pass row strides and write widths explicitly.

    Upstream vLLM 0.35 defaults these output parameters to zero.
    """
    source = Path(selector_v2.__file__).with_name(f"{module}.py")
    tree = ast.parse(source.read_text())
    body = next(node for node in tree.body if getattr(node, "name", None) == function)
    calls = [
        node
        for node in ast.walk(body)
        if isinstance(node, ast.Call)
        and "_stable_topk_regions" in ast.unparse(node.func)
    ]
    assert len(calls) == 1
    keywords = {kw.arg: kw.value for kw in calls[0].keywords}
    namespace = {
        "output": SimpleNamespace(stride=lambda dim: 529, shape=(8, 513)),
        "TOP_K": 512,
        "K": 512,
    }
    for key, expected in (("OUTPUT_ROW", expected_stride), ("OUTPUT_WIDTH", 513)):
        assert key in keywords, f"{module} does not pass {key}"
        expression = ast.Expression(keywords[key])
        assert eval(compile(expression, str(source), "eval"), {}, namespace) == expected
