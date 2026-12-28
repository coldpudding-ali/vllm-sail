# SPDX-License-Identifier: Apache-2.0
"""Check the Kimi K3.1 software FP8 path in CPU CI without importing Triton."""

import ast

from tests.support.source import PACKAGE_ROOT, definition


def test_software_fp8_specialization_excludes_native_dtypes() -> None:
    quant = definition(
        PACKAGE_ROOT / "vllm_sail/patch/enhancement/models/kimi_k3_dsa_indexer.py",
        "_quant_to_fp8",
    )
    # Triton can lower statements after a constexpr early return. Only discard
    # the unselected branch, keeping any fallthrough code visible to this test.
    for stmt in quant.body:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "SW_FP8":
            stmt.orelse = []
        elif isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "not SW_FP8":
            stmt.body = []

    native_dtypes = {
        ast.unparse(node)
        for node in ast.walk(quant)
        if isinstance(node, ast.Attribute) and node.attr in {"float8e4nv", "float8e4b8"}
    }
    assert not native_dtypes, (
        f"{sorted(native_dtypes)} visible to the 810E software path. "
        "Guard native FP8 with a constexpr branch."
    )
