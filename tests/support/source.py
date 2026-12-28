# SPDX-License-Identifier: Apache-2.0
"""Read selected definitions without importing upstream or device libraries.

Executing an extracted body does not exercise its module imports, decorators
or patch installation. Feature tests needing those guarantees must test them
separately. The caller supplies only the globals needed by the selected body.
"""

from __future__ import annotations

import ast
import copy
from abc import ABC
from pathlib import Path
from typing import Generic, TypeVar

import pytest

from vllm_sail import envs

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(envs.__file__).resolve().parents[1]


def source_root(source: str | None, *, required: bool = False) -> Path:
    if source is None:
        if required:
            raise pytest.UsageError(
                "--require-upstream-source requires VLLM_SOURCE_ROOT"
            )
        pytest.skip("set VLLM_SOURCE_ROOT to run upstream source checks")
    root = Path(source).expanduser().resolve()
    if not (root / "vllm" / "__init__.py").is_file():
        raise pytest.UsageError(
            f"VLLM_SOURCE_ROOT must contain vllm/__init__.py: {root}"
        )
    return root


def definition(path: Path, name: str):
    node = ast.parse(path.read_text())
    for part in name.split("."):
        matches = [
            child
            for child in node.body
            if isinstance(child, ast.ClassDef | ast.FunctionDef) and child.name == part
        ]
        assert len(matches) == 1, f"Missing or ambiguous definition {name!r} in {path}"
        node = matches[0]
    return copy.deepcopy(node)


def function(relative, name, namespace):
    path = (PACKAGE_ROOT if str(relative).startswith("vllm_sail/") else ROOT) / relative
    node = definition(path, name)
    node.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[node.name]


def load_shardq_split(root, namespace, group):
    """Load the upstream PCP partitioner and ShardQ metadata with a host copy."""
    from dataclasses import dataclass, field
    from types import SimpleNamespace
    from typing import NamedTuple

    ops = root / "vllm/v1/attention/ops"
    attention = object()

    def get_pcp_group(kind):
        assert kind is attention
        return group

    namespace.update(
        NamedTuple=NamedTuple,
        field=field,
        ParallelGroup=SimpleNamespace(ATTENTION=attention),
        get_pcp_group=get_pcp_group,
        async_tensor_h2d=lambda array, device: array.copy(),
    )
    for name in ("QuerySegment", "segment_token_ids", "zigzag_partition"):
        function(ops / "pcp.py", name, namespace)
    path = ops / "shardq.py"
    namespace["ShardQMetadata"] = dataclass(slots=True)(
        function(path, "ShardQMetadata", namespace)
    )
    function(path, "can_use_q_proj_pcp", namespace)
    return function(path, "build_shardq_split", namespace)


def linear_support_base(root):
    """Exercise the real linear support checks on source-only kernel doubles."""
    directory = root / "vllm/model_executor/kernels/linear"
    namespace = {}
    function(
        directory / "../../layers/quantization/utils/quant_utils.py",
        "check_activation_quant_fallback",
        namespace,
    )
    return type(
        "LinearKernel",
        (),
        {
            name: classmethod(
                function(directory / "base.py", f"LinearKernel.{name}", namespace)
            )
            for name in (
                "is_supported_config",
                "_supports_quant_scheme",
                "executed_activation_key",
            )
        },
    )


def load_moe_oracle(upstream, name, namespace):
    """Load real shared and concrete oracle classes; does not prove module import, installation, or device behavior."""
    base_namespace = {
        "ABC": ABC,
        "Generic": Generic,
        "BackendT": TypeVar("BackendT"),
        "_UNSET": object(),
        "logger": namespace["logger"],
    }
    if name == "Fp8MoEKernelOracle" and "current_platform" in namespace:
        from typing import Literal, get_args

        config_path = upstream.parents[4] / "config/kernel.py"
        names = next(
            ast.literal_eval(node.value.slice)
            for node in ast.parse(config_path.read_text()).body
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "InTreeMoEBackend"
        )
        base_namespace.update(
            current_platform=namespace["current_platform"],
            get_args=get_args,
            InTreeMoEBackend=Literal[names],
        )
    namespace["MoEKernelOracle"] = function(
        upstream.parent / "base.py", "MoEKernelOracle", base_namespace
    )
    return function(upstream, name, namespace)


def assert_accepts_upstream_keywords(
    local, local_name, upstream_root, upstream, upstream_name
):
    """Check keyword names and variadics; this is not full call compatibility."""
    replacement = definition(
        PACKAGE_ROOT / f"vllm_sail/patch/enhancement/{local}.py", local_name
    )
    original = definition(upstream_root / f"vllm/{upstream}.py", upstream_name)
    accepted = {a.arg for a in replacement.args.args + replacement.args.kwonlyargs}
    offered = {a.arg for a in original.args.args + original.args.kwonlyargs}
    context = f"{local}:{local_name} against {upstream}:{upstream_name}"
    assert replacement.args.kwarg is not None or offered <= accepted, (
        f"{context}: missing upstream keywords {offered - accepted}"
    )
    if original.args.kwarg is not None:
        assert replacement.args.kwarg is not None, f"{context}: missing **kwargs"
    if original.args.vararg is not None:
        assert replacement.args.vararg is not None, f"{context}: missing *args"
