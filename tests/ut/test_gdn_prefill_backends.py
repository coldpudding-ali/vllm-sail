# SPDX-License-Identifier: Apache-2.0
"""Exercise copied GDN backend routing without importing device libraries.

The PPU PLA profiling section at the end also covers the two behaviours the
profiling KV budget depends on: the sized prefill warmup of the first PLA
layer, and the staging-buffer reuse in ``forward_pla``'s final-state copy.
"""

import ast
import builtins
import dis
import inspect
import itertools
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from tests.support.source import ROOT, definition, function

PATCH = "vllm_sail/patch/enhancement/attention/gdn.py"


@pytest.mark.parametrize(
    "is_cuda,is_ppu,capability,active",
    [
        (True, True, 89, "pla"),
        (True, False, 90, "flashinfer"),
        (False, False, 0, "triton"),
    ],
    ids=["test-accelerator", "cuda-platform", "cpu-platform"],
)
def test_e2e_platform_double_preserves_resolver_routes(
    monkeypatch, is_cuda, is_ppu, capability, active
):
    module = NS(current_platform=None)
    stub = function(
        "tests/e2e/gdn/test_gdn_pla_prefill.py",
        "_stub_platform",
        {"gdn_mod": module, "SimpleNamespace": NS},
    )
    stub(monkeypatch, is_cuda=is_cuda, is_ppu=is_ppu, capability=capability)
    namespace = {
        "current_platform": module.current_platform,
        "envs": NS(VLLM_BATCH_INVARIANT=False),
        "_pla_prefill_supported": lambda _: True,
    }
    config = NS(
        additional_config={},
        model_config=NS(
            hf_text_config=NS(linear_key_head_dim=128, linear_value_head_dim=128)
        ),
    )
    assert function(PATCH, "_resolve_gdn_prefill_backend", namespace)(config) == (
        "auto",
        active,
    )
    assert module.current_platform.is_rocm() is False


@pytest.fixture
def resolve(monkeypatch):
    def run(
        device,
        backend="auto",
        *,
        head_k=128,
        head_v=128,
        dtype="bfloat16",
        available=True,
        xpu_available=True,
        pla=True,
        batch_invariant=False,
        capability=89,
        cuda_runtime=13,
        mi3xx=False,
        gfx1151=False,
        hip_available=False,
        hip_helper=None,
        unsupported_reasons=(),
        helper=None,
        body=PATCH,
    ):
        warnings = []
        platform = NS(
            device_name=device,
            is_ppu=lambda: device == "ppu",
            is_cuda=lambda: device in ("ppu", "cuda"),
            is_rocm=lambda: device == "rocm",
            is_xpu=lambda: device == "xpu",
            is_device_capability=lambda value: capability == value,
            is_device_capability_family=lambda value: capability // 10 == value // 10,
            get_cuda_runtime_major=lambda: cuda_runtime,
        )

        def aiter_available():
            assert device == "rocm"
            return available

        config = NS(
            additional_config={"gdn_prefill_backend": backend},
            model_config=NS(
                hf_text_config=NS(
                    linear_key_head_dim=head_k, linear_value_head_dim=head_v
                ),
                dtype=dtype,
            ),
        )

        def hip_kernel_available():
            assert device == "rocm"
            return hip_available

        namespace = {
            "current_platform": platform,
            "envs": NS(VLLM_BATCH_INVARIANT=batch_invariant),
            "rocm_aiter_ops": NS(is_gdn_flydsl_prefill_available=aiter_available),
            "torch": NS(bfloat16="bfloat16", float16="float16"),
            "logger": NS(warning_once=lambda *args: warnings.append(args)),
            "_pla_prefill_supported": lambda _: pla,
            "xpu_gdn_kernel_available": lambda: xpu_available,
            "is_hip_gdn_available": hip_kernel_available,
        }

        def reasons(candidate, key_dim, value_dim):
            assert candidate is config
            assert (key_dim, value_dim) == (head_k, head_v)
            if helper is not None:
                return helper(candidate, key_dim, value_dim)
            return list(unsupported_reasons)

        namespace["_aiter_flydsl_unsupported_reasons"] = reasons
        namespace["_hip_gdn_unsupported_reasons"] = hip_helper or (
            lambda *_: list(unsupported_reasons)
        )
        rocm = ModuleType("vllm.platforms.rocm")
        rocm.on_mi3xx = lambda: mi3xx
        rocm.on_gfx1151 = lambda: gfx1151
        monkeypatch.setitem(sys.modules, rocm.__name__, rocm)
        result = function(body, "_resolve_gdn_prefill_backend", namespace)(config)
        return result, warnings

    return run


@pytest.mark.parametrize("backend", ["auto", "flashinfer", "pla", "cutedsl"])
def test_batch_invariant_prefill_keeps_ppu_on_triton(resolve, backend):
    route, _ = resolve("ppu", backend, capability=90, batch_invariant=True)
    assert route == (backend, "triton")


@pytest.mark.parametrize("backend", ["auto", "flashinfer"])
def test_batch_invariant_cuda_retains_flashinfer(resolve, backend):
    route, _ = resolve("cuda", backend, capability=90, batch_invariant=True)
    assert route == (backend, "flashinfer")


def test_rocm_explicit_aiter_prefill_uses_supported_kernel(resolve):
    result, warnings = resolve("rocm", "  AITER_FLYDSL  ")
    assert result == ("aiter_flydsl", "aiter_flydsl")
    assert not warnings


def test_rocm_explicit_aiter_prefill_requires_importable_kernel(resolve):
    with pytest.raises(RuntimeError, match="not importable"):
        resolve("rocm", "aiter_flydsl", available=False)


@pytest.mark.parametrize(
    "shape", [{"head_k": 64}, {"head_v": 64}, {"dtype": "float16"}]
)
def test_rocm_unsupported_aiter_shapes_warn_and_fall_back(resolve, shape):
    result, warnings = resolve(
        "rocm",
        "aiter_flydsl",
        unsupported_reasons=["unsupported configuration"],
        **shape,
    )
    assert result == ("aiter_flydsl", "triton")
    assert len(warnings) == 1
    assert "Falling back to Triton/FLA" in warnings[0][0]


@pytest.mark.parametrize(
    "device", ["ppu", "cuda", "cpu"], ids=["fake-ppu", "fake-cuda", "fake-cpu"]
)
def test_explicit_aiter_prefill_rejects_non_rocm_devices(resolve, device):
    with pytest.raises(RuntimeError, match="ROCm backend"):
        resolve(device, "aiter_flydsl")


@pytest.mark.parametrize(
    "device,backend,options,active",
    [
        ("rocm", "auto", {}, "triton"),
        ("ppu", "auto", {}, "pla"),
        ("ppu", "auto", {"pla": False}, "triton"),
        ("ppu", "pla", {}, "pla"),
        ("ppu", "flashinfer", {"capability": 90}, "triton"),
        ("cuda", "auto", {"capability": 90}, "flashinfer"),
        ("cuda", "cutedsl", {"capability": 100}, "cutedsl"),
        ("cuda", "auto", {"capability": 89}, "flashinfer"),
        ("cuda", "auto", {"capability": 89, "head_k": 64}, "triton"),
    ],
)
def test_existing_platform_routes_remain_available(
    resolve, device, backend, options, active
):
    result, warnings = resolve(device, backend, **options)
    assert result == (backend, active)
    assert not warnings


@pytest.mark.parametrize(
    "mi3xx,available,reasons,active",
    [
        (True, True, [], "aiter_flydsl"),
        (True, False, [], "triton"),
        (True, True, ["unsupported dtype"], "triton"),
        (True, True, ["unsupported head shape"], "triton"),
        (False, True, [], "triton"),
    ],
)
def test_rocm_auto_flydsl_requires_supported_hardware_model_and_kernel(
    resolve, mi3xx, available, reasons, active
):
    result, warnings = resolve(
        "rocm", mi3xx=mi3xx, available=available, unsupported_reasons=reasons
    )
    assert result == ("auto", active)
    assert not warnings


@pytest.mark.upstream_source
@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize(
    "options,active",
    [
        ({}, "aiter_flydsl"),
        ({"head_k": 64}, "triton"),
        ({"head_v": 64}, "triton"),
        ({"dtype": "float16"}, "triton"),
        ({"head_k": 64, "dtype": "float16"}, "triton"),
        ({"available": False}, "triton"),
        ({"mi3xx": False}, "triton"),
    ],
)
def test_real_flydsl_reasons_drive_upstream_and_copied_auto_routing(
    upstream_source_root, resolve, copied, options, active
):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    helper = function(
        path, "_aiter_flydsl_unsupported_reasons", {"torch": NS(bfloat16="bfloat16")}
    )
    result, warnings = resolve(
        "rocm",
        helper=helper,
        body=PATCH if copied else path,
        **({"mi3xx": True} | options),
    )
    assert result == ("auto", active)
    assert not warnings


@pytest.mark.upstream_source
@pytest.mark.parametrize("device", ["cuda", "ppu"])
@pytest.mark.parametrize("capability", [80, 89, 90, 100, 110, 120])
@pytest.mark.parametrize("head_k", [64, 128])
@pytest.mark.parametrize("cuda_runtime", [12, 13])
@pytest.mark.parametrize("backend", ["auto", "flashinfer", "cutedsl"])
def test_cuda_eligibility_and_ppu_short_circuit(
    upstream_source_root, resolve, device, capability, head_k, cuda_runtime, backend
):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    options = dict(capability=capability, head_k=head_k, cuda_runtime=cuda_runtime)
    upstream, _ = resolve("cuda", backend, body=path, **options)
    copied, warnings = resolve(device, backend, **options)
    if device == "cuda":
        assert copied == upstream
    else:
        assert copied == (backend, "pla" if backend == "auto" else "triton")
    if capability == 110:
        expected = (
            "cutedsl"
            if backend == "cutedsl" and head_k == 128 and cuda_runtime >= 13
            else "triton"
        )
        assert upstream == (backend, expected)
    assert not warnings


@pytest.mark.upstream_source
def test_complete_resolver_retains_only_documented_ppu_differences(
    upstream_source_root,
):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    copied = definition(ROOT / PATCH, "_resolve_gdn_prefill_backend")
    upstream = definition(path, "_resolve_gdn_prefill_backend")
    assert "pla" in {
        node.value
        for node in ast.walk(copied.returns)
        if isinstance(node, ast.Constant)
    }
    copied.returns = upstream.returns
    copied_doc = ast.get_docstring(copied, clean=False)
    upstream_doc = ast.get_docstring(upstream, clean=False)
    assert (
        copied_doc.split("    # PPU MODIFICATION: begin")[0].rstrip()
        == upstream_doc.rstrip()
    )
    copied.body[0] = upstream.body[0]
    ppu_branches = [
        node
        for node in copied.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "current_platform.is_ppu()"
    ]
    assert len(ppu_branches) == 1
    assert ast.unparse(ppu_branches[0].body[0].test) == (
        "not envs.VLLM_BATCH_INVARIANT and backend in ('pla', 'auto') "
        "and _pla_prefill_supported(vllm_config)"
    )
    assert ast.unparse(ppu_branches[0].body[-1]) == "return (backend, 'triton')"
    copied.body.remove(ppu_branches[0])
    assert ast.dump(copied) == ast.dump(upstream)


def test_aiter_backend_has_a_log_name():
    messages = []
    config = NS(model_config=NS(hf_text_config=NS(linear_key_head_dim=128)))
    namespace = {
        "current_platform": NS(is_cpu=lambda: False, is_xpu=lambda: False),
        "logger": NS(info_once=lambda *args: messages.append(args)),
    }
    function(PATCH, "_log_gdn_backend_decision", namespace)(
        config, "aiter_flydsl", "aiter_flydsl"
    )
    assert messages[0][1:] == ("AITER FlyDSL", "aiter_flydsl", 128)


@pytest.mark.parametrize("active", ["aiter_flydsl", "hip", "pla"])
def test_constructor_selects_the_resolved_forward_method(active):
    class Parent:
        def __init__(self):
            self.parent_calls = 1

    class ChunkGatedDeltaRule(Parent):
        def forward_cuda(self):
            return "flashinfer"

        def forward_cutedsl(self):
            return "cutedsl"

        def forward_aiter_flydsl(self):
            return "aiter_flydsl"

        def forward_hip(self):
            return "hip"

        def forward_pla(self):
            return "pla"

        def forward_native(self):
            return "triton"

    namespace = {
        "ChunkGatedDeltaRule": ChunkGatedDeltaRule,
        "get_current_vllm_config": lambda: object(),
        "_resolve_gdn_prefill_backend": lambda _: (active, active),
        "_log_gdn_backend_decision": lambda *args: None,
        "use_cdna3_launchers": False,
    }
    ChunkGatedDeltaRule.__init__ = function(PATCH, "__init__", namespace)
    layer = ChunkGatedDeltaRule()
    assert layer.parent_calls == 1
    assert layer.gdn_prefill_backend == active
    assert layer._forward_method() == active


@pytest.mark.upstream_source
@pytest.mark.parametrize("caller", ["_warmup_prefill_kernels", "_forward_core"])
def test_pla_prefill_accepts_selected_upstream_call_keywords(
    upstream_source_root, caller
):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    method = definition(path, "QwenGatedDeltaNetAttention." + caller)
    calls = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "chunk_gated_delta_rule"
    ]
    assert calls
    signature = inspect.signature(function(PATCH, "forward_pla", {}))
    for call in calls:
        assert not call.args
        assert all(keyword.arg is not None for keyword in call.keywords)
        signature.bind(object(), **{keyword.arg: object() for keyword in call.keywords})
        if caller == "_forward_core":
            # PLA's host offsets travel with the per-batch chunk tensor.
            args = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
            assert args["chunk_offsets"] == "attn_metadata.chunk_offsets"
            assert args["cu_seqlens"] == "attn_metadata.prefill_query_start_loc"


@pytest.mark.parametrize(
    "device,backend,available,expected,error",
    [
        ("xpu", "auto", True, "sycl", None),
        ("xpu", "auto", False, "triton", None),
        ("xpu", "sycl", True, "sycl", None),
        ("xpu", "sycl", False, None, "not available"),
        ("ppu", "sycl", True, None, "only supported on XPU"),
        ("cuda", "sycl", True, None, "only supported on XPU"),
        ("rocm", "sycl", True, None, "only supported on XPU"),
        ("cpu", "sycl", True, None, "only supported on XPU"),
    ],
)
def test_sycl_routes_or_rejects_before_ppu_fallback(
    resolve, device, backend, available, expected, error
):
    if error:
        with pytest.raises(ValueError, match=error):
            resolve(device, backend, xpu_available=available)
    else:
        result, warnings = resolve(device, backend, xpu_available=available)
        assert result == (backend, expected)
        assert not warnings


@pytest.mark.upstream_source
@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize(
    "device,backend,available,expected,error",
    [
        ("xpu", "auto", True, "sycl", None),
        ("xpu", "auto", False, "triton", None),
        ("xpu", "sycl", True, "sycl", None),
        ("xpu", "sycl", False, None, "not available"),
        ("ppu", "sycl", True, None, "only supported on XPU"),
    ],
)
def test_actual_sycl_provider_contract(
    upstream_source_root, resolve, copied, device, backend, available, expected, error
):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    body = PATCH if copied else path
    if error:
        with pytest.raises(ValueError, match=error):
            resolve(device, backend, xpu_available=available, body=body)
    else:
        result, warnings = resolve(device, backend, xpu_available=available, body=body)
        assert result == (backend, expected)
        assert not warnings


@pytest.mark.upstream_source
@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("backend", ["hip", "auto"])
@pytest.mark.parametrize(
    "options,active,error",
    [
        ({}, "hip", None),
        ({"dtype": "float16"}, "hip", None),
        ({"dtype": "float32"}, "triton", None),
        ({"head_k": 64}, "triton", None),
        ({"head_v": 64}, "triton", None),
        ({"hip_available": False}, "triton", "unavailable"),
        ({"gfx1151": False}, "triton", None),
    ],
)
def test_real_hip_reasons_drive_copied_and_upstream_routing(
    upstream_source_root, resolve, copied, backend, options, active, error
):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    helper = function(
        path,
        "_hip_gdn_unsupported_reasons",
        {"torch": NS(bfloat16="bfloat16", float16="float16")},
    )
    kwargs = dict(gfx1151=True, hip_available=True) | options
    if error and backend == "hip":
        with pytest.raises(RuntimeError, match=error):
            resolve(
                "rocm",
                backend,
                hip_helper=helper,
                body=PATCH if copied else path,
                **kwargs,
            )
        return
    if backend == "hip" and options.get("gfx1151") is False:
        active = "hip"
    result, warnings = resolve(
        "rocm",
        backend,
        hip_helper=helper,
        body=PATCH if copied else path,
        **kwargs,
    )
    assert result == (backend, active)
    assert bool(warnings) == (backend == "hip" and active == "triton")
    if warnings:
        assert "Falling back to Triton/FLA" in warnings[0][0]


@pytest.mark.parametrize("device", ["ppu", "cuda", "cpu"])
def test_explicit_hip_rejects_non_rocm_before_backend_probes(resolve, device):
    with pytest.raises(RuntimeError, match="ROCm backend"):
        resolve(device, "hip", hip_available=True)


def test_hip_backend_has_a_log_name():
    messages = []
    config = NS(model_config=NS(hf_text_config=NS(linear_key_head_dim=128)))
    namespace = {
        "current_platform": NS(is_cpu=lambda: False, is_xpu=lambda: False),
        "logger": NS(info_once=lambda *args: messages.append(args)),
    }
    function(PATCH, "_log_gdn_backend_decision", namespace)(config, "hip", "hip")
    assert messages[0][1:] == ("HIP", "hip", 128)


@pytest.mark.upstream_source
def test_complete_constructor_and_logger_keep_only_ppu_extensions(upstream_source_root):
    path = (
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    )
    copied = definition(ROOT / PATCH, "__init__")
    original = definition(path, "ChunkGatedDeltaRule.__init__")
    assert ast.unparse(copied.body[0]) == "super(ChunkGatedDeltaRule, self).__init__()"
    copied.body[0] = original.body[0]
    warning = next(node for node in copied.body if isinstance(node, ast.If))
    assert "pla" in ast.unparse(warning.test)
    warning.test = next(node for node in original.body if isinstance(node, ast.If)).test
    dispatch = next(
        node
        for node in copied.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "active_backend == 'flashinfer'"
    )
    tail = dispatch
    while tail.orelse and isinstance(tail.orelse[0], ast.If):
        previous, tail = tail, tail.orelse[0]
    assert ast.unparse(tail.test) == "active_backend == 'pla'"
    previous.orelse = tail.orelse
    assert ast.dump(copied) == ast.dump(original)
    copied_log = definition(ROOT / PATCH, "_log_gdn_backend_decision")
    upstream_log = definition(path, "_log_gdn_backend_decision")
    mapping = next(node for node in ast.walk(copied_log) if isinstance(node, ast.Dict))
    position = next(i for i, key in enumerate(mapping.keys) if key.value == "pla")
    assert mapping.values[position].value == "PLA FlashQLA"
    del mapping.keys[position]
    del mapping.values[position]
    assert ast.dump(copied_log) == ast.dump(upstream_log)


@pytest.mark.upstream_source
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("family", [False, True])
def test_real_hip_availability_requires_both_op_and_rdna35(
    modules, upstream_source_root, registered, family
):
    probes = []
    modules("vllm.platforms.rocm", on_gfx115x=lambda: probes.append("rdna35") or family)
    op_namespace = NS(rdna35_gdn_chunked=object()) if registered else NS()
    available = function(
        upstream_source_root / "vllm/model_executor/layers/mamba/ops/hip_gdn_chunk.py",
        "is_hip_gdn_available",
        {"torch": NS(ops=NS(_rocm_C=op_namespace))},
    )
    assert available() is (registered and family)
    assert probes == (["rdna35"] if registered else [])


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "case",
    [
        "batch",
        "dtype",
        "value_dtype",
        "key_dim",
        "value_dim",
        "heads",
        "bounds",
        "unavailable",
    ],
)
def test_real_hip_support_rejects_and_forward_preserves_fallback_arguments(
    upstream_source_root, case
):
    helper_path = (
        upstream_source_root / "vllm/model_executor/layers/mamba/ops/hip_gdn_chunk.py"
    )
    q, v = (
        NS(shape=(1, 8, 2, 128), dtype="bf16"),
        NS(shape=(1, 8, 4, 128), dtype="bf16"),
    )
    bounds = object()
    if case == "batch":
        q.shape = (2, 8, 2, 128)
    elif case == "dtype":
        q.dtype = v.dtype = "fp32"
    elif case == "value_dtype":
        v.dtype = "fp16"
    elif case == "key_dim":
        q.shape = (1, 8, 2, 64)
    elif case == "value_dim":
        v.shape = (1, 8, 4, 64)
    elif case == "heads":
        v.shape = (1, 8, 3, 128)
    elif case == "bounds":
        bounds = None
    supported = function(
        helper_path,
        "is_hip_gdn_supported",
        {
            "torch": NS(bfloat16="bf16", float16="fp16"),
            "is_hip_gdn_available": lambda: case != "unavailable",
        },
    )
    assert supported(q, v, bounds) is False
    calls, result = [], object()
    layer = NS(forward_native=lambda **kwargs: calls.append(kwargs) or result)
    forward = function(
        upstream_source_root
        / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        "ChunkGatedDeltaRule.forward_hip",
        {"is_hip_gdn_supported": supported},
    )
    kwargs = dict(
        q=q,
        k=object(),
        v=v,
        g=object(),
        beta=object(),
        initial_state=object(),
        output_final_state=True,
        cu_seqlens=bounds,
        chunk_indices=object(),
        chunk_offsets=object(),
        use_qk_l2norm_in_kernel=False,
        core_attn_out=object(),
    )
    assert forward(layer, **kwargs) is result
    assert calls == [kwargs]


def test_sycl_backend_has_a_log_name():
    messages = []
    config = NS(model_config=NS(hf_text_config=NS(linear_key_head_dim=128)))
    namespace = {
        "current_platform": NS(is_cpu=lambda: False, is_xpu=lambda: False),
        "logger": NS(info_once=lambda *args: messages.append(args)),
    }
    function(PATCH, "_log_gdn_backend_decision", namespace)(config, "sycl", "sycl")
    assert messages[0][1:] == ("SYCL", "sycl", 128)


# --- PPU PLA profiling: sized warmup peak and final-state staging reuse -------

FLA_CHUNK_SIZE = 64


class Recorder:
    def __init__(self):
        self.ptr = itertools.count(1)
        self.copies = []
        self.contiguous = []
        self.log = []
        self.capturing = False

    def new_ptr(self):
        return next(self.ptr)


class Tensor:
    def __init__(
        self, shape, rec, dtype="float32", ptr=None, contig=True, transposed=False
    ):
        self.shape_ = tuple(shape)
        self.dtype = dtype
        self.rec = rec
        self._ptr = rec.new_ptr() if ptr is None else ptr
        self._contig = contig
        self._transposed = transposed
        self.device = "cuda"

    @property
    def shape(self):
        return self.shape_

    def numel(self):
        total = 1
        for dim in self.shape_:
            total *= dim
        return total

    def untyped_storage(self):
        return NS(data_ptr=lambda: self._ptr)

    def is_contiguous(self):
        return self._contig

    def view(self, shape):
        assert tuple(shape) == self.shape_, (shape, self.shape_)
        return Tensor(shape, self.rec, self.dtype, self._ptr)

    def copy_(self, src):
        self.rec.copies.append((self._ptr, src._ptr, src.shape_, src._transposed))

    def transpose(self, dim0, dim1):
        assert (dim0, dim1) == (-1, -2), (dim0, dim1)
        shape = list(self.shape_)
        shape[-1], shape[-2] = shape[-2], shape[-1]
        return Tensor(
            shape,
            self.rec,
            self.dtype,
            self._ptr,
            contig=False,
            transposed=not self._transposed,
        )

    def contiguous(self):
        if self._contig:
            return self
        self.rec.contiguous.append(self.shape_)
        return Tensor(self.shape_, self.rec, self.dtype)

    def to(self, dtype, non_blocking=False):
        if dtype == self.dtype:
            return self
        return Tensor(self.shape_, self.rec, dtype)

    def squeeze(self, dim):
        shape = list(self.shape_)
        assert shape[dim] == 1, shape
        del shape[dim]
        return Tensor(shape, self.rec, self.dtype, self._ptr)

    def unsqueeze(self, dim):
        shape = list(self.shape_)
        shape.insert(dim, 1)
        return Tensor(shape, self.rec, self.dtype, self._ptr)

    def reshape(self, *shape):
        return Tensor(shape, self.rec, self.dtype, self._ptr)


class Seq:
    def __init__(self, values):
        self.values = list(values)

    def numel(self):
        return len(self.values)


class FakeTorch:
    def __init__(self, rec):
        self.rec = rec
        self.float32 = "float32"
        self.bfloat16 = "bfloat16"
        self.int32 = "int32"
        self.cuda = NS(is_current_stream_capturing=lambda: rec.capturing)
        self.accelerator = NS(empty_cache=lambda: None)

    def randn(self, *shape, device=None, dtype=None):
        return Tensor(shape, self.rec, "float32")

    def zeros(self, *shape, device=None, dtype=None):
        return Tensor(shape, self.rec, str(dtype) if dtype else "float32")

    def arange(self, start, end, step=1, device=None, dtype=None):
        return Seq(range(start, end, step))

    def tensor(self, values, device=None, dtype=None):
        return Seq(values)


class FakeLogger:
    def __init__(self, rec):
        self.rec = rec

    def __getattr__(self, level):
        def emit(template, *args, **kwargs):
            self.rec.log.append((level, template % args if args else template))

        return emit


@pytest.fixture
def rec():
    return Recorder()


@pytest.fixture
def torch_stub(rec):
    return FakeTorch(rec)


def _load_forward(torch_stub, monkeypatch, make_final_state):
    calls = []

    def fake_pla(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=None,
        cu_seqlens=None,
        output_final_state=True,
    ):
        calls.append(NS(initial_state=initial_state))
        return (
            q,
            v,
            Tensor((8, 128), torch_stub.rec),
            None,
            make_final_state(torch_stub.rec, initial_state),
        )

    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.attention.pla_prefill",
        NS(get_sail_cuda_pla_prefill_fwd=lambda: fake_pla),
    )
    return function(PATCH, "forward_pla", {"torch": torch_stub}), calls


def _run_forward(body, rec, initial_state, capturing=False):
    rec.capturing = capturing
    q = Tensor((1, 16, 16, 128), rec)
    return body(
        None,
        q,
        q,
        q,
        q,
        q,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=Seq(range(0, 33, 2)),
        use_qk_l2norm_in_kernel=False,
        core_attn_out=None,
    )


@pytest.mark.parametrize("starts", [(0, 2048), (0, 128, 2048)])
def test_pla_capture_uses_rebased_prefill_offsets(rec, torch_stub, monkeypatch, starts):
    # After vLLM peels off the decode prefix, only prefill tokens reach PLA.
    cpu_buffer = list(starts)
    cpu = NS(tolist=lambda: cpu_buffer)
    device = NS(tolist=lambda: pytest.fail("device read during graph capture"))
    indices, offsets = object(), NS()
    builder = NS(gdn_prefill_backend="pla")

    def upstream(self, cu, cu_cpu, dev):
        assert self is builder and cu is device and cu_cpu is cpu and dev == "cuda"
        return indices, offsets

    def kernel(q, *args, cu_seqlens, raw_cu_seqlens=None, **kwargs):
        assert rec.capturing and cu_seqlens is device
        if raw_cu_seqlens is None:
            cu_seqlens.tolist()  # PLA fallback on inference tensors.
        assert raw_cu_seqlens == starts
        return None, None, q, None, None

    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.attention.pla_prefill",
        NS(
            pla_prefill_supports_raw_cu_seqlens=lambda: True,
            get_sail_cuda_pla_prefill_fwd=lambda: kernel,
        ),
    )
    build = function(
        PATCH, "_build_chunk_metadata", {"_upstream_build_chunk_metadata": upstream}
    )
    idx, off = build(builder, device, cpu, "cuda")
    assert idx is indices and off is offsets
    cpu_buffer[:] = [0, 64]  # The runner can reuse its host buffer.
    forward = function(PATCH, "forward_pla", {"torch": torch_stub})
    rec.capturing = True
    q = Tensor((1, 2048, 16, 128), rec)
    out, _ = forward(
        None,
        q,
        q,
        q,
        q,
        q,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=device,
        chunk_indices=idx,
        chunk_offsets=off,
        use_qk_l2norm_in_kernel=False,
    )
    assert out.shape_ == q.shape_


@pytest.mark.parametrize("backend", ["triton", "pla"])
def test_chunk_metadata_unchanged_without_host_offset_support(monkeypatch, backend):
    def supports_raw():
        assert backend == "pla"
        return False

    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.attention.pla_prefill",
        NS(pla_prefill_supports_raw_cu_seqlens=supports_raw),
    )
    metadata = (object(), object())
    build = function(
        PATCH,
        "_build_chunk_metadata",
        {"_upstream_build_chunk_metadata": lambda *_: metadata},
    )
    assert (
        build(NS(gdn_prefill_backend=backend), object(), object(), "cuda") == metadata
    )


def test_forward_pla_reuses_staging_buffer_for_the_transpose_copy(
    rec, torch_stub, monkeypatch
):
    body, calls = _load_forward(
        torch_stub, monkeypatch, lambda r, _state: Tensor((8, 16, 128, 128), r)
    )
    staging = Tensor((8, 16, 128, 128), rec)
    _o, final_state = _run_forward(body, rec, staging)

    state = calls[-1].initial_state
    assert state.dtype == "float32"
    assert len(rec.copies) == 1
    dest_ptr, src_ptr, _src_shape, src_transposed = rec.copies[0]
    assert dest_ptr == state._ptr
    assert src_ptr != state._ptr
    assert src_transposed is True
    # Only the staging layout materialization allocates; the copy itself reuses.
    assert rec.contiguous == [state.shape_]
    assert final_state._ptr == state._ptr
    assert final_state.is_contiguous()


@pytest.mark.parametrize("trigger", ["cold_start", "graph_capture", "storage_overlap"])
def test_forward_pla_falls_back_to_a_fresh_contiguous_copy(
    rec, torch_stub, monkeypatch, trigger
):
    def make_final_state(_rec, state):
        if trigger == "storage_overlap":
            return state
        return Tensor((8, 16, 128, 128), _rec)

    body, _calls = _load_forward(torch_stub, monkeypatch, make_final_state)
    initial_state = None if trigger == "cold_start" else Tensor((8, 16, 128, 128), rec)
    _o, final_state = _run_forward(
        body, rec, initial_state, capturing=trigger == "graph_capture"
    )

    assert rec.copies == []
    expected = 1 if trigger == "cold_start" else 2
    assert len(rec.contiguous) == expected, rec.contiguous
    assert final_state.is_contiguous()


def test_forward_pla_falls_back_when_the_output_dtype_differs(
    rec, torch_stub, monkeypatch
):
    body, _calls = _load_forward(
        torch_stub,
        monkeypatch,
        lambda r, _state: Tensor((8, 16, 128, 128), r, dtype="bfloat16"),
    )
    initial_state = Tensor((8, 16, 128, 128), rec)
    _o, final_state = _run_forward(body, rec, initial_state)

    assert rec.copies == []
    # Staging materialization plus the fallback copy, as without reuse.
    assert len(rec.contiguous) == 2
    assert final_state.is_contiguous()


def test_forward_pla_falls_back_when_the_output_numel_differs(
    rec, torch_stub, monkeypatch
):
    body, _calls = _load_forward(
        torch_stub,
        monkeypatch,
        lambda r, _state: Tensor((8, 16, 64, 128), r),
    )
    initial_state = Tensor((8, 16, 128, 128), rec)
    _o, final_state = _run_forward(body, rec, initial_state)

    assert rec.copies == []
    assert len(rec.contiguous) == 2
    assert final_state.is_contiguous()


def _unresolved_globals(fn):
    """Global names the bound code loads that its ``__globals__`` lacks."""

    names = {
        instr.argval
        for instr in dis.get_instructions(fn)
        if instr.opname in {"LOAD_GLOBAL", "LOAD_NAME"}
    }
    namespace = fn.__globals__
    return {
        name for name in names if name not in namespace and not hasattr(builtins, name)
    }


def test_bound_forward_pla_resolves_every_global_from_the_upstream_module(
    torch_stub, monkeypatch
):
    """``bind_body`` swaps ``__globals__`` for the upstream module dict.

    A helper left at patch-module level is invisible after binding and turns
    the first PLA forward into a NameError, so the body must stay self
    contained and only load names the upstream module provides.
    """

    from vllm_sail.patch.bodies import bind_body

    body, _calls = _load_forward(
        torch_stub, monkeypatch, lambda r, _state: Tensor((8, 16, 128, 128), r)
    )
    upstream = ModuleType("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    upstream.torch = torch_stub

    bound = bind_body(body, upstream)

    assert bound.__globals__ is upstream.__dict__
    assert _unresolved_globals(bound) == set()


def test_the_installed_patch_binds_forward_pla_to_the_real_upstream_module():
    upstream = pytest.importorskip(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
    )
    gdn_module = pytest.importorskip("vllm_sail.patch.enhancement.attention.gdn")

    bound = getattr(gdn_module, "forward_pla", None)
    assert bound is not None, "the PLA body must stay importable for binding"
    assert bound.__globals__ is upstream.__dict__
    assert _unresolved_globals(bound) == set()


def _load_warmup(rec, torch_stub, prep_rows):
    def fake_prep(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads,
        head_k_dim,
        head_v_dim,
        apply_l2norm=True,
        output_g_exp=False,
    ):
        total = conv_output.shape[0]
        prep_rows.append(total)
        return (
            Tensor((total, num_k_heads, head_k_dim), rec),
            Tensor((total, num_k_heads, head_k_dim), rec),
            Tensor((total, 16, head_v_dim), rec),
            Tensor((total, 16), rec),
            Tensor((total, 16), rec),
        )

    namespace = {
        "torch": torch_stub,
        "FLA_CHUNK_SIZE": FLA_CHUNK_SIZE,
        "fused_post_conv_prep": fake_prep,
        "logger": FakeLogger(rec),
        "current_workspace_manager": lambda: NS(get_simultaneous=lambda spec: None),
        "rocm_aiter_ops": NS(build_gdn_flydsl_prefill_metadata=lambda *a, **k: None),
    }
    return function(PATCH, "_build_warmup_prefill_kernels", namespace)


class Layer:
    def __init__(
        self,
        rec,
        backend="pla",
        max_num_seqs=1024,
        max_num_batched_tokens=8192,
        uniform_decode_query_len=1,
        num_draft_slots=None,
        fail=False,
    ):
        self.rec = rec
        self.gdn_prefill_backend = backend
        self._prefill_kernels_warmed_up = False
        self._exports_checkpoints = False
        self.num_k_heads = 16
        self.num_v_heads = 16
        self.tp_size = 1
        self.head_k_dim = 128
        self.head_v_dim = 128
        self.A_log = Tensor((16,), rec)
        self.dt_bias = Tensor((16,), rec)
        self.prefix = "layers.0.gdn"
        self.vllm_config = NS(
            scheduler_config=NS(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
            ),
            uniform_decode_query_len=uniform_decode_query_len,
            speculative_config=(
                None
                if num_draft_slots is None
                else NS(max_num_new_slots_for_drafting=num_draft_slots)
            ),
        )
        self.fail = fail
        self.warmup_calls = []

    def get_state_dtype(self):
        return Tensor((1,), self.rec), "float32"

    def chunk_gated_delta_rule(self, **kwargs):
        if self.fail:
            raise RuntimeError("simulated warmup failure")
        self.warmup_calls.append(kwargs)

    def _warmup_flashinfer_prefill_variants(self, *args):
        self.rec.log.append(("debug", "flashinfer variants warmed"))


def test_first_pla_warmup_replays_the_steady_state_batch_shape(rec, torch_stub):
    prep_rows = []
    warmup = _load_warmup(rec, torch_stub, prep_rows)([False])
    layer = Layer(rec)

    warmup(layer, Tensor((2048, 96), rec), 0)

    call = layer.warmup_calls[-1]
    # No speculation: prompt_len = uniform_decode_query_len + 1 = 2, so
    # max_num_seqs=1024 over an 8192-token budget fills the whole batch.
    assert prep_rows == [2048]
    assert call["initial_state"].shape == (1024, 16, 128, 128)
    assert call["cu_seqlens"].values == list(range(0, 2049, 2))
    assert call["use_qk_l2norm_in_kernel"] is False


def test_sized_warmup_honours_the_batched_token_cap(rec, torch_stub):
    prep_rows = []
    warmup = _load_warmup(rec, torch_stub, prep_rows)([False])
    layer = Layer(rec, max_num_batched_tokens=1000)

    warmup(layer, Tensor((1000, 96), rec), 0)

    # min(1024, 1000 // max(2, 1)) = 500 sequences -> T = 1000.
    assert prep_rows == [1000]
    assert layer.warmup_calls[-1]["initial_state"].shape[0] == 500
    assert layer.warmup_calls[-1]["cu_seqlens"].numel() == 501


def test_sized_warmup_derives_a_longer_prompt_and_reserves_draft_slots(rec, torch_stub):
    prep_rows = []
    warmup = _load_warmup(rec, torch_stub, prep_rows)([False])
    # One speculative token: uniform_decode_query_len = 2, prompt_len = 3.
    # Two draft slots per request: 1000 // (max(3, 2) + 2) = 200 sequences.
    layer = Layer(
        rec,
        max_num_batched_tokens=1000,
        uniform_decode_query_len=2,
        num_draft_slots=2,
    )

    warmup(layer, Tensor((600, 96), rec), 0)

    assert prep_rows == [600]
    call = layer.warmup_calls[-1]
    assert call["initial_state"].shape[0] == 200
    assert call["cu_seqlens"].values == list(range(0, 601, 3))


def test_sized_warmup_caps_at_max_num_seqs(rec, torch_stub):
    prep_rows = []
    warmup = _load_warmup(rec, torch_stub, prep_rows)([False])
    # 8192 // max(3, 2) = 2730 would exceed the 64 request slots.
    layer = Layer(rec, max_num_seqs=64, uniform_decode_query_len=2)

    warmup(layer, Tensor((192, 96), rec), 0)

    assert prep_rows == [192]
    assert layer.warmup_calls[-1]["initial_state"].shape[0] == 64
    assert layer.warmup_calls[-1]["cu_seqlens"].numel() == 65


def test_the_sized_warmup_runs_only_once_and_then_subsequent_layers_use_t64(
    rec, torch_stub
):
    prep_rows = []
    warmup = _load_warmup(rec, torch_stub, prep_rows)([False])

    warmup(Layer(rec), Tensor((2048, 96), rec), 0)
    warmup(Layer(rec), Tensor((64, 96), rec), 0)

    assert prep_rows == [2048, FLA_CHUNK_SIZE]
    infos = [text for level, text in rec.log if level == "info"]
    assert len(infos) == 1
    assert "seqs=1024, prompt_len=2, T=2048" in infos[0]


def test_a_failed_pla_sized_warmup_propagates_and_leaves_the_gate_open(rec, torch_stub):
    prep_rows = []
    gate = [False]
    warmup = _load_warmup(rec, torch_stub, prep_rows)(gate)

    # The sized PLA peak did not enter the profiled budget, so startup must
    # stop instead of resurfacing the OOM at first inference.
    with pytest.raises(RuntimeError, match="simulated warmup failure"):
        warmup(Layer(rec, fail=True), Tensor((2048, 96), rec), 0)
    assert gate == [False]
    assert rec.log == []

    # A later process starts from an unset gate and warms up normally.
    retry = Layer(rec)
    warmup(retry, Tensor((2048, 96), rec), 0)
    assert gate == [True]
    assert prep_rows == [2048, 2048]
    assert retry.warmup_calls[-1]["initial_state"].shape[0] == 1024


def test_a_failed_non_pla_warmup_warns_and_continues(rec, torch_stub):
    prep_rows = []
    gate = [False]
    warmup = _load_warmup(rec, torch_stub, prep_rows)(gate)

    warmup(Layer(rec, backend="triton", fail=True), Tensor((64, 96), rec), 0)

    assert gate == [False]
    assert [level for level, _text in rec.log] == ["warning"]
    assert "autotuner" in rec.log[0][1]


@pytest.mark.parametrize("backend", ["triton", "flashinfer"])
def test_non_pla_backends_never_enlarge_the_dummy(rec, torch_stub, backend):
    prep_rows = []
    gate = [False]
    warmup = _load_warmup(rec, torch_stub, prep_rows)(gate)
    layer = Layer(rec, backend=backend)

    warmup(layer, Tensor((FLA_CHUNK_SIZE, 96), rec), 0)

    assert prep_rows == [FLA_CHUNK_SIZE]
    assert layer.warmup_calls[-1]["initial_state"].shape[0] == 1
    assert layer.warmup_calls[-1]["cu_seqlens"].values == [0, FLA_CHUNK_SIZE]
    assert gate == [False]
    assert not any(level == "info" for level, _text in rec.log)
