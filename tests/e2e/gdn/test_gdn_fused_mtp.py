# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""GDN MTP accuracy against Triton and PyTorch.

Head and TP baseline from vLLM v0.31.0's test_fused_gdn_post_conv.py.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ._gdn_mtp_utils import (
    apply_signal_profile,
    check_case,
    check_round,
    initial_states,
    make_inputs,
)

pytestmark = pytest.mark.ppu


@pytest.fixture(scope="module")
def runtime():
    # Defer runtime imports so the suite can be collected on CPU.
    if not torch.cuda.is_available():
        pytest.skip("requires a real PPU")
    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.platforms import current_platform
    from vllm.third_party.flash_linear_attention.ops import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

    from vllm_sail.attention.gdn_decode import has_fused_gdn_kernel
    from vllm_sail.attention.pla_decode import get_sail_cuda_pla_k_last

    if not current_platform.is_ppu():
        pytest.skip("requires the PPU platform")
    assert has_fused_gdn_kernel(), "Build/install the native GDN MTP kernel"
    return SimpleNamespace(
        ops=ops,
        update=fused_sigmoid_gating_delta_rule_update,
        rmsnorm=rmsnorm_fn,
        gdn=qwen_gdn_linear_attn,
        pla_handle=get_sail_cuda_pla_k_last,
    )


@pytest.fixture(autouse=True)
def independent_triton_reference(runtime, monkeypatch):
    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "triton")
    assert runtime.pla_handle() is None, "reference must not dispatch to PLA"


@pytest.mark.parametrize(
    "head_ratio,tp_size,lengths,state_dtype,norm_dtype",
    [
        pytest.param(8, 16, (4, 4), torch.bfloat16, torch.bfloat16, id="tp16-bf16"),
        pytest.param(8, 4, (4, 4), torch.float32, torch.float32, id="tp4-fp32"),
        pytest.param(8, 16, (4, 2, 0), torch.bfloat16, torch.float32, id="tp16-ragged"),
        pytest.param(8, 4, (4, 2, 0), torch.float32, torch.bfloat16, id="tp4-ragged"),
        pytest.param(8, 16, (8,), torch.float32, torch.bfloat16, id="tp16-max"),
        pytest.param(8, 4, (8,), torch.bfloat16, torch.float32, id="tp4-max"),
        pytest.param(1, 1, (4, 4), torch.float32, torch.bfloat16, id="ratio1-tp1"),
        pytest.param(2, 1, (4, 2, 0), torch.bfloat16, torch.bfloat16, id="ratio2-tp1"),
        pytest.param(2, 4, (8,), torch.float32, torch.float32, id="ratio2-tp4"),
        pytest.param(3, 2, (4, 2, 0), torch.float32, torch.float32, id="ratio3-tp2"),
        pytest.param(4, 4, (8,), torch.float32, torch.bfloat16, id="ratio4-tp4"),
    ],
)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("seed", [0, 17])
@torch.inference_mode()
def test_upstream_head_and_tp_baseline(
    runtime,
    record_property,
    head_ratio,
    tp_size,
    lengths,
    state_dtype,
    norm_dtype,
    activation,
    seed,
):
    inp = make_inputs(
        lengths,
        head_ratio=head_ratio,
        key_heads=16 // tp_size,
        state_dtype=state_dtype,
        norm_dtype=norm_dtype,
        activation=activation,
        seed=seed,
        permuted=False,
    )
    check_case(inp, runtime, record_property)


@pytest.mark.parametrize("head_ratio", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_all_head_and_dtype_combinations(
    runtime,
    record_property,
    head_ratio,
    state_dtype,
    norm_dtype,
    bias_dtype,
    activation,
):
    inp = make_inputs(
        (8, 5, 1, 0),
        head_ratio=head_ratio,
        state_dtype=state_dtype,
        norm_dtype=norm_dtype,
        bias_dtype=bias_dtype,
        activation=activation,
        seed=29,
    )
    check_case(inp, runtime, record_property)


@pytest.mark.parametrize("length", range(1, 17))
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_every_supported_mtp_length(
    runtime,
    record_property,
    length,
    state_dtype,
    activation,
):
    inp = make_inputs(
        (length, max(1, length - 1), 0),
        key_heads=2,
        head_ratio=3,
        state_dtype=state_dtype,
        norm_dtype=torch.bfloat16,
        bias_dtype=torch.float16,
        activation=activation,
        seed=length,
    )
    check_case(inp, runtime, record_property, eager=True)


@pytest.mark.parametrize(
    "layout", ["contiguous", "packed", "padded_rows", "gapped_state"]
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_supported_strides_and_state_slot_alignment(
    runtime,
    record_property,
    layout,
    state_dtype,
    activation,
):
    inp = make_inputs(
        (8, 3, 1),
        layout=layout,
        state_dtype=state_dtype,
        activation=activation,
        seed=37,
    )
    check_case(inp, runtime, record_property, eager=True)


@pytest.mark.parametrize(
    "profile",
    [
        "zero_q",
        "zero_k",
        "tiny_qk",
        "large_qk",
        "zero_gate",
        "softplus_threshold",
        "strong_decay",
        "sigmoid_saturation",
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_numerical_boundaries(
    runtime, record_property, profile, state_dtype, activation
):
    inp = make_inputs(
        (8, 2, 0),
        head_ratio=4,
        state_dtype=state_dtype,
        activation=activation,
        seed=41,
    )
    apply_signal_profile(inp, profile)
    check_case(inp, runtime, record_property, eager=True)


@pytest.mark.parametrize("eps", [0.0, 1e-6, 1e-3])
@pytest.mark.parametrize("scale", [128**-0.5, 0.5])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_norm_epsilon_and_query_scale(
    runtime,
    record_property,
    eps,
    scale,
    state_dtype,
    activation,
):
    inp = make_inputs(
        (8, 3),
        state_dtype=state_dtype,
        activation=activation,
        eps=eps,
        scale=scale,
        seed=43,
    )
    check_case(inp, runtime, record_property, eager=True)


@pytest.mark.parametrize("padding", ["front", "middle", "end", "null", "negative"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_padding_and_null_source_isolation(
    runtime,
    record_property,
    padding,
    state_dtype,
    activation,
):
    lengths = {"front": (0, 4, 2), "middle": (4, 0, 2), "end": (4, 2, 0)}.get(
        padding, (4, 3, 2)
    )
    inp = make_inputs(lengths, state_dtype=state_dtype, activation=activation, seed=47)
    if padding in {"null", "negative"}:
        inp.kwargs["state_indices"][1].fill_(0 if padding == "null" else -1)
    check_case(inp, runtime, record_property, eager=True)


@pytest.mark.parametrize("destination", [0, -1])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_null_candidate_destinations_keep_other_slots_intact(
    runtime,
    record_property,
    destination,
    state_dtype,
    activation,
):
    inp = make_inputs((8, 3), state_dtype=state_dtype, activation=activation, seed=53)
    inp.kwargs["state_indices"][:, 1::2] = destination
    check_case(inp, runtime, record_property, eager=True)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("seed", [0, 61])
@torch.inference_mode()
def test_ten_rounds_of_rewind_with_changing_request_lengths(
    runtime,
    record_property,
    state_dtype,
    activation,
    seed,
):
    schedules = ((8, 5, 1, 0), (3, 2, 7, 0), (1, 8, 4, 0), (6, 1, 8, 0))
    inp = make_inputs(
        schedules[0],
        width=8,
        head_ratio=3,
        key_heads=2,
        state_dtype=state_dtype,
        activation=activation,
        seed=seed,
    )
    states = initial_states(inp, eager=True)
    indices = inp.kwargs["state_indices"]
    previous = schedules[0]
    for step in range(10):
        inp = make_inputs(
            schedules[step % len(schedules)],
            width=8,
            head_ratio=3,
            key_heads=2,
            state_dtype=state_dtype,
            activation=activation,
            seed=seed + step,
            indices=indices,
        )
        accepted = [
            1 + (step + request) % length if length else 1
            for request, length in enumerate(previous)
        ]
        inp.kwargs["num_accepted_tokens"].copy_(torch.tensor(accepted, device="cuda"))
        check_round(inp, states, runtime, record_property, step=step)
        previous = inp.lengths


@pytest.mark.parametrize(
    "length,beta_scale,backend",
    [
        (9, 1.0, "native"),
        (10, 1.0, "native"),
        (16, 1.0, "native"),
        (17, 1.0, "triton"),
        (16, 2.0, "triton"),
    ],
)
@torch.inference_mode()
def test_layer_verification_window_matches_both_references(
    runtime, monkeypatch, record_property, length, beta_scale, backend
):
    gdn = runtime.gdn
    inp = make_inputs((length, 3), seed=67)
    kw = inp.kwargs
    tokens, qkv_dim = kw["mixed_qkv"].shape
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "gdn-verification"
    layer.A_log = kw["A_log"]
    layer.dt_bias = kw["dt_bias"]
    layer.beta_scale = beta_scale
    layer.gdn_decode_kernel = "cuda"
    layer.use_replayssm = layer.enable_packed_recurrent_decode = False
    layer.num_k_heads, layer.num_v_heads, layer.tp_size = 1, 2, 1
    layer.head_k_dim = layer.head_v_dim = inp.state.shape[-1]
    layer.key_dim = layer.num_k_heads * layer.head_k_dim
    layer.value_dim = layer.num_v_heads * layer.head_v_dim
    layer.layer_norm_epsilon = kw["norm_eps"]
    layer.activation = kw["output_gate_activation"]
    layer.norm = SimpleNamespace(
        weight=kw["norm_weight"],
        bias=None,
        eps=kw["norm_eps"],
        norm_before_gate=True,
        activation=layer.activation,
    )
    layer.conv1d = SimpleNamespace(
        weight=kw["mixed_qkv"].new_zeros((qkv_dim, 1, 1)), bias=None
    )
    conv_state = kw["mixed_qkv"].new_zeros((1, qkv_dim, 1))
    # mixed_qkv already contains the convolution output.
    monkeypatch.setattr(gdn, "causal_conv1d_update", lambda x, *args, **kwargs: x)
    metadata = gdn.GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=len(inp.lengths),
        num_spec_decode_tokens=tokens,
        num_actual_tokens=tokens,
        spec_sequence_masks=kw["num_accepted_tokens"].new_ones(
            (len(inp.lengths),), dtype=torch.bool
        ),
        spec_state_indices_tensor=kw["state_indices"],
        spec_query_start_loc=kw["cu_seqlens"],
        num_accepted_tokens=kw["num_accepted_tokens"],
    )
    context = SimpleNamespace(attn_metadata={layer.prefix: metadata})
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)

    calls = []
    native = gdn.fused_mtp_decode_impl()
    triton = gdn.fused_sigmoid_gating_delta_rule_update

    def track_native(**kwargs):
        calls.append("native")
        return native(**kwargs)

    def track_triton(**kwargs):
        calls.append("triton")
        assert kwargs["beta_scale"] == beta_scale
        return triton(**kwargs)

    monkeypatch.setattr(gdn, "fused_mtp_decode_impl", lambda: track_native)
    monkeypatch.setattr(gdn, "fused_sigmoid_gating_delta_rule_update", track_triton)

    def run(kw, state, out):
        layer.kv_cache = (conv_state, state)
        layer._forward_core_fused_norm(
            kw["mixed_qkv"], kw["b"], kw["a"], kw["output_gate"], out
        )

    check_case(
        inp, runtime, record_property, eager=True, run=run, beta_scale=beta_scale
    )
    record_property("backend", ",".join(calls))
    assert calls == [backend] * 3


@pytest.mark.parametrize(
    "lengths,width,message",
    [((0,), 1, "at least one token"), ((16,), 17, "1 <= S <= 16")],
)
def test_empty_input_and_excess_mtp_width_are_rejected(
    runtime, lengths, width, message
):
    inp = make_inputs(lengths, width=width)
    with pytest.raises(RuntimeError, match=message):
        runtime.ops.fused_gdn_decode_post_conv_mtp(**inp.kwargs, state=inp.state)
