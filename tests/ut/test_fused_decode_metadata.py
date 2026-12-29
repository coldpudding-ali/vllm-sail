# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for dynamic-length and CUDA-graph-safe schedule reuse."""

from types import SimpleNamespace

import pytest

from vllm_sail import envs
from vllm_sail.models.deepseek_v41.fused_decode_metadata import (
    decode_fp4_direct,
    decode_with_cached_metadata,
    fp4_direct_requested,
    tensor_key,
)


class Tensor:
    device = "cuda:0"
    dtype = "int32"

    def __init__(self, shape, pointer=1, strides=None):
        self.shape = shape
        self.pointer = pointer
        self.strides = strides or (1,) * len(shape)

    def data_ptr(self):
        return self.pointer

    def stride(self):
        return self.strides


class API:
    DECODE_METADATA_ABI = 1

    def __init__(self):
        self.context = (0, 17, 0, 0)
        self.generated = 0
        self.seen = []
        self.direct = False

    def metadata_context(self, q):
        return self.context

    def decode(self, **kwargs):
        self.seen.append(kwargs)
        metadata = kwargs.get("metadata")
        if metadata is None:
            self.generated += 1
            metadata = object()
        if self.direct:
            metadata = None
        outputs = ("fp8", "scale", "lse")
        return (outputs, metadata) if kwargs.get("return_metadata") else outputs


def fp4_kwargs(**changes):
    kwargs = dict(
        q=Tensor((128, 64, 512)),
        k_cache=Tensor((64, 32, 1, 528)),
        extra_k_cache=Tensor((128, 16, 1, 288)),
        indices_in_kvcache=Tensor((128, 128)),
        extra_indices_in_kvcache=Tensor((128, 512)),
        enable_q_norm=False,
        num_per_channels=4096,
        topk_length=Tensor((128,)),
        extra_topk_length=Tensor((128,)),
    )
    kwargs.update(changes)
    return kwargs


@pytest.mark.parametrize(
    "rows,heads,expected",
    [
        (38, 64, False),
        (39, 64, True),
        (65535, 64, True),
        (65536, 64, False),
        (128, 8, False),
    ],
)
def test_fp4_direct_geometry_retains_fallback(rows, heads, expected):
    assert fp4_direct_requested(fp4_kwargs(q=Tensor((rows, heads, 512)))) is expected
    assert not fp4_direct_requested(fp4_kwargs(extra_k_cache=None))


@pytest.mark.parametrize(
    "changes",
    [
        {"extra_k_cache": Tensor((16, 128, 1, 528))},
        {"k_cache": Tensor((16, 128, 1, 584))},
        {"num_per_channels": 32},
    ],
)
def test_fp4_profile_rejects_wrong_format(changes):
    with pytest.raises(ValueError, match="FP4 direct"):
        fp4_direct_requested(fp4_kwargs(**changes))


def test_fp4_direct_preserves_lengths_without_accessing_schedule_context():
    api = API()
    api.direct = True
    api.metadata_context = lambda q: pytest.fail(
        "direct must not fetch metadata context"
    )
    kwargs = fp4_kwargs()
    assert decode_fp4_direct(api, **kwargs) == ("fp8", "scale", "lse")
    assert api.seen[0] == dict(kwargs, return_metadata=True)
    api.direct = False
    with pytest.raises(RuntimeError, match="selected split-KV"):
        decode_fp4_direct(api, **kwargs)
    api.DECODE_METADATA_ABI = 0
    with pytest.raises(RuntimeError, match="ABI 1"):
        decode_fp4_direct(api, **kwargs)


def call(api, context, layer, source=None, **changes):
    kwargs = dict(
        q=Tensor((512, 64, 512)),
        indices_in_kvcache=Tensor((512, 128)),
        topk_length=Tensor((512,), pointer=7),
        extra_indices_in_kvcache=None if source is None else Tensor((512, 512)),
        extra_topk_length=None
        if source is None
        else Tensor((512,), pointer=layer + 20),
    )
    kwargs.update(changes)
    return decode_with_cached_metadata(api, context, layer, source, **kwargs)


def context():
    return SimpleNamespace(additional_kwargs={})


def test_40_layers_share_only_their_length_producers():
    api, ctx = API(), context()
    sources = (2, 8, 14, 20, 24, 28, 32, 36)
    for layer in range(40):
        source = None if layer < 2 else max(s for s in sources if s <= layer)
        assert call(api, ctx, layer, source) == ("fp8", "scale", "lse")
    # One SWA-only schedule, and one for each of eight TopK producer groups.
    # Each layer's freshly allocated extra-length tensor is deliberately distinct.
    assert api.generated == 9


def test_fresh_forward_recomputes_changed_dynamic_lengths():
    api = API()
    for _ in range(3):
        ctx = context()
        call(api, ctx, 0)
        call(api, ctx, 1)
    assert api.generated == 3


def test_repeated_model_forward_inside_same_context_invalidates():
    api, ctx = API(), context()
    for _ in range(3):
        call(api, ctx, 0)
        call(api, ctx, 1)
    assert api.generated == 3


@pytest.mark.parametrize("new_context", [(1, 17, 0, 0), (0, 18, 0, 0), (0, 17, 1, 9)])
def test_device_stream_and_capture_boundaries_invalidate(new_context):
    api, ctx = API(), context()
    call(api, ctx, 0)
    api.context = new_context
    call(api, ctx, 1)
    assert api.generated == 2


def test_independent_piecewise_graphs_cannot_share_schedule_outputs():
    api, ctx = API(), context()
    api.context = (0, 17, 1, 91)
    call(api, ctx, 0)
    api.context = (0, 17, 1, 92)
    call(api, ctx, 1)
    assert api.generated == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"q": Tensor((256, 64, 512))},
        {"q": Tensor((512, 8, 512))},
        {"indices_in_kvcache": Tensor((512, 256))},
        {"extra_indices_in_kvcache": Tensor((512, 256))},
        {"topk_length": Tensor((512,), pointer=8)},
        {"topk_length": None},
    ],
)
def test_non_equivalent_schedule_inputs_do_not_reuse(changes):
    api, ctx = API(), context()
    call(api, ctx, 0, source=(2, 2, 500))
    call(api, ctx, 1, source=(2, 2, 500), **changes)
    assert api.generated == 2


def test_shared_topk_storage_after_another_indexer_is_a_new_producer():
    api, ctx = API(), context()
    call(api, ctx, 2, source=(2, 2, 500))
    call(api, ctx, 3, source=(2, 2, 500))
    call(api, ctx, 8, source=(8, 8, 500))
    assert api.generated == 2


def test_direct_kernel_does_not_publish_a_nonexistent_schedule():
    api, ctx = API(), context()
    api.direct = True
    call(api, ctx, 0)
    api.direct = False
    call(api, ctx, 1)
    assert api.seen[1]["metadata"] is None


def test_legacy_wheel_keeps_original_argument_contract():
    api, ctx = API(), context()
    api.DECODE_METADATA_ABI = None
    call(api, ctx, 0)
    assert "metadata" not in api.seen[0]
    assert "return_metadata" not in api.seen[0]
    assert ctx.additional_kwargs == {}


def test_tensor_views_include_offset_and_layout_without_device_reads():
    a = Tensor((512,), pointer=4)
    b = Tensor((512,), pointer=8)
    c = Tensor((512,), pointer=4, strides=(2,))
    assert tensor_key(a) != tensor_key(b)
    assert tensor_key(a) != tensor_key(c)


@pytest.mark.requires_runtime
def test_decode_comparison_detects_packed_low_byte_and_fp8_signed_zero():
    torch = pytest.importorskip("torch")
    from tests.e2e.kernels._reference import assert_fused_decode_outputs_equal

    data = torch.tensor([0], dtype=torch.uint8).view(torch.float8_e4m3fn)
    negative_zero = torch.tensor([128], dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.tensor([0x7F7F7F7E], dtype=torch.int32)
    changed = torch.tensor([0x7F7F7F7F], dtype=torch.int32)
    assert torch.equal(scale.float(), changed.float())
    lse = torch.tensor([float("nan")])
    expected = (data, scale, lse)
    assert_fused_decode_outputs_equal(expected, expected)
    with pytest.raises(AssertionError):
        assert_fused_decode_outputs_equal((data, changed, lse), expected)
    with pytest.raises(AssertionError):
        assert_fused_decode_outputs_equal((negative_zero, scale, lse), expected)


def test_cache_switch_alias_and_precedence(monkeypatch):
    for name in (
        "VLLM_SAIL_FUSED_ATTN_METADATA_CACHE",
        "VLLM_PPU_FUSED_ATTN_METADATA_CACHE",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.VLLM_SAIL_FUSED_ATTN_METADATA_CACHE is True
    monkeypatch.setenv("VLLM_PPU_FUSED_ATTN_METADATA_CACHE", "0")
    assert envs.VLLM_SAIL_FUSED_ATTN_METADATA_CACHE is False
    monkeypatch.setenv("VLLM_SAIL_FUSED_ATTN_METADATA_CACHE", "1")
    assert envs.VLLM_PPU_FUSED_ATTN_METADATA_CACHE is True
