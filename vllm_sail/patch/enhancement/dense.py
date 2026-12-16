# SPDX-License-Identifier: Apache-2.0
"""PPU BF16 dense DeepGEMM selection with a compile-safe op.

Two entry points reach the same gate and the same custom op: the linear
layers' ``dispatch_unquantized_gemm`` and Kimi-K3's raw-weight
``low_latency_linear``. The gate is default-on on V900 and M890+ and stays
explicit opt-in (``VLLM_SAIL_DENSE_BF16_DEEPGEMM``) on 810E.
"""

from __future__ import annotations

import importlib
import sys
from functools import wraps
from types import MethodType

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers import utils as _utils
from vllm.model_executor.layers import vocab_parallel_embedding as _vocab_embedding
from vllm.models.kimi_k3.nvidia import low_latency_gemm as _low_latency_gemm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_sail.patch.utils import patch

logger = init_logger(__name__)
_META = dict(
    reason="PPU BF16 dense DeepGEMM needs a platform dispatch hook and fake implementation.",
    remove_when="Unquantized dense GEMM supports backend registration.",
)
_LOW_LATENCY_META = dict(
    reason=(
        "Kimi-K3 DSA multiplies its packed raw BF16 weights through "
        "low_latency_linear, which bypasses dispatch_unquantized_gemm and has "
        "no measured table for PPU (SM90/100/103/107 only), so it fell back "
        "to acblas; route eligible shapes to DeepGEMM like the layer path."
    ),
    remove_when=(
        "low_latency_linear routes unquantized BF16 through "
        "dispatch_unquantized_gemm or another platform GEMM hook."
    ),
)


def ppu_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    # PPU NOTE: unquantized BF16 dense GEMMs route to DeepGEMM where the gate
    # allows it (default on V900 and M890+, opt-in on 810E); everything else
    # keeps the default acblas path (F.linear). On V900 a bias does not force
    # the fallback: DeepGEMM adds it after the GEMM instead of using the
    # vendor fused kernel, which faults on that chip. Other chips keep the
    # bias-forces-acblas rule.
    from vllm_sail.utils.deep_gemm import should_use_deepgemm_for_bf16_linear

    if should_use_deepgemm_for_bf16_linear(x, weight, bias):
        return torch.ops.vllm.ppu_bf16_deepgemm_linear(x, weight, bias)
    return torch.nn.functional.linear(x, weight, bias)


def ppu_bf16_deepgemm_linear_impl(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    from vllm_sail.utils.deep_gemm import bf16_dense_linear

    # Log here, not in the dispatch: the dispatch runs inside the fullgraph
    # capture region, where Dynamo rejects logging.Logger calls (non-export).
    # The custom-op impl is opaque to Dynamo and executes eagerly.
    logger.info_once("Using PPU DeepGEMM for unquantized BF16 dense GEMM")
    return bf16_dense_linear(x, weight, bias)


def ppu_bf16_deepgemm_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    from vllm_sail.utils.deep_gemm import is_ppu_17

    if not is_ppu_17():
        # PPU 1.0/1.5 keep the original fake verbatim (the gate never selects
        # DeepGEMM with a bias there).
        return x.new_empty((*x.shape[:-1], weight.shape[0]))
    # The bias is added after the GEMM, so promotion follows `output + bias`.
    dtype = x.dtype if bias is None else torch.result_type(x, bias)
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=dtype)


direct_register_custom_op(
    op_name="ppu_bf16_deepgemm_linear",
    op_func=ppu_bf16_deepgemm_linear_impl,
    fake_impl=ppu_bf16_deepgemm_linear_fake,
)
_original = _utils.dispatch_unquantized_gemm


@patch(_utils.__name__, "dispatch_unquantized_gemm", **_META)
def dispatch_unquantized_gemm(linear_backend: str = "auto"):
    if current_platform.is_ppu():
        return ppu_unquantized_gemm
    return _original(linear_backend)


_CONSUMERS = [
    "vllm.model_executor.layers.linear",
    "vllm.model_executor.layers.vocab_parallel_embedding",
    "vllm.model_executor.layers.quantization.compressed_tensors.transform.module",
]
for _name in _CONSUMERS:
    _consumer = sys.modules.get(_name)
    if (
        _consumer is not None
        and getattr(_consumer, "dispatch_unquantized_gemm", None) is _original
    ):
        patch(_name, "dispatch_unquantized_gemm", **_META)(dispatch_unquantized_gemm)


# Kimi-K3 DSA packs `[q_a | kv_a | k_pe | wk | weights_proj]` and
# `[q_b | wq_index]` into raw BF16 weights and multiplies them through this
# helper instead of the linear layers, so the dispatch above never sees them.
# On PPU upstream's try_low_latency_gemm returns None (no table for sm8.9) and
# the call degrades to F.linear (acblas). Both matrices are contiguous BF16
# without bias, i.e. exactly what should_use_deepgemm_for_bf16_linear admits;
# everything it rejects keeps upstream behaviour.
_original_low_latency_linear = _low_latency_gemm.low_latency_linear


@patch(_low_latency_gemm.__name__, "low_latency_linear", **_LOW_LATENCY_META)
def low_latency_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # PPU NOTE: same switch and gate as ppu_unquantized_gemm; the gate is
    # compile-safe, so the dense-MLA multi-stream path traces as before.
    from vllm_sail.utils.deep_gemm import should_use_deepgemm_for_bf16_linear

    if should_use_deepgemm_for_bf16_linear(x, weight):
        return torch.ops.vllm.ppu_bf16_deepgemm_linear(x, weight, None)
    return _original_low_latency_linear(x, weight)


# `from ... import low_latency_linear` binds the name at import time: a consumer
# module loaded before this one keeps the original unless rebound here. Later
# imports resolve the patched name from the provider module.
_LOW_LATENCY_CONSUMERS = [
    "vllm.models.kimi_k3.nvidia.dsa",
    "vllm.models.kimi_k3.nvidia.mla",
]
for _name in _LOW_LATENCY_CONSUMERS:
    _consumer = sys.modules.get(_name)
    if (
        _consumer is not None
        and getattr(_consumer, "low_latency_linear", None)
        is _original_low_latency_linear
    ):
        patch(_name, "low_latency_linear", **_LOW_LATENCY_META)(low_latency_linear)


_STEP5_META = dict(
    reason="Step5 custom BF16 projections bypass unquantized GEMM dispatch.",
    remove_when="Step5 QKV/indexer and MTP eh_proj use unquantized GEMM dispatch.",
)


def _step5_qkv_forward(self, hidden_states):
    # PPU MODIFICATION: begin
    combined = ppu_unquantized_gemm(self, hidden_states, self.weight)
    # PPU MODIFICATION: end
    return combined[..., : self.qkv_size], combined[..., self.qkv_size :]


def _step5_index_forward(self, input_):
    return ppu_unquantized_gemm(self, input_, self.weight), None


def _step5_eh_forward(self, input):
    return ppu_unquantized_gemm(self, input, self.weight, self.bias)


def _step5_mtp_init(original):
    @wraps(original)
    def __init__(self, vllm_config, prefix):
        original(self, vllm_config=vllm_config, prefix=prefix)
        if current_platform.is_ppu():
            self.eh_proj.forward = MethodType(_step5_eh_forward, self.eh_proj)

    __init__._sail_step5_dense_eh = True
    return __init__


def install_step5_dense():
    for module_name, targets in (
        (
            "vllm.models.step5.nvidia.model",
            (
                ("Step5FusedQKVIndexerLinear.forward", _step5_qkv_forward),
                ("Step5SparseIndexerIndexTPLinear.forward", _step5_index_forward),
            ),
        ),
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and (
                module_name == exc.name or module_name.startswith(exc.name + ".")
            ):
                continue
            raise
        for target, replacement in targets:
            cls_name, attribute = target.split(".")
            cls = getattr(module, cls_name, None)
            if cls is not None and getattr(cls, attribute) is not replacement:
                patch(module_name, target, **_STEP5_META)(replacement)
    mtp_name = "vllm.models.step5.nvidia.mtp"
    try:
        mtp = importlib.import_module(mtp_name)
    except ModuleNotFoundError as exc:
        if exc.name and (mtp_name == exc.name or mtp_name.startswith(exc.name + ".")):
            return
        raise
    cls = getattr(mtp, "Step5MultiTokenPredictorLayer", None)
    if cls is None or getattr(cls.__init__, "_sail_step5_dense_eh", False):
        return
    replacement = _step5_mtp_init(cls.__init__)
    patch(
        "vllm.models.step5.nvidia.mtp",
        "Step5MultiTokenPredictorLayer.__init__",
        **_STEP5_META,
    )(replacement)


install_step5_dense()


_original_vocab_embedding_init = _vocab_embedding.VocabParallelEmbedding.__init__


@patch(
    _vocab_embedding.__name__,
    "VocabParallelEmbedding.__init__",
    reason=(
        "PPU's CUDA identity enables fused vocab embedding, whose native path "
        "causes HGGC invalid argument on M890; retain the upstream mask, gather "
        "and all-reduce path on M890."
    ),
    remove_when="M890 PPU fused embedding passes output and subsequent-operation validation.",
)
@wraps(_original_vocab_embedding_init)
def vocab_parallel_embedding_init(self, *args, **kwargs):
    _original_vocab_embedding_init(self, *args, **kwargs)
    # PPU MODIFICATION: begin
    if (
        self.use_fused_embedding
        and current_platform.is_ppu()
        and current_platform.is_device_capability((8, 9))
    ):
        self.use_fused_embedding = False
    # PPU MODIFICATION: end
