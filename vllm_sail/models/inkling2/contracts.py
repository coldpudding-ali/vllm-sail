# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Literal, TypeVar

_T = TypeVar("_T")

QKVR_PROJECTIONS = (
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
    "wk_dv",
    "wv_dv",
)
_PROJECTION = re.compile(
    r"(?:(?:model\.)?layers\.[0-9]+\.)?attn\."
    r"(qkvr|wo_ud|wq_du|wr_du|gate_attn|attn_sink_proj|wk_dv|wv_dv)"
)
_EXPERT = re.compile(r"(?:model\.)?layers\.[0-9]+\.mlp\.experts")


def is_draft_weight(name: str) -> bool:
    # DSpark stores the decoder's state_dict without the enclosing "model.".
    # Target keys are rooted at model.llm, model.visual, model or lm_head.
    return name in ("fuse_weight", "mask_embed") or name.startswith(
        ("layers.", "norm.", "markov_head.")
    )


class CheckpointLoad:
    """Track destinations across all chunks of one checkpoint load."""

    def __init__(
        self,
        renames: Sequence[tuple[str, str]],
        shards: Mapping[str, tuple[str, int]],
        session: set[str] | None = None,
    ) -> None:
        self.session = session
        self._renames = renames
        self._shards = shards
        self._seen: dict[str, set[int | None]] = {}

    def _target(self, name: str) -> tuple[str, int | None]:
        # The vision encoder has its own QKV mapping and skips text renames.
        if name.startswith("model.visual."):
            name = name.removeprefix("model.")
            for shard, proj in enumerate(("q_proj", "k_proj", "v_proj")):
                if f".self_attn.{proj}." in name:
                    return name.replace(proj, "qkv_proj"), shard
            return name, None

        # Apply the pinned Inkling2 loader's tables in the same order.
        for old, new in self._renames:
            name = name.replace(old, new)
        for old, (new, shard) in self._shards.items():
            if old in name:
                return name.replace(old, new), shard
        # Inkling2RMSNorm._load defaults to row zero, even on full attention.
        return name, 0 if name.endswith(".attn_norm.weight") else None

    def main_weights(
        self, weights: Iterable[tuple[str, _T]]
    ) -> Iterator[tuple[str, _T]]:
        for name, tensor in weights:
            if is_draft_weight(name):
                continue
            target, shard = self._target(name)
            seen = self._seen.setdefault(target, set())
            # A whole tensor overlaps every individual shard in either order.
            if shard in seen or None in seen or (shard is None and seen):
                raise ValueError(
                    f"Duplicate Inkling2 checkpoint tensor: {name} -> {target}"
                )
            seen.add(shard)
            yield name, tensor

    def missing_norm_rows(self, name: str, num_inputs: int) -> list[str]:
        # Whole missing parameters are checked separately by the model loader.
        seen = self._seen.get(name)
        if seen is None:
            return []
        return [f"{name}.{row}" for row in range(num_inputs) if row not in seen]


def resolve_moe_backend(backend: str) -> Literal["w4a4", "w4a16"]:
    if backend in ("auto", "ppu_deep_gemm"):
        return "w4a4"
    if backend == "ppu_deep_gemm_w4a16":
        return "w4a16"
    raise NotImplementedError(
        f"Inkling2 MXFP4 does not support --moe-backend {backend!r}; "
        "use auto, ppu_deep_gemm, or ppu_deep_gemm_w4a16"
    )


def normalize_channelwise_layers(layers: object) -> tuple[str, ...]:
    if not isinstance(layers, list) or not layers:
        raise ValueError("fp8_channelwise_layers must be a non-empty list")
    fused: set[str] = set()
    source_groups: dict[str, set[str]] = {}
    for layer in layers:
        if not isinstance(layer, str):
            raise ValueError("FP8 channel-wise layer names must be strings")
        name = layer
        if name.startswith("model.llm."):
            name = "model." + name.removeprefix("model.llm.")
        if _EXPERT.fullmatch(name) is not None:
            fused.add(name)
            continue
        if _PROJECTION.fullmatch(name) is None:
            raise ValueError(
                "Only Inkling2 decoder attention projections or experts may use FP8"
            )
        parent, projection = name.rsplit(".", 1)
        if projection in ("qkvr", "wo_ud"):
            fused.add(name)
        else:
            source_groups.setdefault(parent, set()).add(projection)
    required = set(QKVR_PROJECTIONS)
    for parent, projections in source_groups.items():
        if projections != required:
            raise ValueError(
                "All six Q/K/V/relative/gate/sink projections must share FP8"
            )
        fused.add(f"{parent}.qkvr")
    return tuple(sorted(fused))


def parse_mixed_quant_config(config: Mapping[str, object]) -> tuple[str, ...]:
    if config.get("quant_method") != "mxfp4":
        raise ValueError("Inkling2 PPU mixed checkpoints require quant_method=mxfp4")
    if config.get("activation_scheme", "dynamic") != "dynamic":
        raise ValueError("Inkling2 FP8 dense layers require dynamic activations")
    if config.get("group_size", 32) != 32:
        raise ValueError("Inkling2 MXFP4 experts require 32-element groups")
    if config.get("fmt", "e4m3") != "e4m3":
        raise ValueError("Inkling2 FP8 dense weights require E4M3")
    return normalize_channelwise_layers(config.get("fp8_channelwise_layers"))


def projection_is_quantized(prefix: str, layers: Sequence[str]) -> bool:
    return any(prefix == name or prefix.endswith(f".{name}") for name in layers)
