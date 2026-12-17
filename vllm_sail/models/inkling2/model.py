# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

from torch import Tensor, nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.reload.direct import (
    direct_reload_active,
    reloads_directly,
)
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.models.inkling2.nvidia.loop import (
    Inkling2LoopDecoderLayer,
    Inkling2LoopModel,
)
from vllm.models.inkling2.nvidia.model import (
    Inkling2AttnRes,
    Inkling2DecoderLayer,
    Inkling2ForConditionalGeneration,
    Inkling2LogitsProcessor,
    Inkling2Model,
    Inkling2RMSNorm,
)
from vllm.models.inkling2.nvidia.sconv import (
    ATTN_STREAM,
    MLP_STREAM,
    Inkling2ShortConv,
)
from vllm.models.inkling2.nvidia.vision import Inkling2VisionEncoder
from vllm.models.inkling2.processing import (
    Inkling2DummyInputsBuilder,
    Inkling2MultiModalProcessor,
    Inkling2ProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform

from vllm_sail.models.inkling2.attention import PPUInkling2Attention
from vllm_sail.models.inkling2.contracts import CheckpointLoad, is_draft_weight
from vllm_sail.models.inkling2.moe import PPUInkling2MoE
from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig


class PPUInkling2DecoderLayer(Inkling2DecoderLayer):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        quant_config: PPUInkling2MixedConfig,
        prefix: str,
        num_passes: int = 1,
    ) -> None:
        nn.Module.__init__(self)
        self.is_local = layer_id in config.local_layer_ids
        num_kv_heads = (
            config.swa_num_key_value_heads
            if self.is_local
            else config.num_key_value_heads
        )
        self.conv_states = tuple(
            InklingConvState(
                num_kv_heads=num_kv_heads,
                head_dim=config.swa_head_dim if self.is_local else config.head_dim,
                hidden_size=config.hidden_size,
                kernel_size=config.sconv_kernel_size,
                prefix=f"{prefix}.conv_state" + (f".pass{p}" if p else ""),
                replicate_hidden=True,
            )
            for p in range(num_passes)
        )
        self.conv_state = self.conv_states[0]
        self.attn = PPUInkling2Attention(
            config,
            self.is_local,
            self.conv_state,
            prefix=f"{prefix}.attn",
            pass_conv_states=self.conv_states[1:],
            quant_config=quant_config,
        )
        self.num_attn_inputs = 1 if self.is_local else 3
        self.attn_norm = Inkling2RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            num_inputs=self.num_attn_inputs,
        )
        self.mlp_norm = Inkling2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = PPUInkling2MoE(
            config,
            f"{prefix}.mlp",
            visit_ids=config.layer_visit_ids(layer_id),
            quant_config=quant_config,
        )
        self.attn_sconv, self.mlp_sconv = (
            Inkling2ShortConv(
                config.hidden_size, config.sconv_kernel_size, self.conv_state, stream
            )
            for stream in (ATTN_STREAM, MLP_STREAM)
        )


class PPUInkling2LoopDecoderLayer(Inkling2LoopDecoderLayer, PPUInkling2DecoderLayer):
    pass


class PPUInkling2Model(Inkling2Model):
    seq_parallel_paths = False

    def __init__(self, config, quant_config, prefix):
        nn.Module.__init__(self)
        self.config = config
        self.block_size = config.n_layers_per_attn_res_block
        self.normalize_values = config.attn_res_normalize_values
        self.embed_tokens = VocabParallelEmbedding(
            config.padded_vocab_size, config.hidden_size
        )
        self.embed_norm = Inkling2RMSNorm(
            config.hidden_size, config.rms_norm_eps, out_dtype=None
        )
        self.layers = nn.ModuleList(
            self._make_layer(config, i, quant_config, f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        self.attn_res = Inkling2AttnRes(config)
        self.norm = Inkling2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.allreduce_workspace = None
        self.seq_parallel = None
        self.aux_hidden_state_layers = ()

    def _make_layer(self, config, layer_id, quant_config, prefix):
        return PPUInkling2DecoderLayer(config, layer_id, quant_config, prefix)


class PPUInkling2LoopModel(Inkling2LoopModel, PPUInkling2Model):
    def _make_layer(self, config, layer_id, quant_config, prefix):
        layer_cls = (
            PPUInkling2LoopDecoderLayer
            if layer_id in config.loop_core_layers
            else PPUInkling2DecoderLayer
        )
        return layer_cls(config, layer_id, quant_config, prefix)


@MULTIMODAL_REGISTRY.register_processor(
    Inkling2MultiModalProcessor,
    info=Inkling2ProcessingInfo,
    dummy_inputs=Inkling2DummyInputsBuilder,
)
class PPUInkling2ForConditionalGeneration(Inkling2ForConditionalGeneration):
    # Let DefaultModelLoader resolve and validate the index before skipping
    # shards containing only DSpark tensors.
    is_unused_checkpoint_weight = staticmethod(is_draft_weight)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        if not (
            current_platform.is_ppu() and current_platform.is_device_capability((8, 9))
        ):
            raise ValueError("Inkling2 mixed-precision PPU models require Zhenwu M890")
        quant_config = vllm_config.quant_config
        if not isinstance(quant_config, PPUInkling2MixedConfig):
            raise ValueError(
                "Inkling2 PPU requires an MXFP4/channel-wise FP8 checkpoint"
            )
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("Inkling2 PPU does not support pipeline parallelism")
        if vllm_config.lora_config is not None:
            raise ValueError("Inkling2 PPU mixed precision does not support LoRA")
        if vllm_config.speculative_config is not None:
            raise ValueError("Inkling2 PPU speculative decoding is not supported")
        if vllm_config.model_config.enable_prompt_embeds:
            raise ValueError("Inkling2 does not support prompt embeddings")
        self.config = config = vllm_config.model_config.hf_config
        self._checkpoint_load: CheckpointLoad | None = None
        self.text_config = text_config = config.text_config
        self.visual = (
            Inkling2VisionEncoder(config.vision_config, text_config.hidden_size)
            if config.vision_config is not None
            and vllm_config.model_config.multimodal_config is not None
            and vllm_config.model_config.multimodal_config.get_limit_per_prompt("image")
            else None
        )
        model_cls = (
            PPUInkling2LoopModel
            if text_config.loop_config is not None
            else PPUInkling2Model
        )
        self.model = model_cls(text_config, quant_config, f"{prefix}model")
        self.lm_head = ParallelLMHead(
            text_config.padded_vocab_size, text_config.hidden_size
        )
        self.logits_processor = Inkling2LogitsProcessor(
            text_config.padded_vocab_size,
            org_vocab_size=text_config.vocab_size,
            soft_cap=text_config.final_logit_softcapping,
        )
        self._dummy_start = vllm_config.load_config.load_format == "dummy"

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        direct = direct_reload_active(self)
        # Each begin_direct_reload creates a fresh set. plan_loads removes it
        # while tracing, then copies directly without reporting individual
        # Q/K/V norm rows or QKVR shards. Never count a trace as a real load.
        session = getattr(self, "_loaded_params", None) if direct else None
        if direct and session is None:
            raise RuntimeError(
                "Inkling2 PPU cannot validate shards during planned weight reloads. "
                "Disable load plans (use_load_plan=False) and retry the full update."
            )
        load = self._checkpoint_load
        if not direct or load is None or load.session is not session:
            if load is not None:
                # Discard partial linear-layer records from an aborted load.
                for layer in self.model.layers:
                    layer.attn.qkvr.pop_missing_shards()
            load = self._checkpoint_load = CheckpointLoad(
                self._renames, self._shards, session
            )
        loaded = super().load_weights(load.main_weights(weights))
        # Direct updates may arrive in chunks. Check their union at finish.
        if not direct:
            missing = set(dict(self.named_parameters())) - loaded
            self._check_shards()
            if missing:
                raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        return loaded

    def _check_shards(self) -> None:
        load, self._checkpoint_load = self._checkpoint_load, None
        missing = []
        for i, layer in enumerate(self.model.layers):
            prefix = f"model.layers.{i}"
            missing.extend(
                f"{prefix}.attn.qkvr.{shard}"
                for shard in layer.attn.qkvr.pop_missing_shards()
            )
            if load is not None:
                missing.extend(
                    load.missing_norm_rows(
                        f"{prefix}.attn_norm.weight", layer.num_attn_inputs
                    )
                )
        if missing:
            raise ValueError(f"Missing checkpoint tensors: {missing}")

    def process_weights_after_loading(self) -> None:
        self._check_shards()
        if self._dummy_start and reloads_directly(self):
            # DummyModelLoader reports no names. Seed vLLM's completeness
            # check from the recorded layout so even the first real update
            # cannot establish a partial checkpoint as the required set.
            self._required_params = set(self._ckpt_param_names)
            self._dummy_start = False


@MULTIMODAL_REGISTRY.register_processor(
    Inkling2MultiModalProcessor,
    info=Inkling2ProcessingInfo,
    dummy_inputs=Inkling2DummyInputsBuilder,
)
class PPUInkling2LoopForConditionalGeneration(PPUInkling2ForConditionalGeneration):
    pass
