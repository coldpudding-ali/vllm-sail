# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, opt-in Inkling2 runtime; importing this file initializes no device."""

import json
import os
from contextlib import ExitStack

import pytest


@pytest.fixture(scope="module")
def inkling2_runtime(tmp_path_factory):
    """Use isolated or borrowed TP groups without loading a checkpoint."""
    with pytest.MonkeyPatch.context() as env, ExitStack() as cleanup:
        env.setenv("HF_HUB_OFFLINE", "1")
        env.setenv("TRANSFORMERS_OFFLINE", "1")
        import torch

        import vllm_sail

        vllm_sail.register_out_of_tree()
        from vllm.config import (
            ModelConfig,
            ParallelConfig,
            VllmConfig,
            set_current_vllm_config,
        )
        from vllm.distributed import (
            destroy_distributed_environment,
            destroy_model_parallel,
            ensure_model_parallel_initialized,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            init_distributed_environment,
            model_parallel_is_initialized,
        )
        from vllm.models.inkling2.configs import Inkling2LoopMMConfig
        from vllm.platforms import current_platform
        from vllm.utils.torch_utils import set_default_torch_dtype

        from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig

        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        assert world in (1, 2), "This synthetic suite covers actual TP=1 or TP=2"
        assert 0 <= rank < world and 0 <= local_rank < torch.cuda.device_count()
        assert current_platform.is_ppu()
        assert current_platform.is_device_capability((8, 9))
        assert torch.distributed.is_backend_available("nccl")
        previous_device = torch.cuda.current_device()
        cleanup.callback(torch.cuda.set_device, previous_device)
        torch.cuda.set_device(local_rank)
        root = tmp_path_factory.mktemp("synthetic_inkling2_runtime")
        source_names = (
            "wq_du",
            "wr_du",
            "gate_attn",
            "attn_sink_proj",
            "wk_dv",
            "wv_dv",
        )
        metadata = {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "eos_token_id": 1,
            "torch_dtype": "bfloat16",
            "vision_config": None,
            "text_config": {
                "torch_dtype": "bfloat16",
                "vocab_size": 128,
                "unpadded_vocab_size": 120,
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 3 * world,
                "num_key_value_heads": world,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 32,
                "local_layer_ids": [0, 1, 3],
                "sliding_window_size": 32,
                "sconv_kernel_size": 4,
                "model_max_length": 128,
                "n_layers_per_attn_res_block": 1,
                "n_routed_experts": 16,
                "num_experts_per_tok": 8,
                "n_shared_experts": 0,
                "intermediate_size": 128,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": True,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 3,
                    "num_passes": 3,
                    "gate_rank": 16,
                    "is_varloop": False,
                },
                "loop_share_cache": False,
            },
            "quantization_config": {
                "quant_method": "mxfp4",
                "group_size": 32,
                "activation_scheme": "dynamic",
                "fmt": "e4m3",
                "fp8_channelwise_layers": [
                    *(f"attn.{name}" for name in source_names),
                    "attn.wo_ud",
                ],
            },
        }
        (root / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
        config = VllmConfig(
            model_config=ModelConfig(
                model=str(root),
                dtype="bfloat16",
                max_model_len=128,
                skip_tokenizer_init=True,
                tokenizer_mode="hf",
            ),
            parallel_config=ParallelConfig(
                tensor_parallel_size=world,
                distributed_executor_backend="external_launcher",
            ),
        )
        assert isinstance(config.model_config.hf_config, Inkling2LoopMMConfig)
        assert isinstance(config.quant_config, PPUInkling2MixedConfig)
        assert config.model_config.quantization == PPUInkling2MixedConfig.get_name()
        assert config.quant_config.fp8_channelwise_layers == ["attn.qkvr", "attn.wo_ud"]
        owned = not torch.distributed.is_initialized()
        if not owned:
            assert model_parallel_is_initialized(), "Borrow only complete vLLM groups"
        with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
            try:
                if owned:
                    method = "env://" if world > 1 else f"file://{root / 'rendezvous'}"
                    init_distributed_environment(
                        world_size=world,
                        rank=rank,
                        distributed_init_method=method,
                        local_rank=local_rank,
                        backend="nccl",
                    )
                ensure_model_parallel_initialized(world, 1, backend="nccl")
                assert get_tensor_model_parallel_world_size() == world
                assert get_tensor_model_parallel_rank() == rank
                with torch.inference_mode(), torch.device(f"cuda:{local_rank}"):
                    yield config
            finally:
                if owned:
                    destroy_model_parallel()
                    destroy_distributed_environment()
