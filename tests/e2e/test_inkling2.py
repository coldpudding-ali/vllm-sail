# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real registered objects with synthetic metadata/weights, not engine E2E."""

import json

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _source_name(name):
    if name.startswith("lm_head."):
        return name.replace("lm_head.", "model.llm.unembed.", 1)
    if name.startswith("model.embed_tokens."):
        return name.replace("model.embed_tokens.", "model.llm.embed.", 1)
    name = name.replace("model.", "model.llm.", 1)
    return (
        name.replace(".q_scale", ".q_l2_clip.scale")
        .replace(".r_scale", ".rel_l2_clip.scale")
        .replace(".rel_logits_proj", ".rel_logits_proj.proj")
    )


def _synthetic_weights(model):
    """Load deterministic source shards through the real model loader."""
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )
    from vllm.models.inkling2.nvidia.model import Inkling2RMSNorm
    from vllm.models.inkling2.nvidia.sconv import Inkling2ShortConv

    from vllm_sail.models.inkling2.contracts import QKVR_PROJECTIONS
    from vllm_sail.models.inkling2.moe import PPUInkling2Experts

    world = get_tensor_model_parallel_world_size()
    modules = dict(model.named_modules())
    generator = torch.Generator(device="cpu").manual_seed(19)
    for name, param in model.named_parameters():
        parent_name, _, leaf = name.rpartition(".")
        parent = modules[parent_name]
        if isinstance(parent, MergedColumnParallelLinear):
            assert len(parent.output_sizes) == 7  # The fixture exercises fused pad.
            for shard, projection in enumerate(QKVR_PROJECTIONS):
                rows = parent.output_sizes[shard]
                source_name = _source_name(name.replace(".qkvr.", f".{projection}."))
                if leaf == "weight":
                    source = (
                        torch.randint(
                            -3,
                            4,
                            (rows, parent.input_size),
                            generator=generator,
                            device="cpu",
                        )
                        .float()
                        .to(param.dtype)
                    )
                else:
                    assert leaf == "weight_scale"
                    source = (
                        torch.arange(rows, dtype=torch.float32, device="cpu") % 13 + 1
                    )[:, None] / 32
                yield source_name, source
            continue
        if isinstance(parent, Inkling2RMSNorm):
            for index in range(param.shape[0]):
                source = (
                    1 + index / 8 + torch.arange(param.shape[-1], device="cpu") % 4 / 32
                ).to(param.dtype)
                if param.shape[0] == 3:
                    projection = ("q_input_norm", "k_input_norm", "v_input_norm")[index]
                    source_name = _source_name(
                        name.replace(".attn_norm.", f".{projection}.")
                    )
                else:
                    source_name = _source_name(name)
                yield source_name, source
            continue
        shape = list(param.shape)
        if isinstance(parent, PPUInkling2Experts):
            shape[0] = model.text_config.n_routed_experts
        elif isinstance(parent, RowParallelLinear) and leaf == "weight":
            shape[1] = parent.input_size
        elif isinstance(parent, VocabParallelEmbedding) and leaf == "weight":
            shape[0] = model.text_config.padded_vocab_size
        elif leaf in ("q_scale", "r_scale"):
            shape[0] *= world
        elif isinstance(parent, Inkling2ShortConv) and ".attn." in name:
            # Only K/V streams are sharded; attn-/mlp-out convs are replicated.
            if leaf == "static_w":
                shape[1] *= world
            else:
                shape[0] *= world
        if param.dtype == torch.uint8:
            if leaf.endswith("weight_scale"):
                source = torch.randint(
                    125,
                    128,
                    shape,
                    dtype=torch.uint8,
                    generator=generator,
                    device="cpu",
                )
            else:
                source = torch.randint(
                    0, 256, shape, dtype=torch.uint8, generator=generator, device="cpu"
                )
        elif leaf.endswith("weight_scale"):
            source = torch.full(shape, 1 / 32, dtype=param.dtype, device="cpu")
        else:
            source = (torch.randn(shape, generator=generator, device="cpu") / 32).to(
                param.dtype
            )
        yield _source_name(name), source


@pytest.fixture(params=["plain", "loop"])
def unloaded_model(inkling2_runtime, tmp_path, request):
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.model_loader.utils import (
        get_model_architecture,
        initialize_model,
    )
    from vllm.models.inkling2.configs import Inkling2LoopMMConfig, Inkling2MMConfig

    from vllm_sail.models.inkling2.model import (
        PPUInkling2ForConditionalGeneration,
        PPUInkling2LoopForConditionalGeneration,
    )
    from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig

    looped = request.param != "plain"
    metadata = inkling2_runtime.model_config.hf_config.to_dict()
    metadata["model_type"] = "inkling2_loop" if looped else "inkling2"
    architecture = (
        "Inkling2LoopForConditionalGeneration"
        if looped
        else "Inkling2ForConditionalGeneration"
    )
    metadata["architectures"] = [architecture]
    metadata["text_config"]["loop_share_cache"] = False
    if not looped:
        metadata["text_config"]["loop_config"] = None
    (tmp_path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            max_model_len=128,
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
        ),
        parallel_config=inkling2_runtime.parallel_config,
    )
    assert isinstance(
        config.model_config.hf_config,
        Inkling2LoopMMConfig if looped else Inkling2MMConfig,
    )
    assert isinstance(config.quant_config, PPUInkling2MixedConfig)
    cls, resolved = get_model_architecture(config.model_config)
    assert resolved == architecture
    assert cls is (
        PPUInkling2LoopForConditionalGeneration
        if looped
        else PPUInkling2ForConditionalGeneration
    )
    with set_current_vllm_config(config):
        model = initialize_model(config)
        assert type(model) is cls
        yield model, config, dict(_synthetic_weights(model))


@pytest.fixture
def synthetic_model(unloaded_model):
    import torch
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    model, config, sources = unloaded_model
    expected_parameters = set(dict(model.named_parameters()))
    loaded = model.load_weights(iter(sources.items()))
    assert loaded == expected_parameters
    loader = DefaultModelLoader(
        LoadConfig(model_loader_extra_config={"enable_weights_track": True})
    )
    loader.track_weights_loading(model, loaded, quantized=True)
    # Child hooks must follow quantized-layer postprocessing.
    process_weights_after_loading(model, config.model_config, torch.device("cuda"))
    return model, config, sources


def test_checkpoint_rejects_missing_shards_and_aliases(unloaded_model):
    model, _, sources = unloaded_model
    expert = "model.llm.layers.0.mlp.experts.w2_weight"
    alias = "model.layers.0.mlp.experts.w2_weight"
    with pytest.raises(ValueError, match="Duplicate Inkling2 checkpoint tensor"):
        model.load_weights([(expert, sources[expert]), (alias, sources[expert])])
    for missing, target in (
        ("model.llm.layers.0.attn.wv_dv.weight_scale", "qkvr.weight_scale"),
        ("model.llm.layers.2.k_input_norm.weight", "attn_norm.weight.1"),
    ):
        with pytest.raises(ValueError, match=f"Missing checkpoint tensors.*{target}"):
            model.load_weights((n, t) for n, t in sources.items() if n != missing)
    assert model.load_weights(sources.items()) == set(dict(model.named_parameters()))


def test_direct_reload_tracks_norm_rows_across_chunks(unloaded_model):
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.model_loader.reload import plan_loads
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        record_checkpoint_layout,
    )

    model, _, sources = unloaded_model
    q, k, v = [f"model.llm.layers.2.{p}_input_norm.weight" for p in "qkv"]
    record_checkpoint_layout(model)
    # Even a complete plan can replay a subset that omits K. Refuse it
    # before tracing can populate the shard record or produce a reusable plan.
    begin_direct_reload(model)
    metadata = [ParamMeta(n, sources[n].dtype, sources[n].shape) for n in (q, k, v)]
    with pytest.raises(
        RuntimeError, match="planned weight reloads.*use_load_plan=False"
    ):
        plan_loads(model, metadata)
    assert model._checkpoint_load is None

    begin_direct_reload(model)
    model.load_weights([(q, sources[q])])
    with pytest.raises(ValueError, match="Duplicate Inkling2 checkpoint tensor"):
        model.load_weights([("model.layers.2.q_input_norm.weight", sources[q])])

    # A fresh begin after a failed update must discard the old row record.
    begin_direct_reload(model)
    model.load_weights([(q, sources[q])])
    model.load_weights([(v, sources[v])])
    with pytest.raises(
        ValueError, match="Missing checkpoint tensors.*attn_norm.weight.1"
    ):
        model.process_weights_after_loading()

    begin_direct_reload(model)
    for name in (v, q, k):
        model.load_weights([(name, sources[name])])
    model.process_weights_after_loading()


def test_dummy_start_requires_complete_first_checkpoint(inkling2_runtime, monkeypatch):
    import torch
    from deep_gemm import preprocess_mxfp4_scales
    from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        finish_direct_reload,
    )

    from vllm_sail.models.inkling2.quant_config import PPUInkling2MixedConfig

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    config = VllmConfig(
        model_config=inkling2_runtime.model_config,
        parallel_config=inkling2_runtime.parallel_config,
        load_config=LoadConfig(load_format="dummy"),
        quant_config=PPUInkling2MixedConfig(["model.layers.3.mlp.experts"]),
    )
    with set_current_vllm_config(config):
        loader = DummyModelLoader(config.load_config)
        model = loader.load_model(config, config.model_config)
        mxfp4 = model.model.layers[0].mlp.experts
        fp8 = model.model.layers[3].mlp.experts
        assert (mxfp4.weight_format, fp8.weight_format) == ("mxfp4", "fp8")
        assert mxfp4._runtime_scales_ready and fp8._runtime_scales_ready
        for name in ("w13", "w2"):
            torch.testing.assert_close(
                getattr(mxfp4, f"{name}_runtime_scale"),
                preprocess_mxfp4_scales(getattr(mxfp4, f"{name}_weight_scale")),
                rtol=0,
                atol=0,
            )
            scale = getattr(fp8, f"{name}_runtime_scale")
            assert (scale > 0).all()
            torch.testing.assert_close(scale, getattr(fp8, f"{name}_weight_scale"))

        begin_direct_reload(model)
        sources = dict(_synthetic_weights(model))
        missing = "model.llm.layers.3.mlp.experts.w2_weight_scale"
        model.load_weights((n, t) for n, t in sources.items() if n != missing)
        with pytest.raises(RuntimeError, match="direct reload: .*w2_weight_scale"):
            finish_direct_reload(model, config.model_config, torch.device("cuda"))
        # The expert must also leave dummy mode on its first real shard.
        with pytest.raises(
            RuntimeError, match="FP8 weights are incomplete.*w2_weight_scale"
        ):
            fp8.process_weights_after_loading()

        begin_direct_reload(model)
        model.load_weights(sources.items())
        finish_direct_reload(model, config.model_config, torch.device("cuda"))
        assert mxfp4._runtime_scales_ready and fp8._runtime_scales_ready
        assert (fp8.w2_runtime_scale == 1 / 32).all()


def test_registered_model_complete_source_load_and_finalize(synthetic_model):
    import torch
    from deep_gemm import preprocess_mxfp4_scales
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel

    from vllm_sail.model_executor.kernels.linear.scaled_mm.ppu import (
        PPUDeepGemmFP8ScaledMMLinearKernel,
    )
    from vllm_sail.models.inkling2.contracts import QKVR_PROJECTIONS
    from vllm_sail.models.inkling2.model import PPUInkling2LoopModel, PPUInkling2Model

    model, config, sources = synthetic_model
    text = model.text_config
    assert len(model.model.layers) == text.num_hidden_layers == 4
    assert model.visual is None
    assert model.model.seq_parallel_paths is False
    if text.loop_config is not None:
        assert isinstance(model.model, PPUInkling2LoopModel)
        assert model.model.forward.__func__ is Inkling2LoopModel.forward
        assert PPUInkling2LoopModel.__mro__[1:3] == (
            Inkling2LoopModel,
            PPUInkling2Model,
        )
        queries = (
            model.model.middle_cycle_cross_pass_queries.detach().cpu().view(2, 2, 256)
        )
        kv = (
            model.model.middle_cycle_cross_pass_kv_queries.detach()
            .cpu()
            .view(2, 2, 256)
        )
        expected = (
            torch.stack((queries[:, 0], kv[:, 0], kv[:, 1], queries[:, 1]), 1) / 16
        )
        torch.testing.assert_close(
            model.model.message_queries.cpu(), expected, rtol=0, atol=0
        )
    else:
        assert type(model.model) is PPUInkling2Model
    for i, layer in enumerate(model.model.layers):
        qkvr = layer.attn.qkvr
        weight = qkvr.weight.detach().cpu()
        if not isinstance(qkvr.scheme.fp8_linear, PPUDeepGemmFP8ScaledMMLinearKernel):
            weight = weight.t()
        offset = 0
        for shard, projection in enumerate(QKVR_PROJECTIONS):
            n = layer.attn.split_sizes[shard]
            source_prefix = f"model.llm.layers.{i}.attn.{projection}"
            start = get_tensor_model_parallel_rank() * n
            torch.testing.assert_close(
                weight[offset : offset + n].float(),
                sources[source_prefix + ".weight"][start : start + n].float(),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                qkvr.weight_scale[offset : offset + n].cpu(),
                sources[source_prefix + ".weight_scale"][start : start + n],
                rtol=0,
                atol=0,
            )
            offset += n
        pad = layer.attn.split_sizes[-1]
        torch.testing.assert_close(
            weight[-pad:].float(),
            torch.zeros_like(weight[-pad:].float()),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            qkvr.weight_scale[-pad:].cpu(),
            torch.ones((pad, 1), dtype=torch.float32, device="cpu"),
            rtol=0,
            atol=0,
        )
        experts = layer.mlp.experts
        assert experts.backend == "w4a4"
        assert set(experts.state_dict()) == {
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        }
        start = get_tensor_model_parallel_rank() * experts.num_experts
        for name, param in experts.named_parameters():
            source = sources[f"model.llm.layers.{i}.mlp.experts.{name}"]
            torch.testing.assert_close(
                param.cpu(), source[start : start + experts.num_experts], rtol=0, atol=0
            )
        for name in ("w13", "w2"):
            raw = getattr(experts, f"{name}_weight_scale")
            torch.testing.assert_close(
                getattr(experts, f"{name}_runtime_scale"),
                preprocess_mxfp4_scales(raw),
                rtol=0,
                atol=0,
            )
        assert layer.attn.rel_proj_shifted is not None
    assert config.model_config.skip_tokenizer_init


def test_loop_mro_controller_aliases_and_public_cache_owners(synthetic_model):
    from vllm.models.inkling2.nvidia.loop import LOOP_STREAMS, Inkling2LoopDecoderLayer
    from vllm.models.inkling2.nvidia.model import Inkling2DecoderLayer

    from vllm_sail.models.inkling2.model import (
        PPUInkling2DecoderLayer,
        PPUInkling2LoopDecoderLayer,
    )

    model, config, _ = synthetic_model
    text = model.text_config
    captures = {}
    for i, layer in enumerate(model.model.layers):
        visits = text.layer_visit_ids(i)
        assert [capture.layer_id for capture in layer.mlp.routing_captures] == visits
        for visit, capture in zip(visits, layer.mlp.routing_captures, strict=True):
            captures[visit] = capture
        passes = text.num_loop_passes if i in text.loop_core_layers else 1
        assert len(layer.conv_states) == passes
        assert layer.conv_state is layer.conv_states[0]
        assert layer.attn.conv_states == layer.conv_states
        assert layer.attn_sconv.owner is layer.mlp_sconv.owner is layer.conv_state
        assert layer.attn.k_sconv.owner is layer.attn.v_sconv.owner is layer.conv_state
        assert len({id(owner) for owner in layer.conv_states}) == passes
        for owner in layer.conv_states:
            assert (
                config.compilation_config.static_forward_context[owner.prefix] is owner
            )
            assert owner.get_kv_cache_config(config) is not None
        caches = [layer.attn, *layer.attn.pass_caches]
        assert len(caches) == passes
        assert len({id(cache.kv_cache) for cache in caches}) == len(caches)
        for cache in caches:
            assert (
                config.compilation_config.static_forward_context[cache.prefix] is cache
            )
            assert cache.get_kv_cache_config(config) is not None
        if i in text.loop_core_layers:
            assert type(layer) is PPUInkling2LoopDecoderLayer
            assert type(layer).__mro__[1:4] == (
                Inkling2LoopDecoderLayer,
                PPUInkling2DecoderLayer,
                Inkling2DecoderLayer,
            )
            assert list(layer.controllers) == list(LOOP_STREAMS)
            for stream_idx, controller in enumerate(layer.controllers.values()):
                assert (
                    controller.down_weight.data_ptr()
                    == layer.controller_down[stream_idx].data_ptr()
                )
                assert (
                    controller.gain_weight.data_ptr()
                    == layer.controller_gain_forget[
                        stream_idx, : text.hidden_size
                    ].data_ptr()
                )
                assert (
                    controller.forget_weight.data_ptr()
                    == layer.controller_gain_forget[
                        stream_idx, text.hidden_size :
                    ].data_ptr()
                )
        else:
            assert type(layer) is PPUInkling2DecoderLayer
    assert sorted(captures) == list(range(text.num_layer_visits))
    assert len({id(capture) for capture in captures.values()}) == text.num_layer_visits
    if text.loop_config is not None:
        assert [text.layer_visit_ids(i) for i in range(4)] == [
            [0],
            [1, 3, 5],
            [2, 4, 6],
            [7],
        ]
        assert text.num_layer_visits == 8


def test_loaded_native_norms_against_exact_binary_reference(synthetic_model):
    import torch

    model, _, sources = synthetic_model
    # All rows have RMS=1. With eps=1e-6 and binary weights from the synthetic
    # loader, the correction is much smaller than half a BF16 ULP. Its only
    # final BF16 rounding therefore gives exactly sign(x) * loaded weight.
    x = (
        (1 - 2 * (torch.arange(256, device="cuda") % 2))
        .float()
        .expand(3, -1)
        .contiguous()
    )
    for i, layer in enumerate(model.model.layers):
        for index in range(layer.num_attn_inputs):
            actual = layer.attn_norm(x, index)
            norm = "attn_norm" if layer.is_local else f"{'qkv'[index]}_input_norm"
            source = sources[f"model.llm.layers.{i}.{norm}.weight"]
            expected = (x * source.to(x.device).float()).to(torch.bfloat16)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("looped", [False, True])
def test_loader_selects_main_shards_without_separate_mtp(
    inkling2_runtime, tmp_path, looped
):
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from vllm_sail.models.inkling2.model import (
        PPUInkling2ForConditionalGeneration,
        PPUInkling2LoopForConditionalGeneration,
    )

    model = (
        PPUInkling2LoopForConditionalGeneration
        if looped
        else PPUInkling2ForConditionalGeneration
    )
    target = "model.llm.embed.weight"
    shard = "model-00001-of-00001.safetensors"
    draft = "layers.0.self_attn.q_proj.weight"
    for name, key, value in (
        (shard, target, 1),
        ("mtp.safetensors", draft, 2),
        ("model.safetensors", target, 3),  # stale, not in the index
    ):
        save_file({key: torch.tensor([value], device="cpu")}, tmp_path / name)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {target: shard, draft: "mtp.safetensors"}}),
        encoding="utf-8",
    )
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    config = SimpleNamespace(model=str(tmp_path), revision=None)
    weights = list(loader.get_all_weights(config, model))
    assert len(weights) == 1 and weights[0][0] == target
    assert weights[0][1].item() == 1

    (tmp_path / shard).unlink()
    with pytest.raises(FileNotFoundError, match=shard):
        list(loader.get_all_weights(config, model))


def test_full_48_visit_mapping_without_allocating_weights(inkling2_runtime):
    from vllm.models.inkling2.configs import Inkling2LoopMMConfig, Inkling2ModelConfig

    text = Inkling2ModelConfig(
        hidden_size=2304,
        intermediate_size=1152,
        num_hidden_layers=24,
        vocab_size=201024,
        unpadded_vocab_size=200058,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        local_layer_ids=[i for i in range(24) if i % 6 != 5],
        sliding_window_size=1024,
        sconv_kernel_size=4,
        log_scaling_n_floor=8192,
        n_routed_experts=128,
        num_experts_per_tok=8,
        n_shared_experts=0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        loop_config={
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        },
    )
    full = Inkling2LoopMMConfig(
        text_config=text, architectures=["Inkling2LoopForConditionalGeneration"]
    )
    assert full.text_config.num_layer_visits == 48
    order = [*range(6), *(i for _ in range(3) for i in range(6, 18)), *range(18, 24)]
    for i in range(24):
        expected = [visit for visit, layer_id in enumerate(order) if layer_id == i]
        assert text.layer_visit_ids(i) == expected
    flattened = [visit for i in range(24) for visit in text.layer_visit_ids(i)]
    assert sorted(flattened) == list(range(48))


def test_real_image_processor_patch_order_and_padding(inkling2_runtime):
    import numpy as np
    import torch
    from vllm.models.inkling2.processing import Inkling2ImageProcessor

    pixels = np.arange(41 * 43 * 3, dtype=np.uint16).reshape(41, 43, 3).astype(np.uint8)
    processor = Inkling2ImageProcessor()
    result = processor.preprocess([pixels])
    assert result["vision_pixels"].dtype == torch.bfloat16
    assert result["vision_pixels"].shape == (4, 40, 40, 3)
    torch.testing.assert_close(
        result["vision_grid_thw"].cpu(),
        torch.tensor([[1, 2, 2]], device="cpu"),
        rtol=0,
        atol=0,
    )
    # Independent row-major tiling of a padded image; uint8 values and -1
    # are all exactly representable in BF16, so no image tolerance is needed.
    padded = torch.full((80, 80, 3), -1, dtype=torch.bfloat16, device="cpu")
    padded[:41, :43] = torch.from_numpy(pixels).to(torch.bfloat16)
    expected = torch.stack(
        [padded[y : y + 40, x : x + 40] for y in (0, 40) for x in (0, 40)]
    )
    torch.testing.assert_close(result["vision_pixels"].cpu(), expected, rtol=0, atol=0)


def test_real_renderer_and_parser_with_local_tokenizer(inkling2_runtime):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.inkling import INKLING_CONTROL_TOKENS, InklingParser
    from vllm.renderers.inkling import _HfBackedTmlTokenizer
    from vllm.renderers.inkling_encoding import (
        SPECIAL_TOKEN_SPELLINGS,
        render_inkling2_messages,
    )

    # A real byte-level tokenizer, constructed locally with no Hub access or
    # checkpoint vocabulary. Unlike an internal mock, it genuinely tokenizes
    # and decodes the JSON and all ordinary message text.
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {char: i for i, char in enumerate(alphabet)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    specials = sorted(
        (set(SPECIAL_TOKEN_SPELLINGS) | set(INKLING_CONTROL_TOKENS))
        - {"<|content_audio_input|>", "<|audio_end|>"}
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, additional_special_tokens=specials
    )
    adapter = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hello"},
    ]
    ids = render_inkling2_messages(messages, adapter, reasoning_effort=0.8)
    assert tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    ) == (
        "<|message_system|><|content_text|>rules<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.8<|end_message|>"
        "<|message_user|><|content_text|>hello<|end_message|>"
    )
    request = ChatCompletionRequest(
        model="synthetic-inkling2",
        messages=messages,
        tools=[
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            }
        ],
    )
    output = (
        "<|content_thinking|>check weather<|end_message|>"
        "<|message_model|><|content_text|>checking<|end_message|>"
        '<|message_model|><|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF"}}<|end_message|>'
    )
    parser = InklingParser(tokenizer)
    reasoning, content, calls = parser.parse(
        output,
        request,
        model_output_token_ids=tokenizer.encode(output, add_special_tokens=False),
    )
    assert reasoning == "check weather" and content == "checking"
    assert calls is not None and len(calls) == 1
    assert calls[0].name == "get_weather" and json.loads(calls[0].arguments) == {
        "city": "SF"
    }
