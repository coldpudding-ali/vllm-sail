# SPDX-License-Identifier: Apache-2.0
"""Device checks for SAIL MegaMoE weight loading and dispatch."""

import pytest

pytestmark = pytest.mark.ppu


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("fp4xfp4", marks=pytest.mark.cap89),
        pytest.param("fp8xfp4", marks=pytest.mark.cap89),
        pytest.param("fp8xfp8", marks=pytest.mark.cap89),
        pytest.param("int8xint8", marks=pytest.mark.cap80),
    ],
)
@pytest.mark.parametrize("tokens", [0, 3, 17])
def test_step5_swiglu_step_kernel_and_padding(monkeypatch, tmp_path, mode, tokens):
    """Expert weights, Step activation and routing weights keep kernel semantics."""
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config

    from vllm_sail.models.step5 import mega_moe

    quant_config = Mxfp4Config()
    if mode in ("fp8xfp8", "int8xint8"):
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
            CompressedTensorsConfig,
        )

        common = {
            "num_bits": 8,
            "type": "int" if mode == "int8xint8" else "float",
            "symmetric": True,
        }
        quant_config = CompressedTensorsConfig.from_config(
            {
                "format": "int-quantized" if mode == "int8xint8" else "float-quantized",
                "config_groups": {
                    "experts": {
                        "targets": ["Linear"],
                        "weights": common | {"strategy": "channel", "dynamic": False},
                        "input_activations": common
                        | {"strategy": "token", "dynamic": True},
                    },
                },
            }
        )
    else:
        monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", mode)
    torch.cuda.set_device(0)
    dist.init_process_group(
        "nccl",
        init_method=(tmp_path / "step5-rendezvous").as_uri(),
        rank=0,
        world_size=1,
    )
    group = dist.group.WORLD
    monkeypatch.setattr(
        mega_moe, "get_ep_group", lambda: SimpleNamespace(device_group=group)
    )
    config = SimpleNamespace(
        kv_transfer_config=None,
        speculative_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            enable_dbo=False,
            tensor_parallel_size=4,
            data_parallel_size=1,
            pipeline_parallel_size=2,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    try:
        e, h, i = 2, 2048, 256 if mode == "int8xint8" else 128
        with torch.device("cuda"):
            layer = mega_moe.PPUStep5MegaMoEExperts(
                config,
                num_experts=e,
                top_k=2,
                hidden_size=h,
                intermediate_size=i,
                quant_config=quant_config,
                activation="swiglustep",
                activation_clamp=7.0,
                prefix="model.layers.3.moe.experts.routed_experts",
            )
            hidden = torch.full((tokens, h), 0.5, dtype=torch.bfloat16)
            ids = torch.tensor([0, 1], dtype=torch.int64).expand(tokens, 2).contiguous()
            weights = torch.full((tokens, 2), 0.25, dtype=torch.float32)
            padding = torch.arange(tokens) == tokens - 1
            for name, param in layer.named_parameters():
                width = h if name.startswith("w13") else i
                rows = 2 * i if name.startswith("w13") else h
                scale = name.endswith("scale")
                if mode in ("fp8xfp8", "int8xint8"):
                    down_scale = 1 / i if mode == "int8xint8" else 1 / 128
                    raw = (
                        torch.full(
                            (e, rows),
                            1 / 128 if name.startswith("w13") else down_scale,
                            dtype=torch.float32,
                        )
                        if scale
                        else torch.ones(e, rows, width).to(
                            torch.int8 if mode == "int8xint8" else torch.float8_e4m3fn
                        )
                    )
                else:
                    raw = torch.full(
                        (e, rows, width // (32 if scale else 2)),
                        0x78 if scale else 0x22,
                        dtype=torch.uint8,
                    )
                assert layer.weight_loader(param, raw, return_success=True)
        monkeypatch.setattr(
            layer, "_synchronize_first_launch", lambda: dist.barrier(group=group)
        )
        if mode == "int8xint8":
            from vllm_sail.utils.deep_gemm_mega import mega_moe_api

            api = mega_moe_api(mode)
            expected_banks = api.transform_weights_for_mega_moe(
                layer.l1_weights, layer.l2_weights
            )
        layer.prepare_weights()
        assert layer.mma_type == mode
        if mode == "int8xint8":
            for bank, expected_bank in zip(
                (layer.l1_weights, layer.l2_weights), expected_banks, strict=True
            ):
                for tensor, expected_tensor in zip(bank, expected_bank, strict=True):
                    torch.testing.assert_close(tensor, expected_tensor, rtol=0, atol=0)
            prepared = tuple(
                t.data_ptr()
                for bank in (layer.l1_weights, layer.l2_weights)
                for t in bank
            )
            layer.prepare_weights()
            assert (
                tuple(
                    t.data_ptr()
                    for bank in (layer.l1_weights, layer.l2_weights)
                    for t in bank
                )
                == prepared
            )
        if mode == "fp8xfp4":
            assert all(len(bank) == 3 for bank in (layer.l1_weights, layer.l2_weights))
        output = layer(hidden, weights, ids, padding)
        torch.cuda.synchronize()
        gate = torch.tensor(8.0)
        reference = (torch.nn.functional.silu(gate).clamp(max=7) * 7 * 0.5).item()
        expected = torch.full_like(output, reference)
        expected.masked_fill_(padding[:, None], 0)
        torch.testing.assert_close(output, expected, rtol=0.06, atol=0.02)
        second = layer(hidden, weights * 0.5, ids, padding)
        torch.cuda.synchronize()
        torch.testing.assert_close(second, output * 0.5, rtol=0.02, atol=0.02)
        if mode == "int8xint8":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                layer(hidden, weights, ids, padding)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                replay_output = layer(hidden, weights, ids, padding)
            for factor in (0.5, 1.0):
                weights.fill_(0.25 * factor)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    replay_output, expected * factor, rtol=0.06, atol=0.02
                )
    finally:
        torch.cuda.synchronize()
        cache = mega_moe.PPUStep5MegaMoEExperts._symm_buffers
        for key, buffer in list(cache.items()):
            if key[0] == id(group):
                buffer.destroy()
                del cache[key]
        dist.destroy_process_group()


@pytest.mark.cap89
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_step5_bf16_runner_accepts_local_padding(
    monkeypatch, sequence_parallel, raises
):
    """SP routing uses post-gather padding; the original context is always restored."""
    from types import SimpleNamespace

    import torch
    from vllm.forward_context import get_forward_context, override_forward_context
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_sail.models.step5 import mega_moe

    calls = []

    def gather(x):
        calls.append("gather")
        return torch.cat((x, x), dim=0)

    def shard(x):
        calls.append("shard")
        return x[: x.shape[0] // 2]

    monkeypatch.setattr(mega_moe, "sp_all_gather", gather)
    monkeypatch.setattr(mega_moe, "sp_shard", shard)

    def forward(self, x, logits):
        expected = torch.cat((mask, mask)) if sequence_parallel else original.is_padding
        torch.testing.assert_close(get_forward_context().is_padding, expected)
        if sequence_parallel:
            assert get_forward_context().is_padding.shape[0] == x.shape[0]
        if raises:
            raise RuntimeError("tail-layer compute failed")
        return x + 1

    monkeypatch.setattr(MoERunner, "forward", forward)
    runner = mega_moe.PPUStep5BF16MoERunner.__new__(mega_moe.PPUStep5BF16MoERunner)
    torch.nn.Module.__init__(runner)
    runner.sequence_parallel = sequence_parallel
    runner.moe_config = SimpleNamespace(is_sequence_parallel=False)
    x = torch.ones(3, 16, device="cuda", dtype=torch.bfloat16)
    mask = torch.tensor([False, False, True], device="cuda")
    original = SimpleNamespace(
        is_padding=torch.zeros(5, device="cuda", dtype=torch.bool), dp_metadata=None
    )
    with override_forward_context(original):
        if raises:
            with pytest.raises(RuntimeError, match="tail-layer compute failed"):
                runner(x, x, padding=mask)
        else:
            result = runner(x, x, padding=mask)
            torch.testing.assert_close(result[:2], x[:2] + 1)
            torch.testing.assert_close(result[2], torch.zeros_like(result[2]))
        assert get_forward_context() is original
        assert original.is_padding.shape == (5,)
    expected = ["gather"] * 3 + ([] if raises else ["shard"])
    assert calls == (expected if sequence_parallel else [])


@pytest.mark.cap89
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("counts", [(1, 1), (2, 2), (6, 6), (1, 6), (0, 3), (4, 8)])
@pytest.mark.parametrize("dp_rank", [0, 1])
@pytest.mark.parametrize("with_padding", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_step5_bf16_runner_aligns_dp_dispatch_sizes(
    monkeypatch, tp_size, counts, dp_rank, with_padding, raises
):
    """BF16 fallback dispatch/combine uses TP-aligned sizes, keeping later DP metadata clean."""
    from types import SimpleNamespace

    import torch
    from vllm.forward_context import (
        DPMetadata,
        get_forward_context,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_sail.models.step5 import mega_moe

    aligned = [((count + tp_size - 1) // tp_size) * tp_size for count in counts]
    rows = aligned[dp_rank] // tp_size
    hidden = torch.ones(rows, 16, dtype=torch.bfloat16)
    mask = torch.arange(rows) >= min(counts[dp_rank], rows)
    metadata = DPMetadata(torch.tensor(counts, dtype=torch.int32))
    original = SimpleNamespace(is_padding=None, dp_metadata=metadata)
    monkeypatch.setattr(
        mega_moe, "get_tensor_model_parallel_world_size", lambda: tp_size, raising=False
    )
    monkeypatch.setattr(
        mega_moe, "sp_all_gather", lambda x: torch.cat([x] * tp_size, dim=0)
    )
    monkeypatch.setattr(mega_moe, "sp_shard", lambda x: x[:rows])

    def forward(self, x, logits):
        current = get_forward_context()
        with self._sequence_parallel_context():
            sizes = current.dp_metadata.get_chunk_sizes_across_dp_rank()
            assert sizes[dp_rank] == x.shape[0] == logits.shape[0]
            assert sizes == aligned
            assert current.dp_metadata is not metadata
            if with_padding:
                torch.testing.assert_close(
                    current.is_padding, torch.cat([mask] * tp_size)
                )
            else:
                assert current.is_padding is None
            if raises:
                raise RuntimeError("tail-layer compute failed")
            output = x + 1
            # combine must stay in the same size context as dispatch.
            assert current.dp_metadata.get_chunk_sizes_across_dp_rank() == sizes
        assert current.dp_metadata.local_sizes is None
        return output

    monkeypatch.setattr(MoERunner, "forward", forward)
    runner = mega_moe.PPUStep5BF16MoERunner.__new__(mega_moe.PPUStep5BF16MoERunner)
    torch.nn.Module.__init__(runner)
    runner.sequence_parallel = True
    runner.moe_config = SimpleNamespace(
        sp_size=1, pcp_size=1, use_ep=True, is_sequence_parallel=False
    )
    with override_forward_context(original):
        if raises:
            with pytest.raises(RuntimeError, match="tail-layer compute failed"):
                runner(hidden, hidden, padding=mask if with_padding else None)
        else:
            output = runner(hidden, hidden, padding=mask if with_padding else None)
            expected = hidden + 1
            if with_padding:
                expected = expected.masked_fill(mask[:, None], 0)
            torch.testing.assert_close(output, expected)
        assert get_forward_context() is original
        assert original.dp_metadata is metadata
        assert metadata.local_sizes is None
        assert metadata.num_tokens_across_dp_cpu.tolist() == list(counts)


@pytest.mark.cap89
def test_mega_moe_checkpoint_loader_matches_library_transform(monkeypatch):
    from types import SimpleNamespace

    import torch
    from deep_gemm.mega import transform_weights_for_mega_moe

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        MegaMoEActivation,
    )

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts,
    )

    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp4xfp4")
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    e, h, i = 2, 2048, 128
    with torch.device("cuda"):
        w13 = torch.randint(0, 256, (e, 2 * i, h // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8)
        s13 = torch.randint(120, 130, (e, 2 * i, h // 32), dtype=torch.uint8)
        s2 = torch.randint(120, 130, (e, h, i // 32), dtype=torch.uint8)
        expected = transform_weights_for_mega_moe((w13, s13), (w2, s2))
        layer = PPUDeepGemmMegaMoEExperts(
            config,
            num_experts=e,
            num_local_experts=e,
            experts_start_idx=0,
            top_k=2,
            hidden_size=h,
            intermediate_size=i,
            activation=MegaMoEActivation("swiglu"),
            weight_format=MEGA_MOE_MXFP4,
        )
        for expert in range(e):
            for shard, start in (("w1", 0), ("w3", i)):
                layer._load_weight(
                    layer.w13_weight[expert],
                    w13[expert, start : start + i],
                    shard,
                    False,
                )
                layer._load_weight(
                    layer.w13_weight_scale[expert],
                    s13[expert, start : start + i],
                    shard,
                    True,
                )
            layer._load_weight(layer.w2_weight[expert], w2[expert], "w2", False)
            layer._load_weight(layer.w2_weight_scale[expert], s2[expert], "w2", True)
        for actual_pair, expected_pair in zip(
            (layer.l1_weights, layer.l2_weights), expected, strict=True
        ):
            for actual, reference in zip(actual_pair, expected_pair, strict=True):
                assert actual.shape == reference.shape
                assert actual.stride() == reference.stride()
                assert torch.equal(
                    actual.contiguous().view(torch.uint8),
                    reference.contiguous().view(torch.uint8),
                )


@pytest.mark.cap89
def test_mega_moe_main_loader_and_eplb_views(monkeypatch):
    from types import SimpleNamespace

    import torch

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        DeepGemmMegaMoEExperts,
        MegaMoEActivation,
    )
    from vllm.models.deepseek_v4.nvidia import model

    from vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe import (
        PPUDeepGemmMegaMoEExperts,
    )

    assert model.DeepGemmMegaMoEExperts is DeepGemmMegaMoEExperts
    assert DeepGemmMegaMoEExperts is PPUDeepGemmMegaMoEExperts
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    h, i = 2048, 128
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp4xfp4")
    monkeypatch.setattr(
        PPUDeepGemmMegaMoEExperts, "_check_runtime_supported", lambda self: None
    )
    with torch.device("cpu"):
        layer = PPUDeepGemmMegaMoEExperts(
            config,
            num_experts=6,
            num_local_experts=3,
            experts_start_idx=3,
            num_logical_experts=2,
            top_k=2,
            hidden_size=h,
            intermediate_size=i,
            activation=MegaMoEActivation("swiglu", clamp=7.0),
            weight_format=MEGA_MOE_MXFP4,
            prefix="model.layers.0.ffn.experts",
        )
        w1 = torch.randint(0, 256, (i, h // 2), dtype=torch.uint8)
        w3 = torch.randint(0, 256, (i, h // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 256, (h, i // 2), dtype=torch.uint8)
        s1 = torch.randint(120, 130, (i, h // 32), dtype=torch.uint8)
        s3 = torch.randint(120, 130, (i, h // 32), dtype=torch.uint8)
        s2 = torch.randint(120, 130, (h, i // 32), dtype=torch.uint8)
    expected_w13 = torch.stack((w1, w3), dim=1).reshape(2 * i, h // 2)
    expected_s13 = torch.stack((s1, s3), dim=1).reshape(2 * i, h // 32)
    for shard, weight, scale in (("w1", w1, s1), ("w3", w3, s3), ("w2", w2, s2)):
        name = "w2" if shard == "w2" else "w13"
        for suffix, source in (("weight", weight), ("weight_scale", scale)):
            param_name = f"{name}_{suffix}"
            assert layer.weight_loader(
                getattr(layer, param_name), source, param_name, shard, 1, True
            )
    for slot in (0, 2):
        torch.testing.assert_close(layer.w13_weight[slot], expected_w13)
        actual_s13 = layer.w13_weight_scale[slot].contiguous().view(torch.uint8)
        torch.testing.assert_close(actual_s13, expected_s13)
        torch.testing.assert_close(layer.w2_weight[slot], w2)
        torch.testing.assert_close(
            layer.w2_weight_scale[slot].contiguous().view(torch.uint8), s2
        )
    assert not layer.w13_weight[1].any()
    monkeypatch.setattr(layer, "_check_runtime_supported", lambda: None)
    pointers = [param.data_ptr() for param in layer.parameters()]
    views = layer.get_expert_weights()
    assert [param.data_ptr() for param in layer.parameters()] == pointers
    assert {view.data_ptr() for view in views} == set(pointers)
    assert all(view.shape[0] == 3 and view.is_contiguous() for view in views)
    assert not layer.has_fused_shared_experts
    assert layer.num_shared_experts == 0
    assert layer.weight_loader.supports_moe_loading
    assert all(
        param.weight_loader == layer.weight_loader for param in layer.parameters()
    )
    views[1].zero_()
    assert not layer.w13_weight_scale.contiguous().view(torch.uint8).any()


@pytest.mark.cap89
@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("channelwise", [False, True])
def test_mega_moe_main_forward_contract(monkeypatch, tokens, with_shared, channelwise):
    from types import SimpleNamespace

    import torch

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        MegaMoEActivation,
    )

    from vllm_sail.model_executor.layers.fused_moe.experts import (
        deep_gemm_mega_moe as mega_moe,
    )
    from vllm_sail.utils.deep_gemm_mega import MEGA_MOE_FP8_CHANNELWISE

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "fp4xfp4")
    monkeypatch.setattr(
        mega_moe.PPUDeepGemmMegaMoEExperts,
        "_check_runtime_supported",
        lambda self: None,
    )
    with torch.device("cpu"):
        layer = mega_moe.PPUDeepGemmMegaMoEExperts(
            config,
            num_experts=2,
            num_local_experts=2,
            experts_start_idx=0,
            top_k=2,
            hidden_size=512,
            intermediate_size=128,
            activation=MegaMoEActivation("swiglu", clamp=7.0),
            weight_format=MEGA_MOE_FP8_CHANNELWISE if channelwise else MEGA_MOE_MXFP4,
            fast_math=False,
        )
        hidden = torch.randn(tokens, 512, dtype=torch.bfloat16)
        ids = torch.zeros(tokens, 2, dtype=torch.int64)
        weights = torch.ones(tokens, 2, dtype=torch.float32)
        padding = torch.tensor([True, False, False])[:tokens]
        hidden[padding] = float("nan")
        weights[padding] = float("nan")
    calls = []
    buffer = SimpleNamespace(
        x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
    )

    def dispatch(
        x,
        selected_ids,
        selected_weights,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        num_tokens,
        *,
        mma_type,
        group_size=32,
    ):
        assert x is hidden
        assert buf_x is buffer.x
        assert buf_x_sf is buffer.x_sf
        assert buf_topk_idx is buffer.topk_idx
        assert buf_topk_weights is buffer.topk_weights
        assert num_tokens == tokens
        assert group_size == (0 if channelwise else 32)
        assert mma_type == ("fp8xfp8" if channelwise else "fp4xfp4")
        assert selected_weights is weights
        assert selected_ids.dtype == torch.int32 and selected_ids.is_contiguous()
        assert selected_weights.dtype == torch.float32
        assert (selected_ids[padding] == -1).all()
        assert (selected_ids[~padding] == 0).all()
        calls.append("dispatch")

    def kernel(output, l1, l2, actual_buffer, **kwargs):
        assert actual_buffer is buffer
        assert l1[0].data_ptr() == layer.w13_weight.data_ptr()
        assert l2[0].data_ptr() == layer.w2_weight.data_ptr()
        expected_kwargs = {
            "activation": "swiglu",
            "activation_clamp": 7.0,
            "fast_math": False,
        }
        if not channelwise:
            expected_kwargs["recipe"] = (1, 1, 32)
        assert kwargs == expected_kwargs
        output.fill_(2)
        output[padding] = 0
        calls.append("kernel")

    def shared(x):
        assert x is hidden
        calls.append("shared")
        return torch.ones_like(x)

    monkeypatch.setattr(layer, "get_symm_buffer", lambda: buffer)
    monkeypatch.setattr(mega_moe, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        mega_moe, "get_forward_context", lambda: SimpleNamespace(is_padding=padding)
    )
    monkeypatch.setattr(
        mega_moe,
        "mega_moe_api",
        lambda mode: SimpleNamespace(
            mega_moe_pre_dispatch=dispatch,
            fp4_fp4_mega_moe=kernel,
            fp8_fp8_mega_moe=kernel,
        ),
    )
    monkeypatch.setattr(layer, "_synchronize_first_launch", lambda: None)
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    output = layer(hidden, weights, ids, shared_experts=shared if with_shared else None)
    assert calls == ["dispatch", "kernel"] + (["shared"] if with_shared else [])
    assert output.shape == hidden.shape and output.dtype == torch.bfloat16
    assert (output[padding] == (1 if with_shared else 0)).all()
    assert (output[~padding] == (3 if with_shared else 2)).all()
    assert hidden[padding].isnan().all()


@pytest.mark.cap89
@pytest.mark.parametrize("tokens", [0, 16])
@pytest.mark.parametrize("mode", ["fp4xfp4", "fp8xfp4", "bf16xfp4"])
def test_mega_moe_single_rank_kernel_smoke(monkeypatch, tmp_path, tokens, mode):
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    import vllm_sail

    vllm_sail.register_out_of_tree()
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        MegaMoEActivation,
    )

    from vllm_sail.model_executor.layers.fused_moe.experts import (
        deep_gemm_mega_moe as mega_moe,
    )

    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", mode)
    torch.cuda.set_device(0)
    dist.init_process_group(
        "nccl", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    group = dist.group.WORLD
    monkeypatch.setattr(
        mega_moe, "get_ep_group", lambda: SimpleNamespace(device_group=group)
    )
    try:
        h, i = 2048, 128
        activation = (
            MegaMoEActivation("situ", alpha=4.0, beta=25.0)
            if mode == "bf16xfp4"
            else MegaMoEActivation("swiglu", clamp=7.0)
        )
        with torch.device("cuda"):
            hidden = torch.full((tokens, h), 0.125, dtype=torch.bfloat16)
            ids = torch.tensor([0, 1], dtype=torch.int64).expand(tokens, 2).contiguous()
            weights = torch.full((tokens, 2), 0.5, dtype=torch.float32)
            w13 = torch.full((i, h // 2), 0x22, dtype=torch.uint8)
            w2 = torch.full((h, i // 2), 0x22, dtype=torch.uint8)
            s13 = torch.full((i, h // 32), 0x78, dtype=torch.uint8)
            s2 = torch.full((h, i // 32), 0x78, dtype=torch.uint8)
            zero_w2 = torch.zeros_like(w2)

        def load(layer, expert, shard, suffix, source):
            bank = "w2" if shard == "w2" else "w13"
            name = f"{bank}_{suffix}"
            assert layer.weight_loader(
                getattr(layer, name), source, name, shard, expert, True
            )

        def run(w2_by_expert):
            """Load and process a fresh layer, then run one forward.

            Post-load processing replaces the raw checkpoint banks with the
            kernel layout in place, so each weight variant needs its own
            layer: a shard cannot be reloaded into a transformed bank.
            """
            with torch.device("cuda"):
                layer = mega_moe.PPUDeepGemmMegaMoEExperts(
                    SimpleNamespace(
                        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
                        compilation_config=SimpleNamespace(static_forward_context={}),
                    ),
                    num_experts=2,
                    num_local_experts=2,
                    experts_start_idx=0,
                    top_k=2,
                    hidden_size=h,
                    intermediate_size=i,
                    activation=activation,
                    weight_format=MEGA_MOE_MXFP4,
                )
            monkeypatch.setattr(
                layer, "_synchronize_first_launch", lambda: dist.barrier(group=group)
            )
            for expert, expert_w2 in enumerate(w2_by_expert):
                for shard, weight, scale in (
                    ("w1", w13, s13),
                    ("w3", w13, s13),
                    ("w2", expert_w2, s2),
                ):
                    load(layer, expert, shard, "weight", weight)
                    load(layer, expert, shard, "weight_scale", scale)
            layer.process_weights_after_loading()
            output = layer(hidden, weights, ids)
            torch.cuda.synchronize()
            return layer, output

        layer, output = run((w2, w2))
        assert layer.mma_type == mode
        assert output.shape == hidden.shape and output.dtype == torch.bfloat16
        assert torch.isfinite(output).all()
        if tokens:
            assert (output > 0).all()
            # Both experts start identical and each gets half the route weight,
            # so zeroing one down projection halves the result.
            _, half = run((w2, zero_w2))
            torch.testing.assert_close(half, output * 0.5, rtol=0.02, atol=0)
            _, zero = run((zero_w2, zero_w2))
            torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        cache = mega_moe.PPUDeepGemmMegaMoEExperts._symm_buffers
        for key, buffer in list(cache.items()):
            if key[0] == id(group):
                buffer.destroy()
                del cache[key]
        dist.destroy_process_group()
