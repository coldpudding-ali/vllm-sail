# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

_MASK = (1 << 32) - 1


def _philox(counter, key):
    x0, x1, x2, x3 = counter
    k0, k1 = key
    for _ in range(10):
        p0, p1 = 0xD2511F53 * x0, 0xCD9E8D57 * x2
        x0, x1, x2, x3 = (
            ((p1 >> 32) ^ x1 ^ k0) & _MASK,
            p1 & _MASK,
            ((p0 >> 32) ^ x3 ^ k1) & _MASK,
            p0 & _MASK,
        )
        k0, k1 = (k0 + 0x9E3779B9) & _MASK, (k1 + 0xBB67AE85) & _MASK
    return [x0, x1, x2, x3]


def _random4(seed, sequence, offset):
    assert offset % 4 == 0
    return _philox(
        [offset // 4 & _MASK, offset >> 34, sequence & _MASK, sequence >> 32],
        [seed & _MASK, seed >> 32],
    )


def _reference(rows, seed, offset, padding):
    result = []
    for token in range(rows):
        values = _random4(seed, 2 * token, offset) + _random4(
            seed, 2 * token + 1, offset
        )
        available, selected = list(range(352)), []
        for slot, value in enumerate(values):
            n, retry = len(available), 0
            while value < (1 << 32) % n:
                retry += 1
                sequence = (1 << 63) | (retry << 32) | (token * 8 + slot)
                value = _random4(seed, sequence, offset)[0]
            # Ordered deletion is independent of the native reverse-insertion algorithm.
            selected.append(available.pop(value % n))
        result.append([-1] * 8 if padding[token] else selected)
    return result


@pytest.mark.parametrize(
    "counter,key,expected",
    [
        ([0] * 4, [0] * 2, [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]),
        ([_MASK] * 4, [_MASK] * 2, [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD]),
    ],
)
def test_philox_integer_golden(counter, key, expected):
    assert _philox(counter, key) == expected


@pytest.fixture(scope="module")
def native():
    import torch

    import vllm_sail._C  # noqa: F401

    return torch, torch.ops._ppu_C.step5_uniform_random


def _buffers(torch, rows, dtype, device):
    return (
        torch.full((rows, 8), -99, dtype=dtype, device=device),
        torch.full((rows, 8), -99.0, dtype=torch.float32, device=device),
    )


def _check(torch, ids, weights, expected, padding):
    host_ids, host_weights = ids.cpu(), weights.cpu()
    assert torch.equal(
        host_ids, torch.tensor(expected, dtype=ids.dtype).reshape(ids.shape)
    )
    mask = torch.tensor(padding, dtype=torch.bool)
    assert torch.equal(host_weights, (~mask).float()[:, None].expand_as(host_weights))
    valid = host_ids[~mask].sort(dim=1).values
    assert bool(((valid >= 0) & (valid < 352)).all())
    assert bool((valid[:, 1:] != valid[:, :-1]).all())


@pytest.mark.ppu
@pytest.mark.cap89
class TestNative:
    @pytest.mark.parametrize(
        "dtype,rows,mask_kind,seed",
        [
            ("int32", 0, "none", 20261124),
            ("int64", 0, "all", 20261124),
            ("int32", 1, "none", 0),
            ("int64", 24, "mixed", (1 << 63) + 19),
            ("int32", 257, "mixed", 20261124),
            ("int64", 2048, "all", 20261124),
        ],
    )
    def test_integer_reference_padding_and_rng(
        self, native, dtype, rows, mask_kind, seed
    ):
        torch, op = native
        device = torch.device("cuda", torch.cuda.current_device())
        default = torch.cuda.default_generators[device.index]
        before_cpu, before_default = torch.get_rng_state(), default.get_state()
        generator = torch.Generator(device=device).manual_seed(seed)
        ids, weights = _buffers(torch, rows, getattr(torch, dtype), device)
        padding = [
            mask_kind == "all" or (mask_kind == "mixed" and t % 3 == 0)
            for t in range(rows)
        ]
        mask = (
            None
            if mask_kind == "none"
            else torch.tensor(padding, dtype=torch.bool, device=device)
        )
        for offset in (0, 1 << 34):
            generator.set_offset(offset)
            before = generator.get_state()
            assert op(ids, weights, generator, mask) is None
            _check(
                torch, ids, weights, _reference(rows, seed, offset, padding), padding
            )
            assert generator.get_offset() == offset + (4 if rows else 0)
            if not rows:
                assert torch.equal(generator.get_state(), before)
        assert torch.equal(default.get_state(), before_default)
        assert torch.equal(torch.get_rng_state(), before_cpu)

    @pytest.mark.parametrize("dtype", ["int32", "int64"])
    def test_alternating_graphs_match_eager(self, native, dtype):
        torch, op = native
        device = torch.device("cuda", torch.cuda.current_device())
        default = torch.cuda.default_generators[device.index]
        before_default, before_cpu = default.get_state(), torch.get_rng_state()
        generator = torch.Generator(device=device).manual_seed(300)
        eager = torch.Generator(device=device)
        dtype = getattr(torch, dtype)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            op(*_buffers(torch, 24, dtype, device), generator)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        empty_ids, empty_weights = _buffers(torch, 0, dtype, device)
        handles = []
        for rows, all_padding, count in [(24, False, 2), (96, True, 1)]:
            padding = [all_padding or t % 5 == 0 for t in range(rows)]
            mask = torch.tensor(padding, dtype=torch.bool, device=device)
            outputs = [_buffers(torch, rows, dtype, device) for _ in range(count)]
            graph = torch.cuda.CUDAGraph()
            graph.register_generator_state(generator)
            with torch.cuda.graph(graph, stream=stream):
                op(empty_ids, empty_weights, generator)
                for ids, weights in outputs:
                    op(ids, weights, generator, mask)
            handles.append((graph, outputs, mask, padding))
        torch.cuda.synchronize(device)
        eager.set_state(generator.get_state())
        previous = {}
        for turn in range(6):
            index = turn % len(handles)
            graph, outputs, mask, padding = handles[index]
            graph.replay()
            current = []
            for ids, weights in outputs:
                offset = eager.get_offset()
                eager_ids, eager_weights = _buffers(torch, ids.shape[0], dtype, device)
                op(eager_ids, eager_weights, eager, mask)
                assert torch.equal(ids, eager_ids) and torch.equal(
                    weights, eager_weights
                )
                _check(
                    torch,
                    ids,
                    weights,
                    _reference(ids.shape[0], 300, offset, padding),
                    padding,
                )
                current.append(ids.cpu().clone())
            if index in previous and not all(padding):
                assert any(
                    not torch.equal(a, b)
                    for a, b in zip(current, previous[index], strict=True)
                )
            previous[index] = current
            assert torch.equal(generator.get_state(), eager.get_state())
        assert torch.equal(default.get_state(), before_default)
        assert torch.equal(torch.get_rng_state(), before_cpu)

    @pytest.mark.parametrize(
        "invalid",
        [
            "ids_dtype",
            "ids_shape",
            "ids_stride",
            "weights_dtype",
            "weights_shape",
            "weights_stride",
            "weights_device",
            "padding_dtype",
            "padding_shape",
            "padding_stride",
            "padding_device",
            "generator_none",
            "generator_cpu",
        ],
    )
    def test_invalid_inputs_do_not_advance_generator(self, native, invalid):
        torch, op = native
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(19)
        ids, weights = _buffers(torch, 24, torch.int64, device)
        padding, argument = None, generator
        if invalid == "ids_dtype":
            ids = ids.float()
        elif invalid == "ids_shape":
            ids, weights = ids[:, :7].contiguous(), weights[:, :7].contiguous()
        elif invalid == "ids_stride":
            ids = torch.empty((24, 16), device=device, dtype=ids.dtype)[:, ::2]
        elif invalid == "weights_dtype":
            weights = weights.half()
        elif invalid == "weights_shape":
            weights = weights[:1]
        elif invalid == "weights_stride":
            weights = torch.empty((24, 16), device=device)[:, ::2]
        elif invalid == "weights_device":
            weights = weights.cpu()
        elif invalid.startswith("padding_"):
            padding = torch.zeros(24, dtype=torch.bool, device=device)
            if invalid == "padding_dtype":
                padding = padding.int()
            elif invalid == "padding_shape":
                padding = padding[:, None]
            elif invalid == "padding_stride":
                padding = torch.zeros(48, dtype=torch.bool, device=device)[::2]
            else:
                padding = padding.cpu()
        elif invalid == "generator_none":
            argument = None
        else:
            argument = torch.Generator(device="cpu")
        before = generator.get_state()
        with pytest.raises(RuntimeError):
            op(ids, weights, argument, padding)
        assert torch.equal(generator.get_state(), before)


@contextmanager
def _simulation_group(store):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{store}",
            backend="gloo",
        )
        initialize_model_parallel(1, 1, backend="gloo")
    try:
        yield
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.ppu
@pytest.mark.cap89
@pytest.mark.parametrize("strategy", ["uniform_random", "fused_uniform_random"])
def test_stock_core_simulation_replays_serving_graph(tmp_path, strategy):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_stock_graphs']()",
            str(Path(__file__).resolve()),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "VLLM_PLUGINS": "ppu",
            "VLLM_MOE_ROUTING_SIMULATION_STRATEGY": strategy,
        },
        check=True,
        timeout=300,
    )


def _check_stock_graphs():
    import torch
    from transformers import LlamaConfig
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    assert current_platform.is_ppu()
    load_general_plugins()
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.distributed import graph_capture
    from vllm.forward_context import BatchDescriptor, set_forward_context
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.router import (
        routing_simulator_router as core,
    )
    from vllm.utils.torch_utils import set_random_seed

    from vllm_sail import _custom_ops
    from vllm_sail.registry import simulated_router

    assert not hasattr(core, "get_uniform_routing_generator")
    strategy = os.environ["VLLM_MOE_ROUTING_SIMULATION_STRATEGY"]
    assert (
        type(core.RoutingSimulator.get_strategy(strategy)).__module__
        == simulated_router.__name__
    )
    torch.cuda.set_device(0)
    with _simulation_group(Path.cwd() / "graph-store"):
        device = torch.device("cuda:0")
        hidden, logits = (
            torch.zeros((24, 16), device=device),
            torch.zeros((24, 352), device=device),
        )
        ids = torch.empty((24, 8), dtype=torch.int64, device=device)
        weights = torch.empty((24, 8), device=device)
        router = core.RoutingSimulatorRouter(8, 352, RoutingMethodType.RenormalizeNaive)

        def forward():
            actual_weights, actual_ids = router.select_experts(
                hidden, logits, torch.int64
            )
            ids.copy_(actual_ids)
            weights.copy_(actual_weights)
            return weights, ids

        model_path = Path.cwd() / "graph-config"
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            vocab_size=64,
        ).save_pretrained(model_path)
        config = VllmConfig(
            model_config=ModelConfig(
                model=str(model_path), dtype="bfloat16", seed=9000
            ),
            compilation_config=CompilationConfig(
                cudagraph_mode=CUDAGraphMode.FULL,
                cudagraph_capture_sizes=[24],
                max_cudagraph_capture_size=24,
            ),
            scheduler_config=SchedulerConfig.default_factory(max_num_seqs=24),
        )
        simulated_router.initialize_worker_routing(config, device)
        generator = simulated_router.get_uniform_routing_generator(device)
        cpu_before, device_before = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device),
        )
        forward()
        wrapper = CUDAGraphWrapper(forward, config, CUDAGraphMode.FULL)

        def replay():
            with set_forward_context(
                None,
                config,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                batch_descriptor=BatchDescriptor(num_tokens=24),
            ):
                wrapper()

        with graph_capture(device):
            replay()
        assert len(wrapper.concrete_cudagraph_entries) == 1
        assert torch.equal(torch.get_rng_state(), cpu_before)
        assert torch.equal(torch.cuda.get_rng_state(device), device_before)
        set_random_seed(config.model_config.seed, data_parallel_index=1)
        assert simulated_router.get_uniform_routing_generator(device) is generator
        cpu_before, device_before = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device),
        )
        reference = torch.Generator(device=device)
        reference.set_state(generator.get_state())
        expected_ids, expected_weights = torch.empty_like(ids), torch.ones_like(weights)
        previous = ids.clone()
        for _ in range(4):
            replay()
            if strategy == "uniform_random":
                scores = torch.rand((24, 352), device=device, generator=reference)
                expected_ids = scores.topk(8, dim=-1, sorted=False).indices
            else:
                _custom_ops.step5_uniform_random(
                    expected_ids, expected_weights, reference
                )
            assert torch.equal(ids, expected_ids) and torch.equal(
                weights, expected_weights
            )
            assert not torch.equal(ids, previous)
            previous.copy_(ids)
            assert torch.equal(generator.get_state(), reference.get_state())
        assert torch.equal(torch.get_rng_state(), cpu_before)
        assert torch.equal(torch.cuda.get_rng_state(device), device_before)
