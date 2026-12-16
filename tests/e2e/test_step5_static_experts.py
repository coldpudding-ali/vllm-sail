# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_sail.models.step5.expert_layout import (
    build_ep64_layout,
    build_replica_table,
    remap_topk_ids,
)

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rank,first_copy", [(0, 0), (4, 192), (63, 0)])
def test_remap_preserves_logical_experts_and_padding(dtype, rank, first_copy):
    layout = build_ep64_layout()
    table = torch.tensor(build_replica_table(layout))
    ids = torch.tensor([[0, 31, 32, 351, -1]] * 2, dtype=dtype)
    mapped = remap_topk_ids(ids, table, rank)
    assert mapped[:, 0].tolist() == [first_copy, 192 - first_copy]
    assert mapped[:, 2:].tolist() == [[1, 383, -1]] * 2
    assert mapped.dtype == dtype
    assert ids.tolist() == [[0, 31, 32, 351, -1]] * 2
    for row in mapped.tolist():
        assert [layout[x] if x >= 0 else -1 for x in row] == [0, 31, 32, 351, -1]
    assert remap_topk_ids(ids[:0], table, rank).shape == (0, 5)


@pytest.mark.ppu
@pytest.mark.cap89
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [1, 257])
def test_ppu_remap_matches_torch_without_intermediate_aten_ops(dtype, rows):
    from torch.utils._python_dispatch import TorchDispatchMode
    from vllm.platforms import current_platform

    assert current_platform.is_ppu()
    table = torch.tensor(build_replica_table(build_ep64_layout()))
    ids = (torch.arange(rows * 8, dtype=dtype).remainder(360) - 8).reshape(rows, 8)
    expected = remap_topk_ids(ids, table, 4)
    device_table = torch.cat((table[:1], table)).to("cuda")[1:]
    device_ids = (
        torch.cat((ids.new_zeros(1), ids.flatten())).to("cuda")[1:].view_as(ids)
    )
    intermediate_ops = []

    class RecordIntermediates(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func not in (
                torch.ops.aten.empty_like.default,
                torch.ops.aten.empty.memory_format,
            ):
                intermediate_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    with RecordIntermediates():
        actual = remap_topk_ids(device_ids, device_table, 4)
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(device_ids.cpu(), ids)
    assert not intermediate_ops
    torch.testing.assert_close(
        remap_topk_ids(device_ids[:, ::2], device_table, 4).cpu(), expected[:, ::2]
    )
    empty_ids = device_ids[:0]
    with RecordIntermediates():
        empty = remap_topk_ids(empty_ids, device_table, 4)
    assert empty.shape == (0, 8) and empty.dtype == dtype
    assert not intermediate_ops


@pytest.mark.ppu
@pytest.mark.cap89
def test_ppu_remap_replay_reads_new_ids_and_masks_out_of_range():
    from vllm.platforms import current_platform

    assert current_platform.is_ppu()
    table = torch.tensor(build_replica_table(build_ep64_layout()), device="cuda")
    ids = torch.zeros((1, 8), dtype=torch.int64, device="cuda")
    remap_topk_ids(ids, table, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = remap_topk_ids(ids, table, 4)
    ids.copy_(torch.tensor([[0, 31, 32, 351, -7, 352, 383, 2**32 + 1]]))
    graph.replay()
    assert actual.tolist() == [[192, 378, 1, 383, -1, -1, -1, -1]]
