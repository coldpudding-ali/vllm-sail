# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 stable topk."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def test_decode_stable_selector_matches_reference_after_graph_replay():
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    torch.manual_seed(165)
    scores = torch.randn(8, 32768, device="cuda")
    scores[1].mul_(4).round_()
    scores[2].fill_(0.0)
    scores[2, ::2] = -0.0
    scores[3, ::19] = float("nan")
    scores[4, ::13] = float("inf")
    current = torch.tensor(
        [8199, 8704, 9216, 8192, 8192, 32, 4095, 9217], device="cuda"
    )
    select_regions(scores, current, 512, sort=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = select_regions(scores, current, 512, sort=False)

    for _ in range(2):
        expected = select_regions(scores, current, 512, sort=True)
        graph.replay()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        current.add_(1)
