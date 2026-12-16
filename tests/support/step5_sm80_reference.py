# SPDX-License-Identifier: Apache-2.0
"""FP32 oracle and CUDA graph helpers for the Zhenwu 810E SM80 DSA kernels."""

import torch


def reference(q, kv, ids, table, positions, scale, owners, active, gate, qlen):
    """Dense FP32 paged attention over the selected 8-token regions.

    Rows sharing one owner (prefill) or ``qlen`` consecutive rows per request
    (decode) read the same block table row. Selection slots at or before the
    causal boundary are ignored; ``owners`` selects are sorted and deduplicated
    while decode keeps the selection order.
    """
    offsets = torch.arange(8, device=q.device)
    gold = torch.empty_like(q, dtype=torch.float32)
    g = kv.size(1)
    for a in range(0, len(q), 8):
        rows = torch.arange(a, min(a + 8, len(q)), device=q.device)
        sel = ids[rows]
        pos = positions[rows]
        slots = torch.arange(sel.size(1), device=q.device)
        sel = sel.masked_fill(
            slots[None, :] < sel.size(1) - (pos[:, None] // 8 + 1), -1
        )
        if owners is not None:
            sel = sel.sort(dim=1).values
        valid = sel >= 0
        if owners is not None:
            valid[:, 1:] &= sel[:, 1:] != sel[:, :-1]
        tok = (sel.clamp_min(0)[:, :, None] * 8 + offsets).flatten(1)
        owner = owners[rows] if owners is not None else rows // (g * qlen)
        pages = table[
            owner[:, None], (tok // kv.size(2)).clamp(max=table.size(1) - 1)
        ].long()
        keep = (
            valid.repeat_interleave(8, 1)
            & (tok <= pos[:, None])
            & (tok // kv.size(2) < table.size(1))
        )
        keep &= (pages >= 0) & (pages < len(kv))
        data = kv[
            pages.clamp(0, len(kv) - 1), (rows % g)[:, None], tok % kv.size(2)
        ].float()
        data.masked_fill_(~keep[:, :, None], 0.0)
        logits = torch.bmm(q[rows].float(), data[:, :, :192].transpose(1, 2)) * scale
        ans = torch.bmm(
            logits.masked_fill(~keep[:, None, :], -torch.inf).softmax(-1).nan_to_num(),
            data[:, :, 192:],
        )
        if gate is not None:
            heads = (rows % g)[:, None] * q.size(1) + torch.arange(
                q.size(1), device=q.device
            )
            ans = (
                ans.to(q.dtype).float()
                * gate[(rows // g)[:, None], heads]
                .float()
                .sigmoid()
                .to(q.dtype)
                .float()[:, :, None]
            )
        if active is not None:
            ans.masked_fill_(~active[rows, None, None], 0.0)
        gold[rows] = ans
    return gold


def capture(funcs):
    """Warm up, capture ``funcs`` in one CUDA graph and keep them alive on it."""
    for f in funcs:
        f()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for f in funcs:
            f()
    graph.step5_functions = funcs
    return graph
