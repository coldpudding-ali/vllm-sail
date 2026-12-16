# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-split Step5 SWA for the PPU M890 MTP verify shape.

The online softmax and gated epilogue follow upstream Step5 SWA decode.
"""

from vllm.models.step5.nvidia.ops.swa_decode import _gate
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["scale"])
def _swa_decode_mtp(
    Q,
    K,
    V,
    Table,
    Lengths,
    Gate,
    Out,
    scale,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_PAGE: tl.constexpr,
    K_TOKEN: tl.constexpr,
    V_PAGE: tl.constexpr,
    V_TOKEN: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    LENGTH_ROW: tl.constexpr,
    GATE_ROW: tl.constexpr,
    GATE_HEAD: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
):
    token = tl.program_id(0)
    request = token // 4
    end = tl.load(Lengths + request * LENGTH_ROW) - 3 + token % 4
    start = tl.maximum(end - 512, 0)
    head = tl.arange(0, 16)
    d = tl.arange(0, 64)
    q = Q + token.to(tl.int64) * Q_ROW + head[:, None] * Q_HEAD + d[None, :]
    q0 = tl.load(q)
    q1 = tl.load(q + 64)
    q2 = tl.load(q + 128)

    maximum = tl.full((16,), -float("inf"), tl.float32)
    total = tl.zeros((16,), tl.float32)
    acc0 = tl.zeros((16, 64), tl.float32)
    acc1 = tl.zeros((16, 64), tl.float32)
    acc2 = tl.zeros((16, 64), tl.float32)
    scale2 = scale * 1.4426950408889634
    # Three 64-wide MMA tiles keep the 256-token working set manageable.
    for tile in tl.range(0, 2, num_stages=1):
        position = start + tile * 256 + tl.arange(0, 256)
        live = position < end
        page = tl.load(Table + request * TABLE_ROW + position // 64, live, other=0).to(
            tl.int64
        )
        slot = position % 64
        k = K + (page * K_PAGE + slot * K_TOKEN)[:, None] + d[None, :]
        k0 = tl.load(k, live[:, None], other=0)
        k1 = tl.load(k + 64, live[:, None], other=0)
        k2 = tl.load(k + 128, live[:, None], other=0)
        score = tl.dot(q1, tl.trans(k1), acc=tl.dot(q0, tl.trans(k0)))
        score += tl.dot(q2, tl.trans(k2))
        score = tl.where(live[None, :], score * scale2, -float("inf"))
        updated = tl.maximum(maximum, tl.max(score, 1))
        pivot = tl.where(updated == -float("inf"), 0.0, updated)
        alpha = tl.exp2(maximum - pivot)
        weights = tl.exp2(score - pivot[:, None])
        total = total * alpha + tl.sum(weights, 1)

        v = V + (page * V_PAGE + slot * V_TOKEN)[:, None] + d[None, :]
        v0 = tl.load(v, live[:, None], other=0)
        v1 = tl.load(v + 64, live[:, None], other=0)
        v2 = tl.load(v + 128, live[:, None], other=0)
        probs = weights.to(v0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(probs, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(probs, v1)
        acc2 = acc2 * alpha[:, None] + tl.dot(probs, v2)
        maximum = updated

    inverse = tl.where(total > 0, 1.0 / tl.maximum(total, 1e-30), 0.0)
    sigmoid = _gate(Gate, token, head, True, True, GATE_ROW, GATE_HEAD)
    out = Out + token.to(tl.int64) * OUT_ROW + head[:, None] * OUT_HEAD + d[None, :]
    dtype = Out.dtype.element_ty
    a0 = (acc0 * inverse[:, None]).to(dtype).to(tl.float32)
    a1 = (acc1 * inverse[:, None]).to(dtype).to(tl.float32)
    a2 = (acc2 * inverse[:, None]).to(dtype).to(tl.float32)
    tl.store(out, a0 * sigmoid[:, None])
    tl.store(out + 64, a1 * sigmoid[:, None])
    tl.store(out + 128, a2 * sigmoid[:, None])


def run_mtp_swa(query, key, value, table, lengths, gate, out, scale):
    _swa_decode_mtp[(query.shape[0],)](
        query,
        key,
        value,
        table,
        lengths,
        gate,
        out,
        scale,
        *query.stride()[:2],
        *key.stride()[:2],
        *value.stride()[:2],
        table.stride(0),
        lengths.stride(0),
        *gate.stride(),
        *out.stride()[:2],
        num_warps=4,
    )
