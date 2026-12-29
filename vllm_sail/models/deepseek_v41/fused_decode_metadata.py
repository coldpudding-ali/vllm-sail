# SPDX-License-Identifier: Apache-2.0
"""Forward-local reuse of the fused FlashMLA split-KV schedule.

The schedule depends on row lengths, not KV contents or attention weights.
Compressed lengths are produced from the shared TopK buffer; its producer
layer is part of the key because later indexers overwrite that buffer.
"""

from __future__ import annotations


def fp4_direct_requested(kwargs):
    """Validate the FP4 profile and identify its H64 complete-query geometry.

    Only shape metadata is read here. Native dispatch checks the device, page
    layout and address ranges; decode_fp4_direct verifies its actual selection.
    Keep dynamic lengths intact, including zero-length and padded rows.
    """
    extra = kwargs.get("extra_k_cache")
    if extra is None:
        return False
    if extra.shape[-1] != 288 or kwargs["k_cache"].shape[-1] != 528:
        raise ValueError(
            "FP4 direct requires 528B SWA and 288B compressed KV; check --kv-cache-dtype"
        )
    if kwargs["num_per_channels"] != 4096:
        raise ValueError("FP4 direct profile requires per-token output scales")
    q = kwargs["q"]
    return (
        not kwargs["enable_q_norm"]
        and q.shape[1] == 64
        and 39 <= q.shape[0] <= 65535
        and kwargs["indices_in_kvcache"].shape[-1] == 128
        and kwargs["extra_indices_in_kvcache"].shape[-1] == 512
    )


def decode_fp4_direct(api, **kwargs):
    """Use the native FP4 direct path without building a Python schedule cache."""
    if getattr(api, "DECODE_METADATA_ABI", None) != 1:
        raise RuntimeError("FP4 direct verification requires FlashMLA metadata ABI 1")
    outputs, metadata = api.decode(**kwargs, return_metadata=True)
    if metadata is not None:
        raise RuntimeError(
            "FP4 direct profile selected split-KV: check M890 device/SM count, "
            "power-of-two pages, cache strides, alignment and address ranges"
        )
    return outputs


def tensor_key(tensor):
    """Describe a live tensor view without reading device data or synchronizing."""
    if tensor is None:
        return None
    return (
        tensor.device,
        tensor.dtype,
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


class DecodeMetadataCache:
    """A cache owned by one ForwardContext, additionally scoped to a graph.

    The native context includes device, stream and CUDA capture ID. A schedule
    created during eager warmup must never replace a node in a captured graph,
    and one piecewise graph must not borrow another graph's output buffers.
    Repeated layer visits invalidate all entries, covering callers that reuse a
    ForwardContext for several complete forwards or speculative steps.
    """

    def __init__(self):
        self.context = None
        self.visited = set()
        self.entries = {}

    def begin_layer(self, owner, context):
        if self.context != context or owner in self.visited:
            self.entries.clear()
            self.visited.clear()
            self.context = context
        self.visited.add(owner)


def decode_with_cached_metadata(api, forward_context, owner, source_key, **kwargs):
    """Reuse schedules only when their geometry and length producers match.

    Old FlashMLA wheels retain their existing decode behavior. The companion
    FlashMLA patch supplies DECODE_METADATA_ABI=1 and returns schedule buffers
    without changing the attention calculation or its kernel selection.
    """
    if getattr(api, "DECODE_METADATA_ABI", None) != 1:
        return api.decode(**kwargs)

    context = tuple(api.metadata_context(kwargs["q"]))
    cache = forward_context.additional_kwargs.get("sail_fused_decode_metadata")
    if cache is None:
        cache = DecodeMetadataCache()
        forward_context.additional_kwargs["sail_fused_decode_metadata"] = cache
    cache.begin_layer(owner, context)
    extra_indices = kwargs.get("extra_indices_in_kvcache")
    key = (
        tuple(kwargs["q"].shape),
        kwargs["indices_in_kvcache"].shape[-1],
        0 if extra_indices is None else extra_indices.shape[-1],
        tensor_key(kwargs.get("topk_length")),
        kwargs.get("extra_topk_length") is None,
        source_key,
    )
    outputs, metadata = api.decode(
        **kwargs, metadata=cache.entries.get(key), return_metadata=True
    )
    # Complete-query kernels need no schedule and return None. Never pretend
    # that such a call produced a schedule for a later split-KV invocation.
    if metadata is not None:
        cache.entries[key] = metadata
    return outputs
