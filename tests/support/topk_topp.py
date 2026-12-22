# SPDX-License-Identifier: Apache-2.0
"""Shared real-device sampler setup for the regression and kernel benchmark."""

import importlib.util
import sys
from functools import partial


def load_sampler_pair():
    """Return untouched upstream and the canonical module with SAIL installed.

    Call in a fresh process before the sampler has been compiled or warmed up.
    The patch must be installed before Triton first computes the filter JIT key.
    """
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.sample import topk_topp_triton as installed

    import vllm_sail
    from vllm_sail.patch.utils import original_of

    is_ppu = getattr(current_platform, "is_ppu", None)
    if (
        not callable(is_ppu)
        or not is_ppu()
        or current_platform.get_device_capability() != (8, 9)
    ):
        raise RuntimeError("The sparse sampler A/B requires a Zhenwu M890 PPU")

    # Reload the exact installed vLLM source under a distinct module name. The
    # module gets its own Triton objects, workspace, sync and capacity caches.
    name = "_sail_test_stock_topk_topp_triton"
    spec = importlib.util.spec_from_file_location(name, installed.__file__)
    stock = importlib.util.module_from_spec(spec)
    sys.modules[name] = stock
    spec.loader.exec_module(stock)

    # Use the real plugin lifecycle, before asking Triton for compiled keys.
    vllm_sail.register_out_of_tree()
    from vllm_sail.patch.performance import topk_topp_sparse_histogram

    replacement = installed._histogram
    if replacement is not topk_topp_sparse_histogram._histogram:
        raise RuntimeError("The canonical vLLM sampler did not install the SAIL patch")
    target = f"{installed.__name__}._histogram"
    if original_of(replacement, target) is replacement:
        raise RuntimeError(
            "The SAIL registry did not record a distinct original kernel"
        )
    # Distinct dependency keys do not rule out stale compiled kernels in
    # memory. Install above before any filter JIT key calculation or warmup.
    if (
        stock._filter_kernel.fn.__globals__["_histogram"] is not stock._histogram
        or installed._filter_kernel.fn.__globals__["_histogram"] is not replacement
        or stock._filter_kernel.cache_key == installed._filter_kernel.cache_key
    ):
        raise RuntimeError("Stock and SAIL do not resolve to independent sampler JITs")
    return stock, installed


def prepare_filter(torch, module, logits, p):
    """Run levels and return the exact cooperative filter launch for pure top-p."""
    rows, vocab = logits.shape
    empty_k = torch.empty(0, dtype=torch.int32, device=logits.device)
    workspace = module.buffers(logits.device, rows, vocab)
    levels, filt = module.kernel_args(
        logits, empty_k, p, False, True, workspace, module.num_sms(logits.device)
    )
    module._levels_kernel[(rows, levels["splits"])](**levels, **module.LEVELS_OPTS)
    key = (logits.device, filt["SUPERGROUPS_P2"])
    programs = min(module.capacity(key, filt), rows * levels["splits"])
    return partial(module._filter_kernel[(programs,)], **filt, **module.FILTER_OPTS)


def capture_sampler(torch, module, logits, p, *, filter_only=False):
    """Return a graph and its static inputs. Keep the module's buffers alive.

    Before each filter-only replay, restore the inputs and run prepare_filter()
    outside the graph to refresh levels for those inputs.
    """
    static_logits = torch.empty_like(logits)
    static_p = torch.empty_like(p)
    side = torch.cuda.Stream(device=logits.device)
    side.wait_stream(torch.cuda.current_stream(logits.device))
    with torch.cuda.stream(side):
        static_p.copy_(p)
        static_logits.copy_(logits)
        if filter_only:
            launch = prepare_filter(torch, module, static_logits, static_p)
        else:
            launch = partial(
                module.apply_top_k_top_p_triton, static_logits, None, static_p
            )
        launch()
        static_logits.copy_(logits)
        if filter_only:
            launch = prepare_filter(torch, module, static_logits, static_p)
    side.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        launch()
    return graph, static_logits, static_p
