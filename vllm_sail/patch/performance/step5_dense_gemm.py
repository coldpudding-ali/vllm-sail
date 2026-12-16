# SPDX-License-Identifier: Apache-2.0
"""Opt-in TP weight construction for sequence-parallel Step5 dense FFNs."""

from vllm_sail import envs

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.platforms import current_platform

    if not current_platform.is_ppu():
        return

    import functools
    import inspect

    from vllm.models.step5.nvidia import model

    from vllm_sail.patch.utils import patch

    original = model.Step5MLP.__init__
    signature = inspect.signature(original)

    @patch(
        model.__name__,
        "Step5MLP.__init__",
        reason="Construct TP dense FFN weights while retaining Step5 SP AG/RS.",
        remove_when="Step5MLP exposes independent dense and shared SP weight layouts.",
    )
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        if not current_platform.is_ppu() or not envs.VLLM_SAIL_STEP5_TP_DENSE_FFN:
            return original(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        tp_size = model.get_tensor_model_parallel_world_size()
        if not (
            values["prefix"].endswith(".mlp")
            and values["sequence_parallel"]
            and values["can_shard_sequence_parallel"]
            and tp_size > 1
            and values["hidden_size"] % tp_size == 0
            and values["intermediate_size"] % tp_size == 0
        ):
            return original(self, *args, **kwargs)
        values["sequence_parallel"] = False
        values["reduce_results"] = False
        original(*bound.args, **bound.kwargs)
        self.shard_sequence_parallel = True

    _installed = True
