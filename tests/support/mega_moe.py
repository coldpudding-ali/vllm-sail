# SPDX-License-Identifier: Apache-2.0
"""CPU-only quantization configs for MegaMoE tests."""

from types import SimpleNamespace


def channelwise_quant_config(quant_type="float"):
    spec = dict(
        type=quant_type,
        num_bits=8,
        symmetric=True,
        block_structure=None,
        group_size=None,
    )
    return SimpleNamespace(
        get_name=lambda: "compressed-tensors",
        ignore=[],
        target_scheme_map={
            "Linear": {
                "weights": SimpleNamespace(**spec, strategy="channel", dynamic=False),
                "input_activations": SimpleNamespace(
                    **spec, strategy="token", dynamic=True
                ),
            }
        },
    )
