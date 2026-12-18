# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# Copied bodies resolve globals in their upstream module through bind_body.
"""Fixed ``input_len`` tiling for the ShareGPT benchmark dataset.

When ``input_len`` is set, each ShareGPT prompt is tiled (repeated or
truncated) with real corpus text to exactly ``input_len`` tokens, matching
sglang's ``--dataset-name random --dataset-path ShareGPT`` fixed-length
behaviour. When unset, prompts keep their original lengths.

The fixed length is a contract, not a target: a prompt whose decode -> re-encode
round trip cannot reach ``input_len`` (e.g. a BPE merge folding a run of
characters into fewer tokens) is skipped instead of shipped short, and sampling
fails loudly when no prompt survives.

The patch keeps upstream's ``get_samples`` dataset mapping untouched: its
wrapper passes the fixed length to ``ShareGPTDataset.sample`` through a
temporary class attribute, and reads ``--sharegpt-input-len`` (falling back to
``--input-len``). The option is registered on both ``bench serve``'s dataset
parser and ``bench throughput``'s own parser, so upstream ``serve.py`` and
``throughput.py`` stay unmodified.
"""

from __future__ import annotations

import functools
import importlib
import sys
from collections.abc import Callable, Mapping
from typing import Any

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.benchmarks.datasets.datasets"
_THROUGHPUT_MODULE = "vllm.benchmarks.throughput"

#: Modules that imported these callables by value before this patch installed.
_CONSUMER_MODULES = (
    "vllm.benchmarks.datasets",
    "vllm.benchmarks.serve",
    "vllm.benchmarks.throughput",
    "vllm.entrypoints.cli.benchmark.throughput",
)

_REASON = (
    "ShareGPT benchmark requests must be tileable to a fixed input length "
    "(matching sglang --dataset-name random --dataset-path ShareGPT). Upstream "
    "ShareGPTDataset keeps corpus prompt lengths, has no --sharegpt-input-len "
    "option and does not forward the fixed length from get_samples."
)
_REMOVE_WHEN = (
    "upstream ShareGPTDataset.sample accepts an input_len tiling argument, "
    "add_dataset_parser registers --sharegpt-input-len, and both bench serve "
    "and bench throughput forward it through get_samples."
)
_THROUGHPUT_REASON = (
    "bench throughput builds its own parser and never calls add_dataset_parser, "
    "so --sharegpt-input-len must be registered on throughput's parser too."
)
_THROUGHPUT_REMOVE_WHEN = (
    "upstream bench throughput registers --sharegpt-input-len, or builds its "
    "parser through add_dataset_parser."
)

#: (target, reason, remove_when) for the patches owned by this module. Read by
#: the metadata-shape unit tests. Already-loaded consumer aliases are rebound
#: additionally at install time.
METADATA = (
    (f"{_MODULE}.is_valid_sequence", _REASON, _REMOVE_WHEN),
    (f"{_MODULE}.ShareGPTDataset.sample", _REASON, _REMOVE_WHEN),
    (f"{_MODULE}.add_dataset_parser", _REASON, _REMOVE_WHEN),
    (f"{_MODULE}.get_samples", _REASON, _REMOVE_WHEN),
    (
        f"{_THROUGHPUT_MODULE}.add_cli_args",
        _THROUGHPUT_REASON,
        _THROUGHPUT_REMOVE_WHEN,
    ),
)

_installed = False


def is_valid_sequence(
    prompt_len: int,
    output_len: int,
    min_len: int = 4,
    max_prompt_len: int = 1024,
    max_total_len: int = 2048,
    skip_min_output_len_check: bool = False,
    # PPU MODIFICATION: begin
    skip_prompt_len_check: bool = False,
    # PPU MODIFICATION: end
) -> bool:
    """Validate a sequence based on prompt and output lengths.

    Default pruning criteria are copied from the original `sample_hf_requests`
    and `sample_sharegpt_requests` functions in benchmark_serving.py, as well as
    from `sample_requests` in benchmark_throughput.py.
    """
    # Check for invalid conditions
    # PPU MODIFICATION: begin
    prompt_too_short = (not skip_prompt_len_check) and (prompt_len < min_len)
    # PPU MODIFICATION: end
    output_too_short = (not skip_min_output_len_check) and (output_len < min_len)
    prompt_too_long = prompt_len > max_prompt_len
    combined_too_long = (prompt_len + output_len) > max_total_len

    # Return True if none of the invalid conditions are met
    return not (
        prompt_too_short or output_too_short or prompt_too_long or combined_too_long
    )


def sample(
    self,
    tokenizer: TokenizerLike,
    num_requests: int,
    request_id_prefix: str = "",
    no_oversample: bool = False,
    lora_path: str | None = None,
    max_loras: int | None = None,
    output_len: int | None = None,
    enable_multimodal_chat: bool = False,
    lora_assignment: str = "random",
    # PPU MODIFICATION: begin
    # Keyword-only and after every upstream positional parameter: inserting it
    # earlier would silently repurpose existing positional calls such as
    # sample(tokenizer, 1, "", False, None, None, 128), whose 128 is output_len.
    *,
    input_len: int | None = None,
    # PPU MODIFICATION: end
    **kwargs,
) -> list[SampleRequest]:
    # PPU MODIFICATION: begin
    """Sample requests from the ShareGPT data.

    When ``input_len`` is set, each prompt is tiled (repeated or truncated)
    with real corpus text to exactly ``input_len`` tokens, matching the
    sglang ``--dataset-name random --dataset-path ShareGPT`` fixed-length
    behaviour. When unset, prompts keep their original lengths.
    """
    # PPU MODIFICATION: end
    # PPU MODIFICATION: begin
    # get_samples' wrapper forwards the fixed length through a temporary class
    # attribute so upstream's dataset mapping needs no copied body.
    if input_len is None:
        input_len = getattr(self, "_sail_sharegpt_input_len", None)
    # PPU MODIFICATION: end
    assert self.data is not None, "Dataset must be loaded before sampling"
    samples: list[SampleRequest] = []
    ind = 0
    # PPU MODIFICATION: begin
    inexact_skips = 0
    # PPU MODIFICATION: end
    for entry in self.data:
        if len(samples) >= num_requests:
            break
        prompt, completion = (
            entry["conversations"][0]["value"],
            entry["conversations"][1]["value"],
        )

        lora_request = self.get_lora_request(
            index=ind,
            max_loras=max_loras,
            lora_path=lora_path,
            lora_assignment=lora_assignment,
        )
        # PPU MODIFICATION: begin
        if input_len is not None:
            # Tile the real corpus text to exactly input_len tokens
            # (sglang random+ShareGPT behaviour). The server re-adds the
            # tokenizer's special tokens (e.g. BOS) when it tokenizes the
            # text, so budget for them up front, like RandomDataset does.
            num_special = int(tokenizer.num_special_tokens_to_add())
            target_len = int(input_len) - num_special
            if target_len < 1:
                raise ValueError(
                    f"--sharegpt-input-len {input_len} is too small: the "
                    f"tokenizer adds {num_special} special token(s), "
                    "leaving no room for corpus text. Increase "
                    "--sharegpt-input-len."
                )
            tiled = tokenizer(prompt, add_special_tokens=False).input_ids
            if not tiled:
                # Skip empty prompts (sglang does the same).
                continue
            if len(tiled) < target_len:
                reps = (target_len + len(tiled) - 1) // len(tiled)
                tiled = (tiled * reps)[:target_len]
            else:
                tiled = tiled[:target_len]
            # decode -> re-encode may shift the length (BPE boundary
            # merges); iterate to converge, like RandomDataset does.
            for _ in range(8):
                text = tokenizer.decode(tiled)
                re_ids = tokenizer(text, add_special_tokens=False).input_ids
                if len(re_ids) == target_len:
                    break
                if len(re_ids) > target_len:
                    cut = max(1, target_len - (len(re_ids) - target_len))
                    tiled = tiled[:cut]
                else:
                    tiled = tiled + tiled[: target_len - len(re_ids)]
            prompt = tokenizer.decode(tiled)
            # Server-side length: text tokens plus the special tokens the
            # server's tokenizer prepends.
            prompt_len = (
                len(tokenizer(prompt, add_special_tokens=False).input_ids)
                + num_special
            )
            if prompt_len != int(input_len):
                # decode -> re-encode did not converge (e.g. a BPE merge folds a
                # run of characters into fewer tokens). Shipping a shorter
                # prompt would silently break the fixed-length contract, so skip
                # the entry like sglang skips unusable prompts.
                inexact_skips += 1
                continue
        else:
            prompt_len = len(tokenizer(prompt).input_ids)
        # PPU MODIFICATION: end
        completion_ids = tokenizer(completion).input_ids
        new_output_len = len(completion_ids) if output_len is None else output_len
        # PPU MODIFICATION: begin
        if input_len is not None:
            # Fixed-length mode: only the exact-length and total budget
            # checks apply.
            valid = is_valid_sequence(
                prompt_len,
                new_output_len,
                skip_min_output_len_check=output_len is not None,
                skip_prompt_len_check=True,
                max_prompt_len=input_len,
                max_total_len=input_len + new_output_len,
            )
        else:
            # Keep the upstream default pruning criteria.
            valid = is_valid_sequence(
                prompt_len,
                new_output_len,
                skip_min_output_len_check=output_len is not None,
            )
        # PPU MODIFICATION: end
        if not valid:
            continue
        if image_path := entry.get("image"):
            mm_content = process_image(image_path)
        elif video_path := entry.get("video"):
            mm_content = process_video(video_path)
        else:
            mm_content = None
        if enable_multimodal_chat:
            prompt = self.apply_multimodal_chat_transformation(prompt, mm_content)
        samples.append(
            SampleRequest(
                prompt=prompt,
                prompt_len=prompt_len,
                expected_output_len=new_output_len,
                lora_request=lora_request,
                multi_modal_data=mm_content,
                request_id=request_id_prefix + str(ind),
            )
        )
        ind += 1
    # PPU MODIFICATION: begin
    if input_len is not None and not samples:
        raise ValueError(
            f"--sharegpt-input-len {input_len}: no ShareGPT prompt could be "
            f"tiled to exactly {int(input_len)} tokens ({inexact_skips} "
            "prompt(s) skipped because decode -> re-encode did not converge; "
            "any remaining prompts were pruned by the length checks). Pick "
            "another --sharegpt-input-len or a tokenizer without "
            "length-shifting merges."
        )
    if inexact_skips:
        logger.warning(
            "Skipped %d ShareGPT prompt(s) that could not be tiled to exactly "
            "%d tokens with this tokenizer (decode -> re-encode did not "
            "converge); %d sample(s) kept.",
            inexact_skips,
            int(input_len),
            len(samples),
        )
    # PPU MODIFICATION: end
    self.maybe_oversample_requests(
        samples, num_requests, request_id_prefix, no_oversample
    )
    return samples


def _add_sharegpt_input_len_option(parser: Any) -> None:
    """Register ``--sharegpt-input-len`` once, next to upstream's option."""
    # Guard against upstream already registering the option (e.g. when run
    # against a vLLM tree that already exposes --sharegpt-input-len).
    options = getattr(parser, "_option_string_actions", {})
    if "--sharegpt-input-len" in options:
        return
    # Join upstream's sharegpt option group when it exists; fall back to the
    # root parser otherwise (bench throughput has no such group).
    target = parser
    for group in getattr(parser, "_action_groups", ()):
        if getattr(group, "title", None) == "sharegpt dataset options":
            target = group
            break
    target.add_argument(
        "--sharegpt-input-len",
        type=int,
        default=None,
        help="Input length for each request. When set, each prompt is "
        "tiled with real ShareGPT text to exactly this many tokens "
        "(sglang random+dataset-path behaviour); prompts that cannot reach "
        "the exact length are skipped. When unset, prompts keep their "
        "original lengths.",
    )


def _wrap_add_dataset_parser(original: Callable[[Any], Any]) -> Callable[[Any], Any]:
    @functools.wraps(original)
    def add_dataset_parser(parser):
        original(parser)
        # PPU MODIFICATION: begin
        _add_sharegpt_input_len_option(parser)
        # PPU MODIFICATION: end

    return add_dataset_parser


def _wrap_throughput_add_cli_args(
    original: Callable[[Any], Any],
) -> Callable[[Any], Any]:
    @functools.wraps(original)
    def add_cli_args(parser):
        original(parser)
        # PPU MODIFICATION: begin
        # bench throughput never calls add_dataset_parser, so the option has to
        # be registered on its own parser as well.
        _add_sharegpt_input_len_option(parser)
        # PPU MODIFICATION: end

    return add_cli_args


def _wrap_get_samples(
    original: Callable[..., Any],
    sharegpt_dataset: type[Any],
) -> Callable[..., Any]:
    sentinel = object()

    @functools.wraps(original)
    def get_samples(args, tokenizer, *positional, **kwargs):
        # PPU MODIFICATION: begin
        input_len = getattr(args, "sharegpt_input_len", None)
        if input_len is None:
            input_len = getattr(args, "input_len", None)
        if input_len is None or getattr(args, "dataset_name", None) != "sharegpt":
            return original(args, tokenizer, *positional, **kwargs)

        previous = sharegpt_dataset.__dict__.get(
            "_sail_sharegpt_input_len", sentinel
        )
        sharegpt_dataset._sail_sharegpt_input_len = input_len
        try:
            return original(args, tokenizer, *positional, **kwargs)
        finally:
            if previous is sentinel:
                if "_sail_sharegpt_input_len" in sharegpt_dataset.__dict__:
                    delattr(sharegpt_dataset, "_sail_sharegpt_input_len")
            else:
                sharegpt_dataset._sail_sharegpt_input_len = previous
        # PPU MODIFICATION: end

    return get_samples


def _rebind_consumer_aliases(
    originals: Mapping[str, Any], replacements: Mapping[str, Any]
) -> None:
    for module_name in _CONSUMER_MODULES:
        consumer = sys.modules.get(module_name)
        if consumer is None:
            continue
        for symbol, original in originals.items():
            if getattr(consumer, symbol, None) is not original:
                continue
            reason, remove_when = (
                (_THROUGHPUT_REASON, _THROUGHPUT_REMOVE_WHEN)
                if symbol == "add_cli_args"
                else (_REASON, _REMOVE_WHEN)
            )
            patch(
                module_name,
                symbol,
                reason=reason,
                remove_when=remove_when,
            )(replacements[symbol])


def install() -> None:
    """Apply the patches. Requires vLLM to be importable; idempotent."""
    global _installed
    if _installed:
        return

    from vllm.benchmarks.datasets import datasets as _datasets

    _throughput = importlib.import_module(_THROUGHPUT_MODULE)

    originals = {
        "is_valid_sequence": _datasets.is_valid_sequence,
        "add_dataset_parser": _datasets.add_dataset_parser,
        "get_samples": _datasets.get_samples,
        "add_cli_args": _throughput.add_cli_args,
    }
    sharegpt_dataset = _datasets.ShareGPTDataset

    bound_is_valid_sequence = bind_body(is_valid_sequence, _datasets)
    bound_sample = bind_body(sample, _datasets)

    patch(
        _MODULE,
        "is_valid_sequence",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(bound_is_valid_sequence)
    patch(
        _MODULE,
        "ShareGPTDataset.sample",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(bound_sample)
    add_dataset_parser = _wrap_add_dataset_parser(_datasets.add_dataset_parser)
    patch(
        _MODULE,
        "add_dataset_parser",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(add_dataset_parser)
    get_samples = _wrap_get_samples(_datasets.get_samples, sharegpt_dataset)
    patch(
        _MODULE,
        "get_samples",
        reason=_REASON,
        remove_when=_REMOVE_WHEN,
    )(get_samples)
    throughput_add_cli_args = _wrap_throughput_add_cli_args(_throughput.add_cli_args)
    patch(
        _THROUGHPUT_MODULE,
        "add_cli_args",
        reason=_THROUGHPUT_REASON,
        remove_when=_THROUGHPUT_REMOVE_WHEN,
    )(throughput_add_cli_args)

    replacements = {
        "is_valid_sequence": bound_is_valid_sequence,
        "add_dataset_parser": add_dataset_parser,
        "get_samples": get_samples,
        "add_cli_args": throughput_add_cli_args,
    }
    _rebind_consumer_aliases(originals, replacements)

    _installed = True
