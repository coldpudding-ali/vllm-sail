# SPDX-License-Identifier: Apache-2.0
"""Fixed input_len tiling for the ShareGPT benchmark dataset."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from vllm_sail.patch.utils import PATCH_REGISTRY, PATCH_MARKER

MODULE_PATH = (
    Path(__file__).parents[2]
    / "vllm_sail/patch/enhancement/sharegpt_input_len.py"
)
_MODULE = "vllm.benchmarks.datasets.datasets"
_ALPHABET = "abcdefgh"


@pytest.fixture
def leaf_module():
    spec = importlib.util.spec_from_file_location(
        "_sharegpt_input_len_leaf_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    count = len(PATCH_REGISTRY)
    try:
        yield module
    finally:
        del PATCH_REGISTRY[count:]


class FakeTokenizer:
    """Character-level tokenizer whose encode/decode round-trips exactly."""

    def __init__(self, num_special: int = 0):
        self.num_special = num_special

    def num_special_tokens_to_add(self, *args, **kwargs) -> int:
        return self.num_special

    def __call__(self, text: str, add_special_tokens: bool = True, **kwargs):
        ids = [_ALPHABET.index(ch) for ch in text]
        if add_special_tokens and self.num_special:
            ids = [len(_ALPHABET)] * self.num_special + ids
        return NS(input_ids=ids)

    def decode(self, ids, **kwargs) -> str:
        return "".join(_ALPHABET[token] for token in ids)


class RunMergingTokenizer:
    """BPE-like tokenizer: a run of one character encodes as a single token.

    decode -> re-encode therefore loses tokens, so a prompt made of one
    repeated character can never be tiled to an arbitrary length.
    """

    def __init__(self, num_special: int = 0):
        self.num_special = num_special

    def num_special_tokens_to_add(self, *args, **kwargs) -> int:
        return self.num_special

    def __call__(self, text: str, add_special_tokens: bool = True, **kwargs):
        ids: list[tuple[str, int]] = []
        for ch in text:
            if ids and ids[-1][0] == ch:
                ids[-1] = (ch, ids[-1][1] + 1)
            else:
                ids.append((ch, 1))
        if add_special_tokens and self.num_special:
            ids = [("\x00", 1)] * self.num_special + ids
        return NS(input_ids=ids)

    def decode(self, ids, **kwargs) -> str:
        return "".join(ch * count for ch, count in ids)


class FakeSampleRequest:
    def __init__(
        self,
        *,
        prompt,
        prompt_len,
        expected_output_len,
        lora_request=None,
        multi_modal_data=None,
        request_id="",
        **kwargs,
    ):
        self.prompt = prompt
        self.prompt_len = prompt_len
        self.expected_output_len = expected_output_len
        self.lora_request = lora_request
        self.multi_modal_data = multi_modal_data
        self.request_id = request_id


class FakeShareGPTDataset:
    def __init__(self, entries=None, **kwargs):
        self.data = (
            entries
            if entries is not None
            else [{"conversations": [{"value": "ab"}, {"value": "a"}]}]
        )

    def get_lora_request(self, **kwargs):
        return None

    def maybe_oversample_requests(
        self, samples, num_requests, request_id_prefix="", no_oversample=False
    ):
        return None

    def apply_multimodal_chat_transformation(self, prompt, mm_content):
        return prompt

    def sample(self, tokenizer, num_requests, **kwargs):
        raise AssertionError("upstream ShareGPTDataset.sample must be patched")


_ORIGINAL_SAMPLE = FakeShareGPTDataset.sample


def _modules(monkeypatch):
    calls = {
        "add_dataset_parser": 0,
        "get_samples": 0,
        "throughput_add_cli_args": 0,
    }
    # install() patches ShareGPTDataset.sample in place; reset the shared fake
    # class so each test starts from the upstream implementation again.
    monkeypatch.setattr(FakeShareGPTDataset, "sample", _ORIGINAL_SAMPLE)
    if "_sail_sharegpt_input_len" in FakeShareGPTDataset.__dict__:
        delattr(FakeShareGPTDataset, "_sail_sharegpt_input_len")

    def upstream_is_valid_sequence(
        prompt_len,
        output_len,
        min_len=4,
        max_prompt_len=1024,
        max_total_len=2048,
        skip_min_output_len_check=False,
    ):
        prompt_too_short = prompt_len < min_len
        output_too_short = (not skip_min_output_len_check) and (output_len < min_len)
        prompt_too_long = prompt_len > max_prompt_len
        combined_too_long = (prompt_len + output_len) > max_total_len
        return not (
            prompt_too_short
            or output_too_short
            or prompt_too_long
            or combined_too_long
        )

    def upstream_add_dataset_parser(parser):
        calls["add_dataset_parser"] += 1
        sharegpt_group = parser.add_argument_group("sharegpt dataset options")
        sharegpt_group.add_argument("--sharegpt-output-len", type=int, default=None)

    def upstream_throughput_add_cli_args(parser):
        calls["throughput_add_cli_args"] += 1
        parser.add_argument("--dataset-name", type=str, default="sharegpt")

    def upstream_get_samples(
        args, tokenizer, *, multimodal_backends=("openai-chat", "openai-audio")
    ):
        calls["get_samples"] += 1
        if getattr(args, "raise_error", False):
            raise RuntimeError("boom")
        if args.dataset_name != "sharegpt":
            return [("untouched", args.dataset_name)]
        dataset = leaf.ShareGPTDataset()
        return dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            output_len=getattr(args, "sharegpt_output_len", None),
            no_oversample=True,
        )

    class _RecordingLogger:
        def __init__(self):
            self.warnings = []

        def warning(self, message, *args, **kwargs):
            self.warnings.append(message % args if args else message)

    logger = _RecordingLogger()

    leaf = types.ModuleType(_MODULE)
    leaf.is_valid_sequence = upstream_is_valid_sequence
    leaf.add_dataset_parser = upstream_add_dataset_parser
    leaf.get_samples = upstream_get_samples
    leaf.ShareGPTDataset = FakeShareGPTDataset
    leaf.SampleRequest = FakeSampleRequest
    leaf.process_image = lambda path: {"image": path}
    leaf.process_video = lambda path: {"video": path}
    leaf.logger = logger

    package = types.ModuleType("vllm.benchmarks.datasets")
    package.__path__ = []
    package.datasets = leaf
    package.is_valid_sequence = upstream_is_valid_sequence
    package.add_dataset_parser = upstream_add_dataset_parser
    package.get_samples = upstream_get_samples
    package.ShareGPTDataset = FakeShareGPTDataset

    benchmarks = types.ModuleType("vllm.benchmarks")
    benchmarks.__path__ = []
    benchmarks.datasets = package

    serve = types.ModuleType("vllm.benchmarks.serve")
    serve.add_dataset_parser = upstream_add_dataset_parser
    serve.get_samples = upstream_get_samples

    throughput = types.ModuleType("vllm.benchmarks.throughput")
    throughput.get_samples = upstream_get_samples
    throughput.add_cli_args = upstream_throughput_add_cli_args

    cli_throughput = types.ModuleType("vllm.entrypoints.cli.benchmark.throughput")
    cli_throughput.add_cli_args = upstream_throughput_add_cli_args

    root = types.ModuleType("vllm")
    root.__path__ = []
    root.benchmarks = benchmarks

    all_modules = {
        "vllm": root,
        "vllm.benchmarks": benchmarks,
        "vllm.benchmarks.datasets": package,
        _MODULE: leaf,
        "vllm.benchmarks.serve": serve,
        "vllm.benchmarks.throughput": throughput,
        "vllm.entrypoints.cli.benchmark.throughput": cli_throughput,
    }
    for name, module in all_modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    originals = NS(
        is_valid_sequence=upstream_is_valid_sequence,
        add_dataset_parser=upstream_add_dataset_parser,
        get_samples=upstream_get_samples,
        sample=FakeShareGPTDataset.sample,
        add_cli_args=upstream_throughput_add_cli_args,
    )
    return NS(
        leaf=leaf,
        package=package,
        serve=serve,
        throughput=throughput,
        cli_throughput=cli_throughput,
        logger=logger,
        calls=calls,
        originals=originals,
    )


def _targets() -> list[str]:
    return [record.target for record in PATCH_REGISTRY]


def test_install_patches_targets_aliases_and_is_idempotent(leaf_module, monkeypatch):
    # _modules() already resets the shared fake class (sample + the temporary
    # _sail_sharegpt_input_len attribute); class __dict__ is a read-only
    # mappingproxy, so cleanup must go through delattr.
    env = _modules(monkeypatch)
    assert "_sail_sharegpt_input_len" not in FakeShareGPTDataset.__dict__

    # Importing the leaf module must not install anything.
    assert env.leaf.is_valid_sequence is env.originals.is_valid_sequence
    leaf_module.install()

    assert env.leaf.is_valid_sequence is not env.originals.is_valid_sequence
    assert env.leaf.ShareGPTDataset.sample is not env.originals.sample
    assert env.leaf.add_dataset_parser is not env.originals.add_dataset_parser
    assert env.leaf.get_samples is not env.originals.get_samples

    # Package re-exports and already-loaded consumer modules keep the old
    # by-value bindings unless re-patched.
    assert env.package.is_valid_sequence is env.leaf.is_valid_sequence
    assert env.package.add_dataset_parser is env.leaf.add_dataset_parser
    assert env.package.get_samples is env.leaf.get_samples
    assert env.serve.add_dataset_parser is env.leaf.add_dataset_parser
    assert env.serve.get_samples is env.leaf.get_samples
    assert env.throughput.get_samples is env.leaf.get_samples
    assert env.throughput.add_cli_args is not env.originals.add_cli_args
    assert env.cli_throughput.add_cli_args is env.throughput.add_cli_args

    expected = {
        f"{_MODULE}.is_valid_sequence",
        f"{_MODULE}.ShareGPTDataset.sample",
        f"{_MODULE}.add_dataset_parser",
        f"{_MODULE}.get_samples",
        "vllm.benchmarks.datasets.is_valid_sequence",
        "vllm.benchmarks.datasets.add_dataset_parser",
        "vllm.benchmarks.datasets.get_samples",
        "vllm.benchmarks.serve.add_dataset_parser",
        "vllm.benchmarks.serve.get_samples",
        "vllm.benchmarks.throughput.get_samples",
        "vllm.benchmarks.throughput.add_cli_args",
        "vllm.entrypoints.cli.benchmark.throughput.add_cli_args",
    }
    assert expected <= set(_targets())
    markers = getattr(env.leaf.get_samples, PATCH_MARKER)
    assert markers[f"{_MODULE}.get_samples"] is env.originals.get_samples
    assert markers["vllm.benchmarks.serve.get_samples"] is env.originals.get_samples

    count = len(PATCH_REGISTRY)
    leaf_module.install()
    assert len(PATCH_REGISTRY) == count


def test_is_valid_sequence_skip_prompt_len_check(leaf_module, monkeypatch):
    env = _modules(monkeypatch)
    leaf_module.install()

    valid = env.leaf.is_valid_sequence
    # Prompt shorter than min_len is ignored when requested.
    assert valid(
        1,
        100,
        skip_prompt_len_check=True,
        max_prompt_len=64,
        max_total_len=256,
    )
    assert not valid(1, 100, max_prompt_len=64, max_total_len=256)
    # Output minimum length is still enforced independently.
    assert not valid(
        5,
        2,
        skip_min_output_len_check=False,
        skip_prompt_len_check=True,
        max_prompt_len=64,
        max_total_len=256,
    )
    # Upper bounds still apply.
    assert not valid(65, 10, skip_prompt_len_check=True, max_prompt_len=64)
    assert not valid(20, 100, skip_prompt_len_check=True, max_total_len=100)


def test_sample_tiles_prompt_to_fixed_input_len(leaf_module, monkeypatch):
    _modules(monkeypatch)
    leaf_module.install()
    tokenizer = FakeTokenizer(num_special=1)
    dataset = FakeShareGPTDataset(
        [{"conversations": [{"value": "ab"}, {"value": "a"}]}]
    )

    samples = dataset.sample(
        tokenizer=tokenizer,
        num_requests=1,
        input_len=8,
        output_len=4,
        no_oversample=True,
    )

    assert len(samples) == 1
    assert samples[0].prompt == "abababa"
    assert samples[0].prompt_len == 8
    assert samples[0].expected_output_len == 4


def test_sample_without_input_len_keeps_original_prompt(leaf_module, monkeypatch):
    _modules(monkeypatch)
    leaf_module.install()
    tokenizer = FakeTokenizer(num_special=0)
    dataset = FakeShareGPTDataset(
        [{"conversations": [{"value": "abcdefgh"}, {"value": "a"}]}]
    )

    samples = dataset.sample(
        tokenizer=tokenizer,
        num_requests=1,
        output_len=4,
        no_oversample=True,
    )

    assert len(samples) == 1
    assert samples[0].prompt == "abcdefgh"
    assert samples[0].prompt_len == len("abcdefgh")


def test_sample_rejects_input_len_smaller_than_special_tokens(
    leaf_module, monkeypatch
):
    _modules(monkeypatch)
    leaf_module.install()
    tokenizer = FakeTokenizer(num_special=2)
    dataset = FakeShareGPTDataset(
        [{"conversations": [{"value": "ab"}, {"value": "a"}]}]
    )

    with pytest.raises(ValueError, match="too small"):
        dataset.sample(
            tokenizer=tokenizer,
            num_requests=1,
            input_len=2,
            output_len=4,
            no_oversample=True,
        )


def test_get_samples_forwards_sharegpt_input_len_and_falls_back(
    leaf_module, monkeypatch
):
    env = _modules(monkeypatch)
    leaf_module.install()
    tokenizer = FakeTokenizer(num_special=0)

    args = NS(
        dataset_name="sharegpt",
        num_prompts=1,
        sharegpt_input_len=6,
        input_len=None,
        sharegpt_output_len=2,
    )
    samples = env.leaf.get_samples(args, tokenizer)
    assert samples[0].prompt == "ababab"
    assert samples[0].prompt_len == 6
    assert "_sail_sharegpt_input_len" not in FakeShareGPTDataset.__dict__

    # Callers without the flag (e.g. bench throughput scripts predating it)
    # still work through the --input-len fallback.
    fallback = NS(
        dataset_name="sharegpt",
        num_prompts=1,
        input_len=5,
        sharegpt_output_len=2,
    )
    samples = env.leaf.get_samples(fallback, tokenizer)
    assert samples[0].prompt_len == 5
    assert "_sail_sharegpt_input_len" not in FakeShareGPTDataset.__dict__


def test_get_samples_skips_non_sharegpt_and_restores_on_error(
    leaf_module, monkeypatch
):
    env = _modules(monkeypatch)
    leaf_module.install()
    tokenizer = FakeTokenizer(num_special=0)

    other = NS(
        dataset_name="random",
        num_prompts=1,
        sharegpt_input_len=6,
        input_len=6,
    )
    assert env.leaf.get_samples(other, tokenizer) == [("untouched", "random")]
    assert "_sail_sharegpt_input_len" not in FakeShareGPTDataset.__dict__

    failing = NS(
        dataset_name="sharegpt",
        num_prompts=1,
        sharegpt_input_len=6,
        sharegpt_output_len=2,
        raise_error=True,
    )
    with pytest.raises(RuntimeError, match="boom"):
        env.leaf.get_samples(failing, tokenizer)
    assert "_sail_sharegpt_input_len" not in FakeShareGPTDataset.__dict__


def test_add_dataset_parser_registers_sharegpt_input_len(leaf_module, monkeypatch):
    env = _modules(monkeypatch)
    leaf_module.install()
    parser = argparse.ArgumentParser()

    env.leaf.add_dataset_parser(parser)

    assert env.calls["add_dataset_parser"] == 1
    parsed = parser.parse_args(
        ["--sharegpt-output-len", "3", "--sharegpt-input-len", "128"]
    )
    assert parsed.sharegpt_input_len == 128
    assert parsed.sharegpt_output_len == 3
    assert parser.parse_args([]).sharegpt_input_len is None

    # The new option joins upstream's sharegpt option group like the fork.
    sharegpt_group = next(
        group
        for group in parser._action_groups
        if group.title == "sharegpt dataset options"
    )
    grouped_options = {
        option
        for action in sharegpt_group._group_actions
        for option in action.option_strings
    }
    assert "--sharegpt-input-len" in grouped_options
    assert "--sharegpt-output-len" in grouped_options

    # Upstream already registering the option (fork-patched vLLM) must not
    # raise an argparse conflict.
    already = argparse.ArgumentParser()
    already.add_argument("--sharegpt-input-len", type=int, default=None)
    env.leaf.add_dataset_parser(already)
    parsed = already.parse_args(["--sharegpt-input-len", "64"])
    assert parsed.sharegpt_input_len == 64


def test_throughput_add_cli_args_registers_sharegpt_input_len(
    leaf_module, monkeypatch
):
    env = _modules(monkeypatch)
    leaf_module.install()
    parser = argparse.ArgumentParser()

    env.throughput.add_cli_args(parser)

    assert env.calls["throughput_add_cli_args"] == 1
    parsed = parser.parse_args(["--sharegpt-input-len", "128"])
    assert parsed.sharegpt_input_len == 128
    assert parser.parse_args([]).sharegpt_input_len is None

    # Upstream already registering the option must not raise an argparse
    # conflict here either.
    already = argparse.ArgumentParser()
    already.add_argument("--sharegpt-input-len", type=int, default=None)
    env.throughput.add_cli_args(already)
    assert already.parse_args(["--sharegpt-input-len", "64"]).sharegpt_input_len == 64


def test_sample_keeps_upstream_positional_arguments(leaf_module, monkeypatch):
    _modules(monkeypatch)
    leaf_module.install()
    tokenizer = FakeTokenizer(num_special=0)
    dataset = FakeShareGPTDataset(
        [{"conversations": [{"value": "abcdefgh"}, {"value": "a"}]}]
    )

    # Upstream's positional call passes output_len=4; input_len must never be
    # captured positionally.
    samples = dataset.sample(tokenizer, 1, "", False, None, None, 4)

    assert len(samples) == 1
    assert samples[0].prompt == "abcdefgh"
    assert samples[0].prompt_len == 8
    assert samples[0].expected_output_len == 4

    with pytest.raises(TypeError):
        dataset.sample(tokenizer, 1, "", False, None, None, 4, False, "random", 8)


def test_sample_skips_prompts_that_cannot_reach_exact_length(
    leaf_module, monkeypatch
):
    env = _modules(monkeypatch)
    leaf_module.install()
    tokenizer = RunMergingTokenizer(num_special=0)
    dataset = FakeShareGPTDataset(
        [
            {"conversations": [{"value": "a"}, {"value": "b"}]},
            {"conversations": [{"value": "bc"}, {"value": "b"}]},
        ]
    )

    samples = dataset.sample(
        tokenizer=tokenizer,
        num_requests=1,
        input_len=10,
        output_len=4,
        no_oversample=True,
    )

    # The single-character prompt can never reach 10 tokens (its run merges
    # back into one token), so it is skipped instead of shipped short.
    assert len(samples) == 1
    assert samples[0].prompt == "bcbcbcbcbc"
    assert samples[0].prompt_len == 10
    assert len(env.logger.warnings) == 1
    assert "Skipped 1 ShareGPT prompt(s)" in env.logger.warnings[0]


def test_sample_raises_when_no_prompt_reaches_exact_length(
    leaf_module, monkeypatch
):
    _modules(monkeypatch)
    leaf_module.install()
    tokenizer = RunMergingTokenizer(num_special=0)
    dataset = FakeShareGPTDataset(
        [{"conversations": [{"value": "a"}, {"value": "b"}]}]
    )

    with pytest.raises(ValueError, match="could be tiled to exactly"):
        dataset.sample(
            tokenizer=tokenizer,
            num_requests=1,
            input_len=10,
            output_len=4,
            no_oversample=True,
        )
