# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RECIPE = Path("recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml")
SHAPES = {
    "prefill_only": "2*512",
    "decode_only": "16*1@131073",
    "mixed": "512,16*1@131073",
    "cached": "2*512@33280",
    "chunked": "2*512@33280c",
    "verify": "16*6@131078:5",
}


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_recipe

    return ppu_recipe


def _preset(name, shape):
    verify = name.endswith("_verify")
    preset = {
        "hardware": "zhenwu_m890",
        "select": {
            "features": {
                "tool_calling": False,
                "reasoning": False,
                "spec_decoding": verify,
            }
        },
        "args": [
            "--max-model-len=132224",
            "--max-num-seqs=33",
            "--max-num-batched-tokens=4096",
        ],
        "command": [
            "vllm",
            "bench",
            "forward",
            "--routing=zipf",
            "--kv-len-jitter=0",
            "--exclude-sampler",
            *(["--exclude-drafter"] if verify else []),
            "--output-json=forward.json",
            "--case",
            f"probe={shape}",
        ],
    }
    if name.startswith("TEP_"):
        preset["args"].append("--enable-expert-parallel")
    elif name.startswith("DEP_"):
        preset["remove_args"] = ["--tensor-parallel-size"]
        preset["args"] += [
            "--data-parallel-size=8",
            "--enable-expert-parallel",
            "--all2all-backend=deepep_low_latency",
        ]
    return preset


@pytest.fixture
def doc(recipe):
    doc = recipe._load_yaml(ROOT / RECIPE)
    doc["presets"] = {
        f"{mode}_{scenario}": _preset(f"{mode}_{scenario}", shape)
        for mode in ("TP", "TEP", "DEP")
        for scenario, shape in SHAPES.items()
    }
    return doc


def test_all_parallel_scenarios_and_case_order(recipe, doc):
    doc["presets"]["TP_mixed"]["command"].append("--case=second=256,4*1@32769")
    recipe.validate_serving_recipe_structure(doc, context="example")
    for name in doc["presets"]:
        resolved = recipe._resolve_recipe_from_doc(
            doc, recipe_label="example", tier="light_perf", preset=name
        )
        assert resolved["argv"][:3] == ["vllm", "bench", "forward"]
        assert "--output-json=forward.json" in resolved["argv"]
        cases = recipe.light_perf_cases(resolved)
        assert cases["probe"] == "probe=" + SHAPES[name.split("_", 1)[1]]
        if name == "TP_mixed":
            assert list(cases) == ["probe", "second"]
            assert [recipe.light_perf_max_prefix(c) for c in cases.values()] == [
                131072,
                32768,
            ]


@pytest.mark.parametrize(
    "name,shape,error",
    [
        ("TP_prefill_only", "512@33280", "does not match"),
        ("DEP_decode_only", "2*1", "does not match"),
        ("TP_mixed", "16*1@32769", "does not match"),
        ("DEP_cached", "512@33280c", "does not match"),
        ("TP_chunked", "512@33280", "does not match"),
        ("TP_cached", "0*512@33280", "Invalid forward request"),
        ("TP_chunked", "1@32769c", "Invalid forward request"),
        ("DEP_verify", "6@32774:4", "Invalid forward request"),
        ("TP_verify", "7@32775:6", "draft token limit"),
        ("TEP_verify", "8@32776:7", "draft token limit"),
        ("TP_mixed", "512,33*1@32769", "max-num-seqs"),
        ("DEP_mixed", "4096,1@32769", "max-num-batched-tokens"),
        ("TP_cached", "2048@133120", "max-model-len"),
    ],
)
def test_reject_wrong_scenario_and_budget(recipe, doc, name, shape, error):
    doc["presets"] = {name: _preset(name, shape)}
    with pytest.raises(recipe.ValidationError, match=error):
        recipe.validate_serving_recipe_structure(doc, context="example")


@pytest.mark.parametrize(
    "flag, replacement",
    [
        ("--kv-len-jitter=0", "--kv-len-jitter=0.1"),
        ("--kv-len-jitter=0", None),
        ("--exclude-sampler", None),
        ("--exclude-drafter", None),
        ("--output-json=forward.json", "--output-json=prefill.json"),
    ],
)
def test_reject_invalid_command(recipe, doc, flag, replacement):
    command = doc["presets"]["DEP_verify"]["command"]
    command.remove(flag)
    if replacement:
        command.append(replacement)
    with pytest.raises(recipe.ValidationError, match=flag.split("=")[0]):
        recipe.validate_serving_recipe_structure(doc, context="example")


def test_verify_requires_speculative_config(recipe, doc):
    doc["presets"]["TP_verify"]["select"]["features"]["spec_decoding"] = False
    with pytest.raises(recipe.ValidationError, match="--speculative-config"):
        recipe.validate_serving_recipe_structure(doc, context="example")


@pytest.mark.parametrize(
    "name,remove,add",
    [
        ("TP_decode_only", None, "--enable-expert-parallel"),
        ("TEP_decode_only", "--enable-expert-parallel", None),
        ("TEP_mixed", None, "--tensor-parallel-size=1"),
        ("TEP_verify", None, "--no-enable-expert-parallel"),
        ("DEP_verify", None, "--decode-context-parallel-size=2"),
        ("DEP_prefill_only", "--enable-expert-parallel", None),
        ("DEP_mixed", "--all2all-backend=deepep_low_latency", None),
        ("DEP_cached", "--data-parallel-size=8", "--data-parallel-size=1"),
    ],
)
def test_reject_inconsistent_topology(recipe, doc, name, remove, add):
    args = doc["presets"][name]["args"]
    if remove:
        args.remove(remove)
    if add:
        args.append(add)
    with pytest.raises(recipe.ValidationError):
        recipe.validate_serving_recipe_structure(doc, context="example")


@pytest.mark.parametrize(
    "flag", ["--data-parallel-size=2", "--pipeline-parallel-size=2"]
)
def test_tep_requires_one_tensor_parallel_group(recipe, doc, flag):
    doc["presets"]["TEP_cached"]["args"] += ["--tensor-parallel-size=4", flag]
    with pytest.raises(recipe.ValidationError, match="TEP requires TP"):
        recipe.validate_serving_recipe_structure(doc, context="example")


@pytest.fixture
def policy(tmp_path, doc):
    path = tmp_path / RECIPE
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(doc))
    return {
        "schema_version": "ppu-test-policy/v1",
        "model_id": doc["model"]["model_id"],
        "hardware": "zhenwu_m890",
        "recipe": RECIPE.as_posix(),
        "tiers": {"light_perf": {"presets": ["TP_mixed", "DEP_verify"]}},
    }


def test_policy_selection_and_command_diff(recipe, policy, tmp_path, monkeypatch):
    import ppu_e2e_select

    policy["tiers"]["light_perf"]["group_by_topology"] = True
    path = tmp_path / "tests/ppu/policy/models/example.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(policy))

    def resolve(preset=None):
        return recipe.resolve_recipe(
            tmp_path / RECIPE,
            policy_path=path,
            tier="light_perf",
            preset=preset,
            base_dir=tmp_path,
            base_env={},
        )

    with pytest.raises(recipe.ValidationError, match="specify --preset"):
        resolve()
    with pytest.raises(recipe.ValidationError, match="does not select"):
        resolve("TP_cached")
    entries = recipe._collect_resolved_diff_entries(tmp_path, strict=True)
    for name in ("TP_mixed", "DEP_verify"):
        entry = entries["policy", f"example:light_perf:{name}"]
        assert entry["argv"] == resolve(name)["argv"]
    monkeypatch.setattr(recipe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ppu_e2e_select, "REPO_ROOT", tmp_path)
    docs = recipe.render_ci_matrix_markdown(base_dir=tmp_path / "tests/ppu")
    assert docs.count("vllm bench forward") == 2
    assert docs.count("[`example`](policy/models/example.yaml)") == 2
    assert docs.index("TP_mixed") < docs.index("DEP_verify")
    policy["tiers"]["light_perf"]["presets"] = ["TP_mixed"]
    path.write_text(yaml.safe_dump(policy))
    assert resolve()["preset"] == "TP_mixed"


@pytest.mark.parametrize(
    "config",
    [
        {"presets": []},
        {"presets": "TP_cached"},
        {"presets": ["TP_cached", "TP_cached"]},
        {"presets": ["TP_cached", "TP_missing"]},
        {"presets": ["TP_cached"], "preset": "TP_mixed"},
        {"presets": ["TP_cached"], "groups": {}},
    ],
)
def test_reject_invalid_policy(recipe, policy, tmp_path, config):
    policy["tiers"]["light_perf"] = config
    with pytest.raises(recipe.ValidationError):
        recipe.validate_policy_structure(policy, context="example", base_dir=tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        {"presets": ["TP_cached"], "group_by_topology": "true"},
        {"presets": ["TP_cached"], "group_by_topology": 1},
        {"presets": ["prefill_light_perf", "TP_cached"], "group_by_topology": True},
        {"preset": "TP_cached", "group_by_topology": False},
        {"groups": {}, "group_by_topology": True},
    ],
)
def test_grouping_requires_scenario_list(recipe, policy, tmp_path, config):
    policy["tiers"]["light_perf"] = config
    with pytest.raises(recipe.ValidationError, match="group_by_topology"):
        recipe.validate_policy_structure(policy, context="example", base_dir=tmp_path)
