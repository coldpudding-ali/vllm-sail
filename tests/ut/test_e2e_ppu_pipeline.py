# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts" / "ci" / "ppu_e2e_smoke.sh"
ACCURACY = ROOT / "scripts" / "ci" / "ppu_e2e_accuracy.sh"
RUNTIME = ROOT / "scripts" / "ci" / "ppu_runtime_container.sh"
SELECT = ROOT / "scripts" / "ci" / "ppu_e2e_select.py"
MODELS = ROOT / "scripts" / "ci" / "ppu_e2e_models.json"
EVAL_SCRIPT = ROOT / "scripts" / "eval" / "ppu_gsm8k_eval.py"
GOLDEN = ROOT / "tests" / "e2e" / "models" / "_golden"
MODEL_WORKFLOW = ROOT / ".github" / "workflows" / "_ppu-model-tests.yaml"
ACCURACY_WORKFLOW = ROOT / ".github" / "workflows" / "_ppu-accuracy-tests.yaml"
NIGHTLY_WORKFLOW = ROOT / ".github" / "workflows" / "ppu-accuracy-nightly.yaml"
KERNEL_PERF_WORKFLOW = ROOT / ".github" / "workflows" / "_ppu-kernel-perf.yaml"
KERNEL_PERF_LABEL_WORKFLOW = ROOT / ".github" / "workflows" / "kernel-perf-label.yaml"
PERF_REGRESSION_WORKFLOW = ROOT / ".github" / "workflows" / "perf-regression.yaml"
DEBUG_WORKFLOW = ROOT / ".github" / "workflows" / "ppu-debug.yaml"


def _load_select():
    spec = importlib.util.spec_from_file_location("ppu_e2e_select", SELECT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_evaluator():
    """Import ``ppu_gsm8k_eval`` so the catalog can be checked against it."""
    spec = importlib.util.spec_from_file_location("ppu_gsm8k_eval_catalog", EVAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sentinel = "GSM8K_DATASET_PATH" not in os.environ
    if sentinel:
        os.environ["GSM8K_DATASET_PATH"] = "/unused/gsm8k"
    try:
        spec.loader.exec_module(module)
    finally:
        if sentinel:
            del os.environ["GSM8K_DATASET_PATH"]
    return module


def _catalog() -> list[dict]:
    return json.loads(MODELS.read_text())


def _workflow(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


# --- model catalog -----------------------------------------------------------


def test_models_catalog_is_partitioned_by_category_and_contract() -> None:
    catalog = _catalog()
    assert isinstance(catalog, list) and catalog
    common = {"key", "served_name", "board", "ppu_count"}
    for entry in catalog:
        assert common <= set(entry), entry
        category = entry.get("category", "smoke")
        assert category in {"smoke", "accuracy"}
        assert "model_id" in entry and "checkpoint" not in entry
    keys = [entry["key"] for entry in catalog]
    assert len(keys) == len(set(keys)), "model keys must be unique"


def test_catalog_keeps_smoke_and_accuracy_subsets_exact() -> None:
    by_category = {
        category: {
            entry["key"]
            for entry in _catalog()
            if entry.get("category", "smoke") == category
        }
        for category in ("smoke", "accuracy")
    }
    assert by_category["smoke"] == {"qwen3.8-27b", "qwen3.8-27b-m890p"}
    assert by_category["accuracy"] == {
        "deepseek-v4-int8",
        "deepseek-v4-mxfp4",
        "minimax-m3-fp8",
        "deepseek-v4-int8-dp-ep",
        "deepseek-v4-mxfp4-dp-ep",
        "glm-5.3-mxfp4-tp4",
        "glm-5.3-flash-mxfp4-tp2",
        "kimi-k2.6-mxfp4-tp8",
        "qwen3.8-flash-next-tp4",
        "qwen3.8-flash-next-dp-ep",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("board", "OAM-810E"),
        ("model_id", "other/checkpoint"),
        ("model_key", "other_golden"),
        ("ppu_count", 4),
    ],
)
def test_scheduled_recipe_rejects_mismatched_legacy_identity(
    tmp_path, monkeypatch, field, value
) -> None:
    select = _load_select()
    catalog = _catalog()
    candidate = next(entry for entry in catalog if entry["key"] == "deepseek-v4-mxfp4")
    candidate[field] = value
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    monkeypatch.setattr(select, "CATALOG", path)
    # Validate every claim even when the selected subset excludes that key.
    selected = select.build_accuracy_matrix(catalog, "minimax-m3-fp8")["include"]
    with pytest.raises(ValueError, match="does not match.*deepseek-v4-mxfp4"):
        select.scheduled_legacy_accuracy_cases(selected)


@pytest.mark.parametrize(
    "claim,error",
    [
        ("does-not-exist", "unknown legacy accuracy case"),
        ("qwen3.8-27b", "unknown legacy accuracy case"),
        ("deepseek-v4-mxfp4-dp-ep", "does not match"),
        ("deepseek-v4-mxfp4", "claimed by"),
    ],
)
def test_scheduled_recipe_rejects_invalid_policy_claims(
    tmp_path, monkeypatch, claim, error
) -> None:
    select = _load_select()
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    monkeypatch.setattr(select, "REPO_ROOT", tmp_path)
    monkeypatch.syspath_prepend(str(SELECT.parent))
    import ppu_recipe

    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    policy_dir = tmp_path / "tests/ppu/policy/models"
    (policy_dir / "deepseek-v4-flash-dp-ep.yaml").unlink()
    path = policy_dir / "deepseek-v4-flash.yaml"
    policy = yaml.safe_load(path.read_text())
    policy["replaces_legacy_cases"] = [claim]
    if error == "claimed by":
        path = policy_dir / "second-deepseek.yaml"
    path.write_text(yaml.safe_dump(policy))
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    with pytest.raises(ValueError, match=error):
        select.scheduled_legacy_accuracy_cases(selected)


def test_scheduled_recipe_replaces_kimi_tp8_but_keeps_other_legacy() -> None:
    """The TP8 recipe claims only its own legacy case.

    Sibling cases keep running on the legacy lane until their own recipes
    land, so the nightly must drop exactly the claimed set -- no more, no
    fewer. Computing that set from the checked-in policies keeps this test
    green as other migration PRs land.
    """
    select = _load_select()
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    remaining = select.scheduled_legacy_accuracy_cases(selected)
    claimed = set()
    for path in (ROOT / "tests/ppu/policy/models").glob("*.yaml"):
        claimed.update(
            yaml.safe_load(path.read_text()).get("replaces_legacy_cases", [])
        )
    assert "kimi-k2.6-mxfp4-tp8" in claimed
    assert "kimi-k2.6-mxfp4-tp8" not in remaining
    assert remaining == [
        entry["case_id"] for entry in selected if entry["case_id"] not in claimed
    ]


def test_scheduled_recipe_restores_kimi_tp8_when_the_policy_is_removed(
    tmp_path, monkeypatch
) -> None:
    """Disabling the recipe must fall back to the full legacy schedule."""
    select = _load_select()
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    (tmp_path / "tests/ppu/policy/models/kimi-k2.6.yaml").unlink()
    monkeypatch.setattr(select, "REPO_ROOT", tmp_path)
    monkeypatch.syspath_prepend(str(SELECT.parent))
    import ppu_recipe

    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    remaining = select.scheduled_legacy_accuracy_cases(selected)
    assert "kimi-k2.6-mxfp4-tp8" in remaining


def test_scheduled_selector_retires_minimax_once_the_recipe_is_enabled() -> None:
    select = _load_select()
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    case_ids = [entry["case_id"] for entry in selected]
    # The flag-off schedule still lists every catalog case, so the fallback is
    # the untouched matrix this assertion starts from.
    assert "minimax-m3-fp8" in case_ids
    claimed = {
        case_id
        for path in (ROOT / "tests/ppu/policy/models").glob("*.yaml")
        for case_id in yaml.safe_load(path.read_text()).get("replaces_legacy_cases", [])
    }
    assert "minimax-m3-fp8" in claimed
    assert select.scheduled_legacy_accuracy_cases(selected) == [
        case_id for case_id in case_ids if case_id not in claimed
    ]


def test_scheduled_recipe_dp_ep_removes_only_its_legacy_case(
    tmp_path, monkeypatch
) -> None:
    select = _load_select()
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    remaining = select.scheduled_legacy_accuracy_cases(selected)

    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    policy_dir = tmp_path / "tests/ppu/policy/models"
    (policy_dir / "deepseek-v4-flash-dp-ep.yaml").unlink()
    monkeypatch.setattr(select, "REPO_ROOT", tmp_path)
    import ppu_recipe

    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    before_dp_ep = select.scheduled_legacy_accuracy_cases(selected)
    retired = "deepseek-v4-mxfp4-dp-ep"
    assert retired in before_dp_ep
    assert remaining == [key for key in before_dp_ep if key != retired]


@pytest.mark.parametrize(
    ("key", "board"),
    [
        ("qwen3.8-27b", "OAM-810E"),
        ("qwen3.8-27b-m890p", "ZW-M890P"),
    ],
)
def test_qwen_smoke_catalog_targets_both_boards(key: str, board: str) -> None:
    qwen = {entry["key"]: entry for entry in _catalog()}[key]
    assert qwen["model_id"] == "Qwen/Qwen3.8-27B"
    assert qwen["board"] == board
    selected = _load_select().build_matrix(_catalog(), key)["include"][0]
    assert selected["checkpoint"] == selected["model_id"]
    assert int(qwen["ppu_count"]) == 2
    assert qwen["served_name"] == "qwen3.8-27b"
    assert qwen["extra_serve_flags"] == "--trust-remote-code"


def test_scheduled_recipe_replaces_only_the_glm53_flash_legacy_case(
    tmp_path, monkeypatch
) -> None:
    select = _load_select()
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    remaining = select.scheduled_legacy_accuracy_cases(selected)
    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    (tmp_path / "tests/ppu/policy/models/glm-5.3-flash.yaml").unlink()
    monkeypatch.setattr(select, "REPO_ROOT", tmp_path)
    import ppu_recipe

    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    legacy = "glm-5.3-flash-mxfp4-tp2"
    without_flash = select.scheduled_legacy_accuracy_cases(selected)
    assert legacy in without_flash
    assert remaining == [case for case in without_flash if case != legacy]


@pytest.mark.parametrize(
    ("policy_file", "legacy_case"),
    [
        ("qwen3.8-flash-next.yaml", "qwen3.8-flash-next-tp4"),
        ("qwen3.8-flash-next-dp8-ep.yaml", "qwen3.8-flash-next-dp-ep"),
    ],
)
def test_scheduled_recipe_replaces_qwen38_flash_next_legacy_cases(
    tmp_path, monkeypatch, policy_file: str, legacy_case: str
) -> None:
    select = _load_select()
    selected = select.build_accuracy_matrix(_catalog(), "")["include"]
    remaining = select.scheduled_legacy_accuracy_cases(selected)
    claimed = {
        case_id
        for path in (ROOT / "tests/ppu/policy/models").glob("*.yaml")
        for case_id in yaml.safe_load(path.read_text()).get("replaces_legacy_cases", [])
    }
    assert legacy_case in claimed
    assert legacy_case not in remaining
    assert remaining == [
        entry["case_id"] for entry in selected if entry["case_id"] not in claimed
    ]

    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    (tmp_path / "tests/ppu/policy/models" / policy_file).unlink()
    monkeypatch.setattr(select, "REPO_ROOT", tmp_path)
    import ppu_recipe

    monkeypatch.setattr(ppu_recipe, "REPO_ROOT", tmp_path)
    restored = select.scheduled_legacy_accuracy_cases(selected)
    assert legacy_case in restored
    assert remaining == [case for case in restored if case != legacy_case]


def test_accuracy_catalog_keeps_model_ids_and_per_model_card_count() -> None:
    accuracy = {
        entry["key"]: entry for entry in _catalog() if entry["category"] == "accuracy"
    }
    assert accuracy["deepseek-v4-int8"]["model_id"] == (
        "T-HEAD/DeepSeek-V4-Flash-0731-W8A8-INT8"
    )
    assert accuracy["deepseek-v4-int8"]["board"] == "OAM-810E"
    assert accuracy["deepseek-v4-mxfp4"]["board"] == "ZW-M890P"
    # The card count handed to the container is per case, not per chip:
    # GLM-5.3 needs a TP4 prefill recipe and GLM-5.3-Flash a TP2 one, while
    # every DeepSeek/Kimi case takes all eight cards.  A DP+EP case splits
    # those cards across data parallel ranks, so this is not its TP size.
    assert accuracy["glm-5.3-mxfp4-tp4"]["ppu_count"] == 4
    assert accuracy["glm-5.3-flash-mxfp4-tp2"]["ppu_count"] == 2
    # Qwen3.8-Flash-Next keeps every card in a single tensor parallel group.
    assert accuracy["qwen3.8-flash-next-tp4"]["ppu_count"] == 4
    others = {
        key: entry["ppu_count"]
        for key, entry in accuracy.items()
        if key
        not in {
            "glm-5.3-mxfp4-tp4",
            "glm-5.3-flash-mxfp4-tp2",
            "qwen3.8-flash-next-tp4",
        }
    }
    assert set(others.values()) == {8}, others


# --- matrix selector ---------------------------------------------------------


def test_selector_defaults_to_smoke_and_legacy_entries_are_smoke() -> None:
    select = _load_select()
    matrix = select.build_matrix(_catalog(), "")
    assert [entry["key"] for entry in matrix["include"]] == [
        "qwen3.8-27b",
        "qwen3.8-27b-m890p",
    ]
    legacy = [{"key": "legacy", "checkpoint": "/tmp/model"}]
    assert select.build_matrix(legacy, "")["include"] == legacy


def test_selector_filters_smoke_without_leaking_accuracy() -> None:
    select = _load_select()
    matrix = select.build_matrix(_catalog(), "deepseek-v4-int8,qwen3.8-27b-m890p")
    assert [entry["key"] for entry in matrix["include"]] == ["qwen3.8-27b-m890p"]


def test_smoke_matrix_answers_the_default_branch_card_count_name() -> None:
    """A PR run reads its workflow files from the default branch and its
    catalog from the PR head.  The rename of the catalog's card count to
    `ppu_count` is only visible on the PR side, so the matrix has to carry the
    old name too or the PR's own smoke lane dies on an empty device count."""
    matrix = _load_select().build_matrix(_catalog(), "")
    for entry in matrix["include"]:
        assert entry["tp"] == entry["ppu_count"]


def test_accuracy_matrix_uses_only_accuracy_and_eval_keys() -> None:
    select = _load_select()
    matrix = select.build_accuracy_matrix(
        _catalog(), "deepseek-v4-mxfp4,minimax-m3-fp8"
    )
    assert matrix == {
        "include": [
            {
                "case_id": "deepseek-v4-mxfp4",
                "model_key": "deepseek_v4_mxfp4",
                "model_id": (
                    "T-HEAD/DeepSeek-V4-Flash-0731-MoE-Quant-W-MXFP4-A-MXFP4-"
                    "Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken"
                ),
                "board": "ZW-M890P",
                "ppu_count": 8,
                "server_cmd": [],
                "server_env": {},
            },
            {
                "case_id": "minimax-m3-fp8",
                "model_key": "minimax-m3-fp8",
                "model_id": ("T-HEAD/MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken"),
                "board": "ZW-M890P",
                "ppu_count": 8,
                "server_cmd": [],
                "server_env": {},
            },
        ]
    }


def test_accuracy_matrix_default_contains_every_accuracy_model() -> None:
    select = _load_select()
    matrix = select.build_accuracy_matrix(_catalog(), "")
    # Derived from the catalog so adding a case does not need a test edit; the
    # explicit set pins the weights that already have a reviewed golden.
    expected_keys = {
        entry["model_key"] for entry in _catalog() if entry["category"] == "accuracy"
    }
    assert {entry["model_key"] for entry in matrix["include"]} == expected_keys
    assert expected_keys == {
        "deepseek_v4_int8",
        "deepseek_v4_mxfp4",
        "minimax-m3-fp8",
        "glm_5_3_mxfp4",
        "glm_5_3_flash_mxfp4",
        "kimi_k2_6_mxfp4",
        "qwen3.8-flash-next",
    }


def test_accuracy_catalog_entries_declare_model_key_and_server_cmd() -> None:
    accuracy = [entry for entry in _catalog() if entry["category"] == "accuracy"]
    for entry in accuracy:
        # model_key picks the evaluator config and keys the golden file; it
        # must be present even though the catalog key is what labels a job.
        assert entry.get("model_key"), entry["key"]
        # server_cmd is opt-in: null means "use the evaluator's built-in argv".
        assert "server_cmd" in entry, entry["key"]


def test_accuracy_matrix_keeps_multiple_cases_over_one_checkpoint() -> None:
    """Two cases over one checkpoint stay distinct and keep their own argv."""
    select = _load_select()
    catalog = [
        {
            "key": "deepseek-v4-mxfp4",
            "category": "accuracy",
            "model_key": "deepseek_v4_mxfp4",
            "model_id": "T-HEAD/ckpt",
            "board": "ZW-M890P",
            "ppu_count": 8,
            "server_cmd": None,
        },
        {
            "key": "deepseek-v4-mxfp4-ep",
            "category": "accuracy",
            "model_key": "deepseek_v4_mxfp4",
            "model_id": "T-HEAD/ckpt",
            "board": "ZW-M890P",
            "ppu_count": 8,
            "server_cmd": ["vllm", "serve", "{model}", "--enable-expert-parallel"],
        },
    ]
    include = select.build_accuracy_matrix(catalog, "")["include"]
    assert [entry["case_id"] for entry in include] == [
        "deepseek-v4-mxfp4",
        "deepseek-v4-mxfp4-ep",
    ]
    # Both cases compare against the same golden, so the identity must agree.
    assert {entry["model_key"] for entry in include} == {"deepseek_v4_mxfp4"}
    assert include[0]["server_cmd"] == []
    assert include[1]["server_cmd"] == [
        "vllm",
        "serve",
        "{model}",
        "--enable-expert-parallel",
    ]


def test_every_case_server_cmd_keeps_the_readiness_contract() -> None:
    """A case argv must still let the readiness probe identify the server.

    The probe compares ``/v1/models`` ids against the run-unique served name
    and polls ``--port``; a catalog argv that forgets either flag hangs the
    job until the engine-ready timeout, so pin both here.
    """
    for entry in _catalog():
        cmd = entry.get("server_cmd") or []
        if not cmd:
            continue
        key = entry["key"]
        assert "{model}" in cmd, key
        assert "--served-model-name" in cmd, key
        served = cmd[cmd.index("--served-model-name") + 1]
        assert served == "{served_name}", key
        assert "--host" in cmd, key
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1", key
        assert "--port" in cmd, key
        assert cmd[cmd.index("--port") + 1] == "{port}", key


def test_no_accuracy_case_serves_in_eager_mode() -> None:
    """CI must measure the production path, which captures CUDA graphs.

    Eager mode would hide a graph-capture regression and shift the numbers
    every golden was recorded from.
    """
    offenders = [
        entry["key"]
        for entry in _catalog()
        if any(
            token in {"--enforce-eager", "--enforce_eager"}
            for token in (entry.get("server_cmd") or [])
        )
    ]
    assert offenders == []


def test_every_accuracy_case_pins_the_served_window() -> None:
    """Without --max-model-len the engine captures graphs for a 1M window.

    That measured 997s before the engine was even ready, so every case recipe
    pins the same 16k window this lane evaluates in.
    """
    for entry in _catalog():
        cmd = entry.get("server_cmd") or []
        if not cmd:
            continue
        key = entry["key"]
        assert "--max-model-len" in cmd, key
        assert cmd[cmd.index("--max-model-len") + 1] == "16384", key


def test_builtin_argv_also_pins_the_served_window() -> None:
    """Cases that leave server_cmd null fall back to the built-in argv."""
    evaluator = _load_evaluator()
    assert evaluator.DEFAULT_MAX_MODEL_LEN == 16384


def test_accuracy_matrix_forwards_server_env() -> None:
    select = _load_select()
    catalog = [
        {
            "key": "dp-ep",
            "category": "accuracy",
            "model_key": "deepseek_v4_mxfp4",
            "model_id": "T-HEAD/ckpt",
            "board": "ZW-M890P",
            "ppu_count": 8,
            "server_env": {"VLLM_ENGINE_READY_TIMEOUT_S": "6000"},
        },
        {
            "key": "plain",
            "category": "accuracy",
            "model_key": "minimax-m3-fp8",
            "model_id": "T-HEAD/ckpt2",
            "board": "ZW-M890P",
            "ppu_count": 8,
        },
    ]
    by_case = {
        entry["case_id"]: entry
        for entry in select.build_accuracy_matrix(catalog, "")["include"]
    }
    assert by_case["dp-ep"]["server_env"] == {"VLLM_ENGINE_READY_TIMEOUT_S": "6000"}
    # Absent means "inherit", which must serialise as an empty object so the
    # workflow can toJSON() it without a null branch.
    assert by_case["plain"]["server_env"] == {}


def test_accuracy_catalog_resolves_against_the_evaluator_configs() -> None:
    """Every case must name a model_key the evaluator knows, for that model."""
    evaluator = _load_evaluator()
    configs = evaluator.MODEL_CONFIGS
    board_to_chip = {"OAM-810E": "810e", "ZW-M890P": "890p"}
    accuracy = [entry for entry in _catalog() if entry["category"] == "accuracy"]
    assert accuracy
    for entry in accuracy:
        key = entry["key"]
        assert entry["model_key"] in configs, key
        config = configs[entry["model_key"]]
        # One weight, one config: the id may not drift between the two.
        assert config["model_id"] == entry["model_id"], key
        assert config["served_name"] == entry["served_name"], key
        # A config may leave ``chip``/``ppu_count`` implicit and take the
        # defaults.  The default is the card count of the single-process
        # recipe; a DP+EP case asks for as many cards as it has data parallel
        # ranks, so the case may exceed it.
        chip = config.get("chip") or evaluator.DEFAULT_CHIP
        assert chip == board_to_chip[entry["board"]], key
        expected = config.get("ppu_count") or evaluator.tensor_parallel_for_chip(chip)
        cmd = entry.get("server_cmd") or []
        dp = 1
        if "--data-parallel-size" in cmd:
            dp = int(cmd[cmd.index("--data-parallel-size") + 1])
        assert int(entry["ppu_count"]) == max(expected, dp), key


def _recipe_golden_contracts() -> dict[str, dict[str, object]]:
    import yaml

    select = _load_select()
    contracts: dict[str, dict[str, object]] = {}
    for entry, _replaces, resolved in select._recipe_entries("", "model_sanity"):
        policy = yaml.safe_load((ROOT / entry["policy_path"]).read_text())
        stages = policy["tiers"]["model_sanity"]["stages"]
        eval_stage = next(st for st in stages if st["kind"] == "evalscope")
        contracts[resolved["golden_model_key"]] = {
            "model_id": resolved["hf_model_id"],
            "generation_config": dict(eval_stage["generation"]),
        }
    return contracts


def test_committed_goldens_describe_their_own_checkpoint() -> None:
    """A hand-written golden must still be a valid schema-v2 record.

    The gate trusts the score in these files, so a typo in the checkpoint tail
    or a stale tolerance would silently mis-score the nightly.
    """
    evaluator = _load_evaluator()
    configs = {**_recipe_golden_contracts(), **evaluator.MODEL_CONFIGS}
    files = sorted(GOLDEN.glob("accuracy_*.json"))
    assert files, "no committed golden found"
    for path in files:
        golden = json.loads(path.read_text())
        model_key = golden["model"]
        assert model_key in configs, path.name
        assert path.name == f"accuracy_{model_key}_{golden['chip']}.json"
        assert golden["schema_version"] == 2, path.name
        assert golden["benchmark"] == "gsm8k", path.name
        assert golden["tolerance"] == {"mode": "band", "abs": 0.02}, path.name
        expected = golden["dataset"]["num_expected"]
        assert expected == 1319, path.name
        # ``score_num`` is the correct-answer count behind the score.
        assert golden["score_num"] == round(golden["score"] * expected), path.name
        # checkpoint_tail is what the identity gate compares against the run.
        # The lane serves by Hugging Face id, so the tail is that id's last
        # two segments -- i.e. the whole "<org>/<name>" string.
        model_id = configs[model_key]["model_id"]
        assert golden["checkpoint"] == model_id, path.name
        assert golden["checkpoint_tail"] == model_id, path.name


def test_describe_serving_reads_the_layout_off_the_argv() -> None:
    """A DP+EP recipe must not be recorded as tensor parallel 8.

    The layout only exists in the per-case argv, so anything derived from
    ``MODEL_CONFIGS`` would publish a parallel size no process ever used.
    """
    evaluator = _load_evaluator()
    layout = evaluator.describe_serving(
        [
            "vllm",
            "serve",
            "T-HEAD/ckpt",
            "--data-parallel-size",
            "8",
            "--enable-expert-parallel",
            "--gpu-memory-utilization",
            "0.9",
            "--max-model-len",
            "16384",
        ],
        ppu_count=8,
    )
    assert layout == {
        "ppu_count": 8,
        "tensor_parallel_size": 1,
        "data_parallel_size": 8,
        "enable_expert_parallel": True,
        "gpu_memory_utilization": 0.9,
        "max_model_len": 16384,
        "seed": evaluator.DEFAULT_SEED,
    }


def test_describe_serving_accepts_the_equals_form_and_records_an_unset_window() -> None:
    """``--flag=value`` is valid argv; an unset window stays visibly unset."""
    evaluator = _load_evaluator()
    layout = evaluator.describe_serving(
        ["vllm", "serve", "ckpt", "--tensor-parallel-size=4"], ppu_count=4
    )
    assert layout["tensor_parallel_size"] == 4
    assert layout["data_parallel_size"] == 1
    assert layout["max_model_len"] is None


def test_committed_goldens_report_the_recipe_that_produced_them() -> None:
    """``serving`` has to stay a real layout, not a copy of the defaults."""
    required = {
        "ppu_count",
        "tensor_parallel_size",
        "data_parallel_size",
        "enable_expert_parallel",
        "gpu_memory_utilization",
        "max_model_len",
        "seed",
    }
    for path in sorted(GOLDEN.glob("accuracy_*.json")):
        serving = json.loads(path.read_text())["serving"]
        assert set(serving) == required, path.name
        # Cards asked for can never be fewer than the parallelism they host.
        assert serving["ppu_count"] >= serving["tensor_parallel_size"], path.name
        assert serving["ppu_count"] >= serving["data_parallel_size"], path.name


def test_committed_goldens_carry_the_weight_sampling_contract() -> None:
    """A golden is only comparable under the contract it was measured in.

    The block is keyed on the weights, so every case over one checkpoint has
    to produce the same one -- that is what lets the DP+EP case gate against
    the baseline the plain case established.
    """
    evaluator = _load_evaluator()
    configs = {**_recipe_golden_contracts(), **evaluator.MODEL_CONFIGS}
    for path in sorted(GOLDEN.glob("accuracy_*.json")):
        golden = json.loads(path.read_text())
        contract = configs[golden["model"]]["generation_config"]
        assert golden["generation"] == contract, path.name
        # Below the served window: see the budget test in the readiness suite.
        assert contract["max_tokens"] < evaluator.DEFAULT_MAX_MODEL_LEN, path.name


def test_every_model_config_declares_one_output_budget() -> None:
    """``max_tokens`` is uniform, so a timeout means a bad answer, not luck."""
    evaluator = _load_evaluator()
    assert evaluator.DEFAULT_MAX_TOKENS == 10240
    assert evaluator.DEFAULT_MAX_MODEL_LEN == 16384
    for key, config in evaluator.MODEL_CONFIGS.items():
        generation = config["generation_config"]
        assert generation["max_tokens"] == evaluator.DEFAULT_MAX_TOKENS, key
        assert 0.0 <= generation["temperature"] <= 2.0, key
        assert 0.0 < generation["top_p"] <= 1.0, key


def test_sibling_cases_over_one_weight_share_the_contract() -> None:
    """deepseek-v4-mxfp4 and its DP+EP twin must not diverge."""
    evaluator = _load_evaluator()
    cases = [
        entry
        for entry in _catalog()
        if entry.get("category") == "accuracy"
        and entry["model_key"] == "deepseek_v4_mxfp4"
    ]
    assert len(cases) >= 2
    contracts = {
        json.dumps(
            evaluator.MODEL_CONFIGS[entry["model_key"]]["generation_config"],
            sort_keys=True,
        )
        for entry in cases
    }
    assert len(contracts) == 1


def test_accuracy_catalog_checkpoints_have_goldens() -> None:
    covered = {
        json.loads(path.read_text())["model"] for path in GOLDEN.glob("accuracy_*.json")
    }
    catalog_keys = {
        entry["model_key"] for entry in _catalog() if entry["category"] == "accuracy"
    }
    assert catalog_keys <= covered
    extra = covered - catalog_keys
    if extra:
        select = _load_select()
        recipe_keys = {
            item["golden_model_key"]
            for item in select.build_recipe_matrix("", "model_sanity")["include"]
        }
        assert extra <= recipe_keys


def test_glm_flash_890p_golden_uses_a_logical_dataset_id() -> None:
    record = json.loads((GOLDEN / "accuracy_glm_5_3_flash_mxfp4_890p.json").read_text())
    assert record["dataset"]["dataset_id"] == "gsm8k@2026-11"
    assert record["dataset"]["num_expected"] == 1319
    assert record["tolerance"] == {"mode": "band", "abs": 0.02}
    assert (
        round(record["score"] * record["dataset"]["num_expected"])
        == record["score_num"]
    )


def test_accuracy_matrix_rejects_entry_without_model_key() -> None:
    select = _load_select()
    catalog = [
        {
            "key": "no-model-key",
            "category": "accuracy",
            "model_id": "T-HEAD/ckpt",
            "board": "ZW-M890P",
            "ppu_count": 8,
        }
    ]
    with pytest.raises(ValueError, match="missing 'model_key'"):
        select.build_accuracy_matrix(catalog, "")


def test_selector_rejects_unknown_key() -> None:
    with pytest.raises(ValueError, match="unknown model key"):
        _load_select().build_matrix(_catalog(), "does-not-exist")


def test_selector_cli_emits_separate_smoke_and_accuracy_outputs() -> None:
    result = subprocess.run(
        ["python3", str(SELECT), ""],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in result.stdout.splitlines())
    smoke = json.loads(outputs["matrix"])
    accuracy = json.loads(outputs["accuracy_matrix"])
    catalog = _catalog()
    assert len(smoke["include"]) == sum(
        1 for entry in catalog if entry.get("category", "smoke") == "smoke"
    )
    assert len(accuracy["include"]) == sum(
        1 for entry in catalog if entry.get("category") == "accuracy"
    )


# --- scripts -----------------------------------------------------------------


@pytest.mark.parametrize("script", [SMOKE, ACCURACY, RUNTIME])
def test_e2e_shell_scripts_have_valid_bash_syntax(script: Path) -> None:
    result = subprocess.run(
        ["bash", "-n", str(script)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_smoke_script_preserves_required_e2e_contract() -> None:
    text = SMOKE.read_text()
    for marker in (
        "set -Eeuo pipefail",
        "--no-deps",
        "--force-reinstall",
        "from vllm_sail import collect_env",
        "vllm serve",
        "/v1/chat/completions",
        "Application startup complete",
        "kill -0",
        "ppu-smi",
        "check_vllm_compatibility(force=True, strict=True)",
        "ppu_wheel_manifest.py",
    ):
        assert marker in text, marker


def test_smoke_resolves_model_id_only_from_offline_hf_cache() -> None:
    text = SMOKE.read_text()
    assert 'MODEL_ID="${MODEL_ID:?MODEL_ID is required}"' in text
    assert 'HF_HOME="${HF_HOME:?HF_HOME is required}"' in text
    assert "local_files_only=True" in text
    assert "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1" in text
    assert "snapshot_download(repo_id=sys.argv[1]" in text


def test_accuracy_script_uses_writable_results_with_read_only_source() -> None:
    text = ACCURACY.read_text()
    assert '--golden-dir "${RESULTS_DIR}/golden"' in text
    assert "cd /tmp" in text
    assert "unset PYTHONPATH" in text
    assert 'cp -fv "${wheel_so[@]}" "${ROOT_DIR}/vllm_sail/"' not in text
    assert 'python "${ROOT_DIR}/scripts/eval/ppu_gsm8k_eval.py"' in text
    # A repo missing from the offline cache must fail before the server boots
    # instead of twelve minutes into engine startup.
    probe = "snapshot_download(repo_id=sys.argv[1]"
    assert probe in text
    assert "local_files_only=True" in text
    assert text.index(probe) < text.index(
        'python "${ROOT_DIR}/scripts/eval/ppu_gsm8k_eval.py"'
    )


def test_accuracy_script_seeds_reviewed_goldens_into_the_writable_tree() -> None:
    """Without the seed every run reports "created" and never compares."""
    text = ACCURACY.read_text()
    seed = 'GOLDEN_SEED_DIR="${GOLDEN_SEED_DIR:-/source/tests/e2e/models/_golden}"'
    assert seed in text
    # The checked-out source is mounted read-only, so the copy must land in
    # RESULTS_DIR and the evaluator must read the copy.
    assert 'cp -f "${golden}" "${golden_dir}/"' in text
    assert text.index(seed) < text.index('--golden-dir "${RESULTS_DIR}/golden"')
    assert "threshold-only run" in text


def test_runtime_wrapper_exposes_accuracy_mode_and_environment() -> None:
    text = RUNTIME.read_text()
    assert "pin-ut|model-test|model-accuracy|kernel-perf" in text
    assert 'container_ci_dir="/source/scripts/ci"' in text
    assert '"${container_ci_dir}/ppu_e2e_accuracy.sh"' in text
    for marker in (
        "HF_HOME",
        "HF_HUB_OFFLINE=1",
        "GSM8K_DATASET_PATH",
        "MODEL_KEY",
        "RESULTS_DIR=/artifacts",
    ):
        assert marker in text


def test_evaluator_requires_dataset_environment_without_hardcoded_paths() -> None:
    text = (ROOT / "scripts" / "eval" / "ppu_gsm8k_eval.py").read_text()
    assert "GSM8K_DATASET_PATH environment variable is required" in text
    assert "/ppusw/" not in text
    assert "/nas_aisw/" not in text


# --- workflows ---------------------------------------------------------------


def test_model_workflow_is_call_only_and_uses_docker_runner() -> None:
    workflow = _workflow(MODEL_WORKFLOW)
    assert set(workflow[True]) == {"workflow_call"}
    assert workflow["jobs"]["prepare"]["runs-on"] == "ubuntu-latest"
    e2e = workflow["jobs"]["e2e"]
    assert e2e["runs-on"] == "sail-cluster"
    assert e2e["container"] == {"image": "ghcr.io/actions/actions-runner:latest"}
    import re

    cluster = next(
        step
        for step in e2e["steps"]
        if step.get("uses", "").startswith("t-head/ci-infra/cluster-run@")
    )
    assert re.fullmatch(r"t-head/ci-infra/cluster-run@[0-9a-f]{40}", cluster["uses"])
    assert cluster["with"]["namespace"] == "ppu-sched"
    assert cluster["with"]["node_selector"] == "board-type=ZW-M890P"
    assert cluster["with"]["log_dir"] == "${{ steps.runtime.outputs.log_dir }}"
    assert 'ppu_k8s_pod_entrypoint.sh" model-test' in cluster["with"]["command"]
    assert "ppu-scheduler-action" not in MODEL_WORKFLOW.read_text()


@pytest.mark.parametrize(
    ("filename", "event", "expected"),
    [
        ("_ppu-model-tests.yaml", "workflow_call", "qwen3.8-27b-m890p"),
        ("ppu-debug.yaml", "workflow_dispatch", "qwen3.8-27b-m890p"),
    ],
)
def test_smoke_workflow_defaults_target_available_m890_runner(
    filename: str, event: str, expected: str
) -> None:
    config = _workflow(MODEL_WORKFLOW.parent / filename)
    models = config[True][event]["inputs"]["models"]["default"]
    assert models == expected
    matrix = _load_select().build_matrix(_catalog(), models)
    assert [(entry["key"], entry["board"]) for entry in matrix["include"]] == [
        ("qwen3.8-27b-m890p", "ZW-M890P")
    ]


def test_accuracy_workflow_is_call_only_and_uses_docker_runner() -> None:
    workflow = _workflow(ACCURACY_WORKFLOW)
    assert workflow["name"] == "PPU accuracy tests"
    assert set(workflow[True]) == {"workflow_call"}
    assert set(workflow["jobs"]) == {"prepare", "accuracy"}
    assert workflow["jobs"]["prepare"]["runs-on"] == "ubuntu-latest"
    accuracy = workflow["jobs"]["accuracy"]
    assert accuracy["runs-on"] == "8-ppu-m890p"
    assert "container" not in accuracy
    text = ACCURACY_WORKFLOW.read_text()
    assert 'ppu_runtime_container.sh" model-accuracy' in text
    assert "ppu-scheduler-action" not in text
    assert text.count("actions/download-artifact@v4") == 1


def test_accuracy_entrypoints_are_the_manual_debug_and_the_nightly_runs() -> None:
    debug = _workflow(DEBUG_WORKFLOW)
    assert set(debug[True]) == {"workflow_dispatch"}
    inputs = debug[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "build_run_id",
        "wheel_source_sha",
        "target",
        "models",
        "accuracy_models",
    }
    assert "accuracy-tests" in inputs["target"]["options"]
    assert "kernel-perf" in inputs["target"]["options"]
    assert debug["jobs"]["accuracy-tests"]["uses"] == (
        "./.github/workflows/_ppu-accuracy-tests.yaml"
    )

    nightly = _workflow(NIGHTLY_WORKFLOW)
    assert set(nightly[True]) == {"workflow_dispatch", "schedule"}
    assert nightly[True]["schedule"] == [{"cron": "0 16 * * *"}]
    assert set(nightly["jobs"]["accuracy"]["with"]) >= {
        "build_run_id",
        "models",
        "pr_head_sha",
        "wheel_source_sha",
    }
    assert nightly["jobs"]["accuracy"]["uses"] == (
        "./.github/workflows/_ppu-accuracy-tests.yaml"
    )

    assert debug["jobs"]["kernel-perf"]["uses"] == (
        "./.github/workflows/_ppu-kernel-perf.yaml"
    )

    # kernel-perf is no longer part of the per-PR gate.
    automatic = (ROOT / ".github/workflows/ppu-build-and-test.yaml").read_text()
    assert "_ppu-accuracy-tests.yaml" not in automatic
    assert "model-accuracy" not in automatic
    assert "_ppu-kernel-perf.yaml" not in automatic


def test_nightly_select_step_labels_jobs_with_the_case_id() -> None:
    """The select step must key on case_id, not on the shared model_key.

    Two cases over one checkpoint share a model_key, so a model_key-keyed
    mapping collapses them into one matrix row and the other case silently
    never runs.
    """
    text = NIGHTLY_WORKFLOW.read_text()
    assert 'legacy_cases = [entry["case_id"] for entry in selected]' in text
    assert '{"model": case_id} for case_id in legacy_cases' in text
    assert "ACCURACY_MODEL_KEYS" not in text


def test_accuracy_nightly_is_serial_and_wheel_sourced_from_the_build_commit() -> None:
    nightly = _workflow(NIGHTLY_WORKFLOW)
    accuracy = nightly["jobs"]["accuracy"]
    # Every lane needs all eight devices and the runtime wrapper holds an
    # exclusive lock, so a parallel matrix would abort instead of queueing.
    assert accuracy["strategy"]["max-parallel"] == 1
    assert accuracy["strategy"]["fail-fast"] is False
    assert accuracy["strategy"]["matrix"] == (
        "${{ fromJson(needs.select.outputs.matrix) }}"
    )
    # The nightly builds its own wheels, so github.sha is both the source
    # checkout and the commit whose artifact names carry this run.
    assert nightly["jobs"]["build"]["uses"] == (
        "./.github/workflows/ppu-build-and-test.yaml"
    )
    assert nightly["jobs"]["build"]["with"] == {
        "pr_head_sha": "${{ needs.select.outputs.target_sha }}",
        "skip_device_tests": True,
        "runtime_version": "${{ needs.select.outputs.version }}",
    }
    assert accuracy["needs"] == ["build", "select", "resolve-image"]
    # Checkout and wheels must describe the same SAIL tree when building wheels.
    assert accuracy["with"]["pr_head_sha"] == "${{ needs.select.outputs.target_sha }}"
    assert accuracy["with"]["wheel_source_sha"] == (
        "${{ !inputs.skip_wheel_build && needs.select.outputs.target_sha || '' }}"
    )
    assert accuracy["with"]["build_run_id"] == (
        "${{ !inputs.skip_wheel_build && github.run_id || '' }}"
    )
    assert accuracy["with"]["pr_mode"] is False
    # The accuracy work runs inside the reusable call, not on a hosted shell.
    assert "runs-on" not in accuracy
    text = NIGHTLY_WORKFLOW.read_text()
    # Each case must reach the reusable workflow with one catalog key.
    catalog = _catalog()
    matrix = _load_select().build_accuracy_matrix(catalog, "")
    assert len(matrix["include"]) == sum(
        1 for entry in catalog if entry.get("category") == "accuracy"
    )
    assert "models: ${{ matrix.model }}" in text


def test_workflows_pull_wheels_by_run_id_and_keep_python_frontend() -> None:
    for path in (MODEL_WORKFLOW, ACCURACY_WORKFLOW):
        text = path.read_text()
        assert "build_run_id:" in text
        assert "actions/download-artifact@v4" in text
        assert "run-id: ${{ inputs.build_run_id }}" in text
        assert "ppu-wheels-${{ inputs.build_run_id }}" in text
        assert "VLLM_VERSION=" not in text
    smoke_text = SMOKE.read_text()
    assert "VLLM_USE_RUST_FRONTEND=0" in smoke_text
    assert "VLLM_USE_RUST_BENCH=0" in smoke_text


def test_kernel_perf_label_workflow_structure() -> None:
    """kernel-perf-label.yaml triggers independently via the kernel-perf label."""
    workflow = _workflow(KERNEL_PERF_LABEL_WORKFLOW)
    assert workflow["name"] == "Kernel Perf Gate"
    assert set(workflow[True]) == {"pull_request"}
    pr = workflow[True]["pull_request"]
    assert set(pr["types"]) == {"labeled", "synchronize", "reopened"}

    # Fresh-build design: build + kernel-perf (no resolve-build)
    assert set(workflow["jobs"]) == {"build", "kernel-perf"}

    build = workflow["jobs"]["build"]
    # Build job is a reusable workflow call to _ppu-build.yaml
    assert build["uses"] == "./.github/workflows/_ppu-build.yaml"
    # Guard: label + not draft + correct label on labeled event
    assert "kernel-perf" in build["if"]
    assert "!github.event.pull_request.draft" in build["if"]
    assert "github.event.label.name == 'kernel-perf'" in build["if"]
    # Build checks out and packages the PR head
    assert build["with"]["pr_head_sha"] == ("${{ github.event.pull_request.head.sha }}")

    kp = workflow["jobs"]["kernel-perf"]
    assert kp["needs"] == "build"
    assert kp["uses"] == "./.github/workflows/_ppu-kernel-perf.yaml"
    assert kp["with"]["pr_mode"] is True
    assert kp["with"]["pr_head_sha"] == ("${{ github.event.pull_request.head.sha }}")
    # build_run_id uses the caller's own run_id (fresh build, not external)
    assert kp["with"]["build_run_id"] == "${{ github.run_id }}"
    assert kp["with"]["wheel_source_sha"] == (
        "${{ github.event.pull_request.head.sha }}"
    )

    # This workflow is NOT part of ppu-build-and-test gate
    gate_text = (ROOT / ".github/workflows/ppu-build-and-test.yaml").read_text()
    assert "kernel-perf-label" not in gate_text


def test_weekly_perf_builds_current_commit_and_never_resolves_old_runs() -> None:
    workflow = _workflow(PERF_REGRESSION_WORKFLOW)
    assert set(workflow[True]) == {"workflow_dispatch", "schedule"}
    assert workflow[True]["schedule"] == [{"cron": "0 20 * * 1"}]
    dispatch_inputs = (workflow[True]["workflow_dispatch"] or {}).get("inputs") or {}
    assert "build_run_id" not in dispatch_inputs
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    assert workflow["cache-mode"] == "none"
    assert set(workflow["jobs"]) == {"build", "perf"}

    build = workflow["jobs"]["build"]
    assert build["uses"] == "./.github/workflows/_ppu-build.yaml"
    assert build["with"] == {"pr_head_sha": "${{ github.sha }}"}

    perf = workflow["jobs"]["perf"]
    assert perf["needs"] == "build"
    assert perf["uses"] == "./.github/workflows/_ppu-kernel-perf.yaml"
    assert perf["permissions"] == {"contents": "read", "actions": "read"}
    assert perf["with"] == {
        "pr_mode": False,
        "pr_head_sha": "${{ github.sha }}",
        "build_run_id": "${{ github.run_id }}",
        "wheel_source_sha": "${{ github.sha }}",
    }

    text = PERF_REGRESSION_WORKFLOW.read_text()
    assert "ppu-build-and-test.yaml/runs" not in text
    assert "api.github.com" not in text
    assert "latest successful" not in text
    assert "k8s-runner-group-cpu-thead" not in text
    assert "ppu-scheduler-action" not in text


def test_kernel_perf_workflow_is_call_only_and_uses_docker_runner() -> None:
    workflow = _workflow(KERNEL_PERF_WORKFLOW)
    assert workflow["name"] == "PPU kernel performance"
    assert set(workflow[True]) == {"workflow_call"}
    assert set(workflow["jobs"]) == {"kernel-perf"}
    kp = workflow["jobs"]["kernel-perf"]
    assert kp["runs-on"] == "8-ppu-m890p"
    assert kp["timeout-minutes"] == 60
    assert "container" not in kp
    inputs = workflow[True]["workflow_call"]["inputs"]
    assert inputs["wheel_source_sha"]["required"] is True
    assert inputs["wheel_source_sha"]["type"] == "string"
    runtime = next(
        step
        for step in kp["steps"]
        if "ppu_runtime_container.sh" in step.get("run", "")
    )
    assert runtime["env"]["PPU_CI_WHEEL_SOURCE_SHA"] == "${{ inputs.wheel_source_sha }}"
    text = KERNEL_PERF_WORKFLOW.read_text()
    assert 'ppu_runtime_container.sh" kernel-perf' in text
    assert "ppu-scheduler-action" not in text


def test_runtime_container_kernel_perf_mode() -> None:
    text = RUNTIME.read_text()
    assert "kernel-perf)" in text
    assert "/source/scripts/ci/perf_regression.sh" in text
    # kernel-perf mode injects SUITE and does not require MODEL_PATH/HF_HOME
    lines = text.split("\n")
    in_kernel_block = False
    kernel_block = []
    for line in lines:
        if line.strip() == "kernel-perf)":
            in_kernel_block = True
        elif in_kernel_block and line.strip() == ";;":
            break
        elif in_kernel_block:
            kernel_block.append(line)
    kernel_text = "\n".join(kernel_block)
    assert "SUITE" in kernel_text
    assert "TEST_PATH=tests/e2e/perf/test_kernel_perf.py" in kernel_text
    assert "RESULTS_DIR=/artifacts" in kernel_text
    assert "BASELINE_ROOT=/source/tests/e2e/perf/baselines" in kernel_text
    assert "BASELINE_OUTPUT_ROOT=/artifacts/baselines" in kernel_text
    assert "perf_regression.sh" in kernel_text
    assert "MODEL_PATH" not in kernel_text
    assert "HF_HOME" not in kernel_text
    assert "GSM8K_DATASET_PATH" not in kernel_text


def test_fast_sanity_pr_default_tiering_and_explicit_override() -> None:
    select = _load_select()
    default_keys = [
        item["key"]
        for item in select.build_recipe_matrix("", "fast_sanity", pr_default=True)[
            "include"
        ]
    ]
    all_keys = [
        item["key"]
        for item in select.build_recipe_matrix("", "fast_sanity", include_all=True)[
            "include"
        ]
    ]
    assert len(default_keys) == 11
    assert len(all_keys) == 22
    assert default_keys == [
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "deepseek-v4.1-flash",
        "glm-5.3",
        "glm-5.3-flash",
        "kimi-k2.6",
        "minimax-m3",
        "minimax-m3.1-flash",
        "qwen3.8-27b",
        "qwen3.8-flash-next",
        "step-5-preview",
    ] or set(default_keys) == {
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "deepseek-v4.1-flash",
        "glm-5.3",
        "glm-5.3-flash",
        "kimi-k2.6",
        "minimax-m3",
        "minimax-m3.1-flash",
        "qwen3.8-27b",
        "qwen3.8-flash-next",
        "step-5-preview",
    }
    assert (
        select.build_recipe_matrix("all", "fast_sanity")["include"]
        == (select.build_recipe_matrix("", "fast_sanity", include_all=True)["include"])
    )
    explicit = [
        item["key"]
        for item in select.build_recipe_matrix(
            "glm-5.3-decode,minimax-m3-mxfp4-dp-ep", "fast_sanity"
        )["include"]
    ]
    assert explicit == ["glm-5.3-decode", "minimax-m3-mxfp4-dp-ep"]
    # model_sanity (Nightly) is unaffected by fast_sanity pr_default.
    nightly_keys = {
        item["key"]
        for item in select.build_recipe_matrix("", "model_sanity")["include"]
    }
    assert "minimax-m3-mxfp4" in nightly_keys
    assert "qwen3.8-flash-next-dp8-ep" in nightly_keys


@pytest.mark.parametrize(
    ("changed_files", "expected_keys"),
    [
        (
            [
                "tests/ppu/policy/models/glm-5.3-decode.yaml",
                "tests/ppu/README.md",
                "tests/ut/test_ppu_recipe.py",
                ".github/CODEOWNERS",
            ],
            ["glm-5.3-decode"],
        ),
        (
            [
                "./tests/ppu/policy/models/glm-5.3-decode.yaml",
                "./.github/CODEOWNERS",
                ".github/release.yml",
                ".github/workflows/recipe-validate.yaml",
                ".agents/skills/foo.md",
                "scripts/ci/ppu_notify_summary.py",
                "tests/e2e/models/_golden/.gitignore",
                "tests/ut/fixtures/evalscope_1_14_1_gsm8k_report_v2.json",
                "tools/render_env_docs.py",
                "vllm_sail/patch/README.md",
            ],
            ["glm-5.3-decode"],
        ),
        (
            ["tests/ppu/recipes/zai-org/GLM-5.3.yaml"],
            ["glm-5.3-decode", "glm-5.3"],
        ),
        (
            ["tests/e2e/models/_golden/accuracy_qwen3.8-flash-next_890p.json"],
            ["qwen3.8-flash-next-dp8-ep", "qwen3.8-flash-next"],
        ),
        (
            ["tests/ppu/policy/probes/qwen3.8-27b-tp1.yaml"],
            ["qwen3.8-27b"],
        ),
        (
            ["tests/ppu/recipes/moonshotai/Kimi-K3.1.yaml"],
            [],
        ),
    ],
)
def test_fast_sanity_asset_only_pr_prunes_unrelated_models(
    changed_files: list[str], expected_keys: list[str]
) -> None:
    select = _load_select()
    selected = [
        item["key"]
        for item in select.build_recipe_matrix(
            "", "fast_sanity", changed_files=changed_files
        )["include"]
    ]
    assert selected == expected_keys


def test_fast_sanity_code_pr_wakes_model_specific_derived_policies() -> None:
    select = _load_select()
    default_set = {
        item["key"]
        for item in select.build_recipe_matrix("", "fast_sanity", pr_default=True)[
            "include"
        ]
    }
    generic = {
        item["key"]
        for item in select.build_recipe_matrix(
            "", "fast_sanity", changed_files=["vllm_sail/platform.py"]
        )["include"]
    }
    assert generic == default_set

    for path in (
        "vllm_sail/models/deepseek_v41/engram.py",
        "vllm_sail/patch/bugfix/deepseek_v41_replay_padding.py",
    ):
        dsv41 = {
            item["key"]
            for item in select.build_recipe_matrix(
                "",
                "fast_sanity",
                changed_files=[path],
            )["include"]
        }
        assert dsv41 == default_set | {"deepseek-v4.1-flash-decode"}
        assert "deepseek-v4-flash-dp-ep" not in dsv41

    minimax = {
        item["key"]
        for item in select.build_recipe_matrix(
            "",
            "fast_sanity",
            changed_files=["vllm_sail/models/minimax_m3_msa/attention.py"],
        )["include"]
    }
    assert minimax == default_set | {
        "minimax-m3-dp-ep",
        "minimax-m3-mxfp4",
        "minimax-m3-mxfp4-dp-ep",
        "minimax-m3.1-flash-decode",
    }

    for path in (
        "vllm_sail/models/glm5_next/ops/kpool_quant.py",
        "vllm_sail/patch/bugfix/glm5_next_int8_mla_dequant.py",
    ):
        glm = {
            item["key"]
            for item in select.build_recipe_matrix(
                "",
                "fast_sanity",
                changed_files=[path],
            )["include"]
        }
        assert glm == default_set | {
            "glm-5.3-decode",
            "glm-5.3-flash-decode",
            "glm-5.3-flash-dp-ep",
        }


@pytest.mark.parametrize(
    "path",
    [
        "vllm_sail/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py",
        "vllm_sail/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py",
        "vllm_sail/patch/enhancement/deepep.py",
        "vllm_sail/patch/enhancement/residual/all2all_deepep_shrink.py",
        "csrc/plugin/libtorch_stable/moe/ep_scatter_kernels.hg",
    ],
)
def test_shared_ep_changes_wake_dp_ep_fast_sanity(path: str) -> None:
    select = _load_select()
    core = {
        row["key"]
        for row in select.build_recipe_matrix(
            "", changed_files=["vllm_sail/platform.py"]
        )["include"]
    }
    selected = {
        row["key"]
        for row in select.build_recipe_matrix("", changed_files=[path])["include"]
    }
    assert selected == core | {
        "deepseek-v4-flash-dp-ep",
        "deepseek-v4.1-flash-decode",
        "glm-5.3-flash-dp-ep",
        "minimax-m3-dp-ep",
        "minimax-m3-mxfp4-dp-ep",
        "minimax-m3.1-flash-decode",
        "qwen3.8-flash-next-dp8-ep",
    }


def test_selector_cli_recipes_flags(tmp_path: Path) -> None:
    changed = tmp_path / "changed.txt"
    changed.write_text(
        "tests/ppu/policy/models/deepseek-v4-flash-dp-ep.yaml\n",
        encoding="utf-8",
    )
    res_changed = subprocess.run(
        [
            sys.executable,
            str(SELECT),
            "--recipes",
            "",
            "fast_sanity",
            "--changed-files-file",
            str(changed),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_changed = json.loads(res_changed.stdout.removeprefix("recipe_matrix="))
    assert [row["key"] for row in payload_changed["include"]] == [
        "deepseek-v4-flash-dp-ep"
    ]

    res_all = subprocess.run(
        [sys.executable, str(SELECT), "--recipes", "", "fast_sanity", "--include-all"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_all = json.loads(res_all.stdout.removeprefix("recipe_matrix="))
    assert len(payload_all["include"]) == 22

    # During rollout, /ci run uses the default branch workflow with the PR selector.
    legacy_argv = [sys.executable, str(SELECT), "--recipes", "", "fast_sanity"]
    assert subprocess.check_output(legacy_argv, text=True) == res_all.stdout
    core_output = subprocess.check_output([*legacy_argv, "--pr-default"], text=True)
    assert len(json.loads(core_output.removeprefix("recipe_matrix="))["include"]) == 11

    res_bad = subprocess.run(
        [sys.executable, str(SELECT), "--recipes", "", "fast_sanity", "--unknown-flag"],
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode == 1
    assert "unknown --recipes option" in res_bad.stderr

    res_missing_arg = subprocess.run(
        [
            sys.executable,
            str(SELECT),
            "--recipes",
            "",
            "fast_sanity",
            "--changed-files-file",
        ],
        capture_output=True,
        text=True,
    )
    assert res_missing_arg.returncode == 1
    assert "--changed-files-file requires a file path" in res_missing_arg.stderr
