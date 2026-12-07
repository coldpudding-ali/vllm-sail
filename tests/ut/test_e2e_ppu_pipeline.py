# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts" / "ci" / "ppu_e2e_smoke.sh"
RUNTIME = ROOT / "scripts" / "ci" / "ppu_runtime_container.sh"
SELECT = ROOT / "scripts" / "ci" / "ppu_e2e_select.py"
MODELS = ROOT / "scripts" / "ci" / "ppu_e2e_models.json"
EVAL_SCRIPT = ROOT / "scripts" / "eval" / "ppu_gsm8k_eval.py"
GOLDEN = ROOT / "tests" / "e2e" / "models" / "_golden"
MODEL_WORKFLOW = ROOT / ".github" / "workflows" / "_ppu-model-tests.yaml"
KERNEL_PERF_WORKFLOW = ROOT / ".github" / "workflows" / "_ppu-kernel-perf.yaml"
KERNEL_PERF_LABEL_WORKFLOW = ROOT / ".github" / "workflows" / "kernel-perf-label.yaml"
PERF_REGRESSION_WORKFLOW = ROOT / ".github" / "workflows" / "perf-regression.yaml"


def _load_select():
    spec = importlib.util.spec_from_file_location("ppu_e2e_select", SELECT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_evaluator():
    """Load the standalone evaluator for shared golden-contract tests."""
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


def test_pr_smoke_catalog_contract() -> None:
    catalog = _catalog()
    assert isinstance(catalog, list) and catalog
    common = {"key", "served_name", "board", "ppu_count"}
    for entry in catalog:
        assert common <= set(entry), entry
        category = entry.get("category", "smoke")
        assert category == "smoke"
        assert "model_id" in entry and "checkpoint" not in entry
    keys = [entry["key"] for entry in catalog]
    assert len(keys) == len(set(keys)), "model keys must be unique"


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


def test_selector_selects_requested_smoke_model() -> None:
    select = _load_select()
    matrix = select.build_matrix(_catalog(), "qwen3.8-27b-m890p")
    assert [entry["key"] for entry in matrix["include"]] == ["qwen3.8-27b-m890p"]


def test_smoke_matrix_answers_the_default_branch_card_count_name() -> None:
    """A PR run reads its workflow files from the default branch and its
    catalog from the PR head.  The rename of the catalog's card count to
    `ppu_count` is only visible on the PR side, so the matrix has to carry the
    old name too or the PR's own smoke lane dies on an empty device count."""
    matrix = _load_select().build_matrix(_catalog(), "")
    for entry in matrix["include"]:
        assert entry["tp"] == entry["ppu_count"]


def test_builtin_argv_also_pins_the_served_window() -> None:
    """Cases that leave server_cmd null fall back to the built-in argv."""
    evaluator = _load_evaluator()
    assert evaluator.DEFAULT_MAX_MODEL_LEN == 16384


def _recipe_golden_contracts() -> dict[str, dict[str, object]]:
    import yaml

    select = _load_select()
    contracts: dict[str, dict[str, object]] = {}
    for entry, resolved in select._recipe_entries("", "model_sanity", hardware=None):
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
    """``serving`` has to stay a real layout or recipe identity, not defaults."""
    evaluator_required = {
        "ppu_count",
        "tensor_parallel_size",
        "data_parallel_size",
        "enable_expert_parallel",
        "gpu_memory_utilization",
        "max_model_len",
        "seed",
    }
    recipe_required = {
        "ppu_count",
        "config_digest",
        "preset",
        "variant",
    }
    for path in sorted(GOLDEN.glob("accuracy_*.json")):
        serving = json.loads(path.read_text())["serving"]
        keys = set(serving)
        if keys == evaluator_required:
            # Cards asked for can never be fewer than the parallelism they host.
            assert serving["ppu_count"] >= serving["tensor_parallel_size"], path.name
            assert serving["ppu_count"] >= serving["data_parallel_size"], path.name
        else:
            assert keys == recipe_required, path.name
            assert serving["ppu_count"] >= 1, path.name
            assert len(serving["config_digest"]) == 64, path.name
            assert serving["variant"], path.name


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


def test_glm_flash_890p_golden_uses_a_logical_dataset_id() -> None:
    record = json.loads((GOLDEN / "accuracy_glm_5_3_flash_mxfp4_890p.json").read_text())
    assert record["dataset"]["dataset_id"] == "gsm8k@2026-11"
    assert record["dataset"]["num_expected"] == 1319
    assert record["tolerance"] == {"mode": "band", "abs": 0.02}
    assert (
        round(record["score"] * record["dataset"]["num_expected"])
        == record["score_num"]
    )


def test_selector_rejects_unknown_key() -> None:
    with pytest.raises(ValueError, match="unknown model key"):
        _load_select().build_matrix(_catalog(), "does-not-exist")


def test_selector_cli_emits_smoke_matrix() -> None:
    result = subprocess.run(
        ["python3", str(SELECT), ""],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in result.stdout.splitlines())
    smoke = json.loads(outputs["matrix"])
    assert set(outputs) == {"matrix"}
    assert [row["key"] for row in smoke["include"]] == [
        row["key"] for row in _catalog()
    ]


# --- scripts -----------------------------------------------------------------


@pytest.mark.parametrize("script", [SMOKE, RUNTIME])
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


def test_workflows_pull_wheels_by_run_id_and_keep_python_frontend() -> None:
    text = MODEL_WORKFLOW.read_text()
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
