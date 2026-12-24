# SPDX-License-Identifier: Apache-2.0
"""Check the real Nightly policy without importing the accelerator runtime."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "deepseek-v4.1-flash"
SCENARIOS = ("prefill_only", "decode_only", "mixed", "cached", "chunked", "verify")


@pytest.fixture(scope="module")
def presets():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts/ci"))
        import ppu_e2e_select as selector
        import ppu_recipe
        import ppu_recipe_light_perf as runner

        entries = list(selector._recipe_entries(SLUG, "light_perf"))
        cases = {}
        for entry, resolved in entries:
            name = entry["preset"]
            assert entry["ppu_count"] == 8
            assert resolved["precision"] == "mxfp4"
            assert resolved["hardware"] == "zhenwu_m890"
            options = {
                k: v for k, v, _ in ppu_recipe._parse_flag_entries(resolved["argv"][3:])
            }
            assert options["--load-format"] == "dummy"
            assert options["--routing"] == "zipf"
            assert options["--seed"] == options["--kv-len-jitter"] == "0"
            assert (options["--iters"], options["--samples"]) == ("20", "5")
            assert "--exclude-sampler" in options
            if name.endswith("_verify"):
                spec = json.loads(options["--speculative-config"])
                assert spec["method"] == "dspark"
                assert spec["num_speculative_tokens"] == 5
                assert "--exclude-drafter" in options
            if name == "TP_prefill_only":
                assert options["--gpu-memory-utilization"] == "0.80"
            cases[name] = {
                key: case.split("=", 1)[1]
                for key, case in ppu_recipe.light_perf_cases(resolved).items()
            }
        jobs = selector.build_recipe_matrix(SLUG, "light_perf")
        assert jobs == selector.build_recipe_matrix(
            SLUG, "light_perf", capture_baseline=True
        )
        modes = list(dict.fromkeys(name.partition("_")[0] for name in cases))
        assert [job["key"] for job in jobs["include"]] == [
            f"{SLUG}-{mode.lower()}" for mode in modes
        ]
        for job, mode in zip(jobs["include"], modes, strict=True):
            names = [f"{mode}_{scenario}" for scenario in SCENARIOS]
            assert job["presets"].split(",") == names
            assert json.loads(job["preset_cases"]) == {p: list(cases[p]) for p in names}
            plans = {
                e["preset"]: SimpleNamespace(
                    resolved=r, argv=r["argv"], server_env=r["server_env"]
                )
                for e, r in entries
                if e["preset"] in names
            }
            commands = runner._group_commands(plans)
            expected = (
                [[names[0]], names[1:-1], names[-1:]]
                if mode == "TP"
                else [names[:-1], names[-1:]]
            )
            assert [c["presets"] for c in commands] == expected
            assert sum(c["argv"].count("--case") for c in commands) == sum(
                len(cases[name]) for name in names
            )
        return cases


def test_measured_references(presets):
    for preset, cases in presets.items():
        suffix = preset.lower().replace("_", "-")
        path = (
            ROOT / "tests/e2e/perf/baselines/890p" / f"{SLUG}-{suffix}-light-perf.json"
        )
        baseline = json.loads(path.read_text())
        assert baseline["schema_version"] == 1
        measured = baseline["metrics"]
        assert all(row["median_us"] > 0 for row in measured.values())
        assert measured.keys() == cases.keys()


def test_tp_prefill_reference(presets):
    assert presets["TP_prefill_only"] == {
        f"prefill_{k}k": str(k * 1024) for k in (4, 16, 32, 64, 100)
    }
    path = (
        ROOT
        / "tests/e2e/perf/baselines/890p"
        / f"{SLUG}-tp-prefill-only-light-perf.json"
    )
    assert (
        json.loads(path.read_text())["metrics"].keys()
        == presets["TP_prefill_only"].keys()
    )


def test_v41_contexts(presets):
    assert list(presets) == [
        f"{mode}_{scenario}" for mode in ("TP", "DEP") for scenario in SCENARIOS
    ]
    _check_shapes(presets, "TP", 1, [1, 8, 32], 2048, 1024)
    _check_shapes(presets, "DEP", 8, [1, 4, 16], 512, 512)


def test_dep_equal_work_prefill(presets):
    assert presets["DEP_prefill_only"] == {
        "prefill_bs8_q1024": "1024",
        "prefill_bs16_q512": "2*512",
        "prefill_bs32_q256": "4*256",
    }


def _check_shapes(presets, topology, dp, batches, prompt, suffix):
    # The 32K coverage is mandatory. Long contexts can be pruned individually
    # after a documented device-capacity failure.
    for kind in ("decode", "mixed", "cached", "chunked", "verify"):
        scenario = "decode_only" if kind == "decode" else kind
        cases = presets[f"{topology}_{scenario}"]
        expected = {}
        for ctx in (32, 128):
            history = ctx * 1024
            for size in [1] if kind in ("cached", "chunked") else batches:
                n = f"{size}*" if size > 1 else ""
                key = f"{kind}_bs{size * dp}_ctx{ctx}k"
                expected[key] = {
                    "decode": f"{n}1@{history + 1}",
                    "mixed": f"{prompt},{n}1@{history + 1}",
                    "cached": f"{suffix}@{history + suffix}",
                    "chunked": f"{suffix}@{history + suffix}c",
                    "verify": f"{n}6@{history + 6}:5",
                }[kind]
            if kind == "cached":
                expected[f"cached_bs{dp}_ctx{ctx}k_q256"] = f"256@{history + 256}"
            if ctx == 32 or kind == "cached":
                assert expected.items() <= cases.items()
        assert cases.items() <= expected.items()
