# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the M890 Flash models' synthetic forward workloads."""

import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ("prefill_only", "decode_only", "mixed", "cached", "chunked", "verify")


def check_flash_matrix(
    monkeypatch,
    slug,
    *,
    mode,
    tp,
    precision,
    block,
    kv,
    method,
    drafts,
    dep_budget,
    cached,
    boundaries,
    tp_prefill=(2048, 4096, 16384, 32768),
    dep_utilization=0.90,
    excluded_128k=frozenset(),
    tp_prefill_utilization=0.90,
):
    """Check the actual policy, full commands, and reuse across compatible presets."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/ci"))
    import ppu_e2e_select as selector
    import ppu_recipe as recipe
    import ppu_recipe_light_perf as runner

    entries = list(selector._recipe_entries(slug, "light_perf"))
    presets = {e["preset"]: r for e, r in entries}
    assert list(presets) == [f"{m}_{s}" for m in (mode, "DEP") for s in SCENARIOS]
    for topology in (mode, "DEP"):
        dep = topology == "DEP"
        dp = 8 if dep else 1
        devices = 8 if dep else tp
        plans = {}
        for scenario in SCENARIOS:
            name = f"{topology}_{scenario}"
            resolved = presets[name]
            assert resolved["variant"] == "default"
            assert resolved["precision"] == precision
            assert resolved["hardware"] == "zhenwu_m890"
            assert resolved["ppu_count"] == devices
            assert resolved["dp_size"] == dp
            argv = resolved["argv"]
            opts = {k: v for k, v, _ in recipe._parse_flag_entries(argv[3:])}
            assert opts["--load-format"] == "dummy"
            assert "--hf-overrides" not in opts
            assert opts["--routing"] == "zipf"
            assert opts["--seed"] == opts["--kv-len-jitter"] == "0"
            assert (opts["--iters"], opts["--samples"]) == ("20", "5")
            assert "--exclude-sampler" in opts
            assert opts["--block-size"] == str(block)
            assert opts["--kv-cache-dtype"] == kv
            assert "--tool-call-parser" not in opts and "--reasoning-parser" not in opts
            if dep:
                assert "--tensor-parallel-size" not in opts
                assert "--moe-backend" not in opts
                assert opts["--all2all-backend"] == "deepep_low_latency"
            else:
                assert opts["--tensor-parallel-size"] == str(tp)
            assert ("--enable-expert-parallel" in opts) == (topology != "TP")
            if topology == "TEP":
                assert opts["--moe-backend"] == "deep_gemm_mega_moe"
                assert "--no-enable-eplb" in opts

            tp_utilization = (
                tp_prefill_utilization if scenario == "prefill_only" else 0.90
            )
            verify = scenario == "verify"
            assert ("--exclude-drafter" in opts) == verify
            assert ("--speculative-config" in opts) == verify
            if verify:
                spec = json.loads(opts["--speculative-config"])
                assert spec["method"] == method
                assert spec["num_speculative_tokens"] == drafts
                budget = (256, 16 if dep else 32)
            elif dep:
                budget = (dep_budget, 17)
            elif scenario == "prefill_only":
                budget = (max(tp_prefill), 1)
            else:
                budget = (4096, 33)
            assert (
                int(opts["--max-num-batched-tokens"]),
                int(opts["--max-num-seqs"]),
            ) == budget
            assert int(opts["--max-model-len"]) == (
                max(tp_prefill) + 256
                if not dep and scenario == "prefill_only"
                else 132352
            )
            assert float(opts["--gpu-memory-utilization"]) == (
                dep_utilization if dep and not verify else tp_utilization
            )
            cases = {
                k: v.split("=", 1)[1]
                for k, v in recipe.light_perf_cases(resolved).items()
            }
            expected = _shapes(scenario, dp, drafts, cached, dep_budget, tp_prefill)
            expected.update(boundaries(dp).get(scenario, {}))
            # Keep every case except explicitly qualified 128K capacity exclusions.
            for preset, case in excluded_128k:
                if preset == name:
                    assert "ctx128k" in case
                    expected.pop(case)
            assert cases == expected
            suffix = name.lower().replace("_", "-")
            baseline = (
                ROOT
                / "tests/e2e/perf/baselines/890p"
                / f"{slug}-{suffix}-light-perf.json"
            )
            data = json.loads(baseline.read_text())
            assert data["schema_version"] == 1
            metrics = data["metrics"]
            assert metrics.keys() == cases.keys()
            assert all(runner.positive(m["median_us"]) for m in metrics.values())
            plans[name] = SimpleNamespace(
                resolved=resolved, argv=argv, server_env=resolved["server_env"]
            )
        launches = runner._group_commands(plans)
        names = list(plans)
        assert [g["presets"] for g in launches] == (
            [names[:-1], names[-1:]] if dep else [names[:1], names[1:-1], names[-1:]]
        )

    capture = selector.build_recipe_matrix(slug, "light_perf", capture_baseline=True)[
        "include"
    ]
    assert [e["key"] for e in capture] == [f"{slug}-{mode.lower()}", f"{slug}-dep"]
    assert capture == selector.build_recipe_matrix(slug, "light_perf")["include"]


def _shapes(scenario, dp, drafts, cached, dep_budget, tp_prefill):
    if scenario == "prefill_only":
        if dp == 1:
            return {f"prefill_bs1_q{q}": str(q) for q in tp_prefill}
        return {
            f"prefill_bs{dp * n}_q{dep_budget // n}": (f"{n}*" if n > 1 else "")
            + str(dep_budget // n)
            for n in (1, 2, 4)
        }

    result = {}
    for ctx in (32, 128):
        history = ctx * 1024
        if scenario in ("cached", "chunked"):
            chunk = scenario == "chunked"
            q = (512 if dp > 1 else 1024) if chunk else cached
            result[f"{scenario}_bs{dp}_ctx{ctx}k_q{q}"] = f"{q}@{history + q}" + (
                "c" if chunk else ""
            )
            continue
        for n in (1, 4, 16) if dp > 1 else (1, 8, 32):
            batch = f"{n}*" if n > 1 else ""
            suffix = f"bs{dp * n}_ctx{ctx}k"
            if scenario == "verify":
                result[f"verify_{suffix}"] = (
                    f"{batch}{drafts + 1}@{history + drafts + 1}:{drafts}"
                )
            elif scenario == "mixed":
                result[f"mixed_{suffix}"] = (
                    f"{512 if dp > 1 else 2048},{batch}1@{history + 1}"
                )
            else:
                result[f"decode_{suffix}"] = f"{batch}1@{history + 1}"
    return result
