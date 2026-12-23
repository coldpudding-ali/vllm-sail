# SPDX-License-Identifier: Apache-2.0
"""Check the isolated pytest process and pinned upstream cleanup hooks."""

import ast
from pathlib import Path

import pytest

from scripts.ci import ppu_upstream_reuse as reuse
from tests.ut import test_ppu_upstream_reuse as harness

mini = harness.mini
fake_ppu = harness.fake_ppu


def test_ppu_preloads_before_collection_and_scopes_mtp(mini, fake_ppu):
    mtp = "tests/v1/spec_decode/test_mtp.py"
    other = "tests/test_mtp.py"
    model = "example/mtp"
    fixture = Path("tests/upstream_reuse/config_fixtures") / model
    fixture.mkdir(parents=True)
    (fixture / "config.json").write_text("{}")
    harness.generate(
        Path.cwd(),
        "a",
        [],
        [harness.ppu(mtp, other, cards=2)],
        metadata={mtp: {"config_fixtures": [model]}},
    )
    Path(mtp).parent.mkdir(parents=True)
    Path("tests/conftest.py").write_text(
        "from vllm_sail import patch\nassert patch.installed()\n"
    )
    for path in (mtp, other):
        Path(path).write_text(
            f"""import pytest, torch
from vllm_sail import _MODELS_REGISTERED, _REGISTRIES_APPLIED
assert _MODELS_REGISTERED and _REGISTRIES_APPLIED and not torch.active

@pytest.fixture(autouse=True)
def check():
    assert not torch.active
    yield
    assert not torch.active

def test_forward():
    assert torch.active is {path == mtp}
"""
        )
    reuse.main(["plan", *mini, "--ppu-shards", "1"])
    reuse.main(["run", *mini, "--shard", "ppu-0", "--results", "data"])
    reuse.main(["summarize", "--results", "data"])
    rows = reuse.read_json(Path("data/report-ppu-0.json"))["files"]
    assert len(rows) == 2
    assert all(row["ranks"][0]["sail_loaded"] is True for row in rows)


@pytest.mark.parametrize("missing", ["patch", "registry", "models"])
def test_incomplete_sail_registration_stops_before_collection(
    mini, fake_ppu, monkeypatch, missing
):
    monkeypatch.setenv("MISSING", missing)
    harness.generate(Path.cwd(), "a", [], [harness.ppu(harness.A)])
    Path(harness.A).write_text("raise AssertionError('collected too early')\n")
    reuse.main(["plan", *mini])
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["run", *mini, "--shard", "ppu-0", "--results", "data"])
    log = Path("data/ppu-0-0.log").read_text()
    assert "SAIL general plugin did not finish registration" in log
    assert "collected too early" not in log
    with pytest.raises(SystemExit, match="1"):
        reuse.main(["summarize", "--results", "data"])


@pytest.mark.upstream_source
def test_grouped_topk_uses_pinned_moe_cleanup(mini, fake_ppu, upstream_source_root):
    target = "tests/kernels/moe/test_grouped_topk.py"
    harness.generate(Path.cwd(), "a", [], [harness.ppu(target)])
    folder = Path(target).parent
    folder.mkdir(parents=True)
    conftest = folder / "conftest.py"
    conftest.write_bytes((upstream_source_root / conftest).read_bytes())
    Path(target).write_text(
        """import pytest
from vllm.distributed import events

def test_first():
    assert events == ['reset', 'clean']

def test_next():
    assert events == ['reset', 'clean', 'reset']

@pytest.fixture
def dist_init():
    pass

def test_dist(dist_init):
    assert events[-2:] == ['reset', 'clean']
    assert events.count('clean') == 2

def test_group():
    assert events[-2:] == ['reset', 'clean']
    assert events.count('clean') == 3
    assert events.count('reset') == 4

test_group._uses_single_rank_groups = True
"""
    )
    reuse.main(["plan", *mini])
    reuse.main(["run", *mini, "--shard", "ppu-0", "--results", "data"])
    reuse.main(["summarize", "--results", "data"])
    assert reuse.read_json(Path("summary.json"))["modules"]["a"]["passed"] == 4


@pytest.mark.upstream_source
@pytest.mark.parametrize("mode", ["single", "cpu", "multi", "sibling", "dist", "rank"])
def test_quantization_cleanup_boundaries(mini, fake_ppu, upstream_source_root, mode):
    target = "tests/kernels/quantization/test_per_token_group_quant.py"
    if mode == "sibling":
        target = "tests/kernels/quantization/test_int8_quant.py"
    if mode == "cpu":
        harness.generate(Path.cwd(), "a", [target])
        shard = "cpu"
    else:
        cards = 2 if mode == "multi" else 1
        harness.generate(Path.cwd(), "a", [], [harness.ppu(target, cards=cards)])
        shard = "ppu-0"
    Path(target).parent.mkdir(parents=True)
    # Exercise both pinned fixtures without importing the full vLLM test suite.
    root = ast.parse((upstream_source_root / "tests/conftest.py").read_text())
    policy = next(
        fn
        for fn in root.body
        if isinstance(fn, ast.FunctionDef)
        and fn.name == "should_do_global_cleanup_after_test"
    )
    Path("tests/conftest.py").write_text("import pytest\n" + ast.unparse(policy))
    kernel = Path("tests/kernels/conftest.py")
    kernel.write_bytes((upstream_source_root / kernel).read_bytes())
    Path(target).write_text(
        f"""import pytest, torch
from vllm.distributed import events
torch.set_default_device = events.append

@pytest.fixture
def dist_init():
    pass

@pytest.fixture(scope="module", autouse=True)
def check_final_cleanup():
    yield
    assert events.count(None) == 8
    assert events.count('clean') == {4 if mode == "single" else 8}

@pytest.mark.parametrize("shape", [0, 1, 2])
@pytest.mark.parametrize("dtype", [0, 1])
def test_per_token_group_quant_fp8(shape, dtype{", dist_init" if mode == "dist" else ""}):
    assert events.count(None) == 3 * dtype + shape
    assert events.count('clean') == {"dtype" if mode == "single" else "3 * dtype + shape"}

test_per_token_group_quant_fp8._uses_single_rank_groups = {mode == "rank"}

@pytest.mark.parametrize("shape", [0, 1])
def test_other(shape):
    assert events.count('clean') == {2 if mode == "single" else 6} + shape
"""
    )
    reuse.main(["plan", *mini])
    reuse.main(["run", *mini, "--shard", shard, "--results", "data"])
    reuse.main(["summarize", "--results", "data"])
    assert reuse.read_json(Path("summary.json"))["modules"]["a"]["passed"] == 8
