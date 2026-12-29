# SPDX-License-Identifier: Apache-2.0
"""Check the isolated pytest process and SAIL plugin registration."""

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
