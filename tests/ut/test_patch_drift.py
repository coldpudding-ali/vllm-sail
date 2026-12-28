# SPDX-License-Identifier: Apache-2.0
"""Exercise the patch drift CLI against immutable, distinct Git revisions."""

import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.ci import ppu_upstream_post_merge as post_merge
from tools import check_patch_drift as drift
from vllm_sail.patch.utils import PatchRecord


@pytest.fixture
def revisions(tmp_path):
    repo = tmp_path / "upstream"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    git("init", "-q")
    git("config", "user.name", "Patch Drift Test")
    git("config", "user.email", "patch-drift@example.com")
    package = repo / "vllm"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "consumer.py").write_text("from .provider import changed as alias\n")
    (package / "unknown.py").write_text("from external import opaque\n")
    provider = package / "provider.py"
    stable = "def stable():\n    return 0\n"
    guarded = "if FLAG:\n    def guarded():\n        return 0\nelse:\n"
    provider.write_text(
        stable
        + "def changed():\n    return 1\ndef removed():\n    pass\n"
        + guarded
        + "    def guarded():\n        return 1\n"
    )
    git("add", ".")
    git("commit", "-qm", "verified")
    pin = git("rev-parse", "HEAD")
    provider.write_text(
        stable
        + "def changed():\n    return 2\ndef appeared():\n    pass\n"
        + guarded
        + "    def guarded():\n        return 2\n"
    )
    git("commit", "-qam", "candidate")
    candidate = git("rev-parse", "HEAD")
    # A pin-bump checkout and working-tree edits must not affect comparison.
    provider.write_text("raise RuntimeError('working tree must not be used')\n")
    return repo, pin, candidate


def record(target, *, additive=False, conditional=False):
    return PatchRecord(
        f"vllm.{target}",
        "exercise drift",
        "after upstream fix",
        "module",
        was_missing=additive,
        conditional_rebind=conditional,
    )


@pytest.mark.parametrize(
    ("guard", "fallback", "result", "changed"),
    [
        ("FLAG", "slow", 1, False),
        ("FLAG", "slow", 2, True),
        ("FLAG", "fast", 1, True),
        ("not FLAG", "slow", 1, True),
    ],
)
def test_conditional_alias_fingerprints(tmp_path, guard, fallback, result, changed):
    def source(name, guard, fallback, result):
        root = tmp_path / name
        (root / "vllm").mkdir(parents=True)
        (root / "vllm/provider.py").write_text(
            "def fast(): return 0\n"
            f"def slow(): return {result}\n"
            f"if {guard}:\n    run = fast\nelse:\n    run: Callable = {fallback}\n"
        )
        return root

    before, after = drift._fingerprints(
        [record("provider.run")],
        source("reference", "FLAG", "slow", 1),
        source("candidate", guard, fallback, result),
    )
    assert (before != after) is changed


@pytest.mark.parametrize(
    "change",
    ["guard", "fallback", "fast", "alternate", "import", "ungated", "optional"],
)
def test_conditional_import_tracks_each_binding(tmp_path, change):
    def source(name, changed):
        root = tmp_path / name
        package = root / "vllm"
        package.mkdir(parents=True)
        if change != "optional":
            fast = int(changed and change == "fast")
            (package / "fast.py").write_text(f"def run(): return {fast}\n")
        slow = int(changed and change in {"fallback", "alternate", "optional"})
        (package / "alternate.py").write_text(f"def run(): return {slow}\n")
        guard = "not FLAG" if changed and change == "guard" else "FLAG"
        fallback = "changed = slow"
        if change == "alternate":
            fallback = "from .alternate import run as changed"
        if change == "import":
            fallback = f"import {'bar' if changed else 'foo'} as changed"
        binding = "from .fast import run as changed"
        if change != "ungated" or changed:
            binding = f"if {guard}:\n    {binding}\nelse:\n    {fallback}"
        (package / "consumer.py").write_text(f"def slow(): return {slow}\n{binding}\n")
        # A second re-export must also retain the consumer's guard and providers.
        (package / "__init__.py").write_text("from .consumer import changed\n")
        return root

    before, after = drift._fingerprints(
        [record("changed")], source("reference", False), source("candidate", True)
    )
    assert drift.evaluate_drift(after, before)["incremental_drifted"] == [
        "vllm.changed"
    ]


def test_cli_uses_independent_pin_and_resolves_alias_source(
    revisions, tmp_path, monkeypatch, capsys
):
    repo, pin, candidate = revisions
    sail = tmp_path / "sail"
    sail.mkdir()
    subprocess.run(["git", "init", "-q", str(sail)], check=True)

    def git(*args):
        subprocess.run(["git", "-C", str(sail), *args], check=True)

    (sail / ".github").mkdir()
    pin_file = sail / drift.PIN_PATH
    pin_file.write_text(pin)
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qm",
        "main",
    )
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    pin_file.write_text(candidate)
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qam",
        "bump",
    )
    monkeypatch.setattr(drift, "ROOT", sail)
    monkeypatch.setattr(drift, "_verify_installed_candidate", lambda sha: None)
    records = [
        record("provider.stable"),
        record("provider.guarded"),
        record("consumer.alias"),
        record("provider.additive", additive=True),
        record("consumer.preloaded", conditional=True),
    ]
    monkeypatch.setattr(drift, "load_patch_records", lambda _: records)
    output = tmp_path / "result.json"
    args = [
        "--vllm-src",
        str(repo),
        "--candidate-commit",
        candidate,
        "--json-output",
        str(output),
    ]
    assert drift.main(args) == 1
    report = json.loads(output.read_text())
    assert (report["verified_commit"], report["candidate_commit"]) == (pin, candidate)
    assert report["incremental_drifted"] == [
        "vllm.consumer.alias",
        "vllm.provider.guarded",
    ]
    assert report["added"] == report["removed"] == []
    assert report["fingerprints"]["vllm.provider.additive"] == "additive"
    assert report["targets_count"] == 4
    assert "reason=exercise drift" in capsys.readouterr().out
    assert drift.main([*args, "--previous-baseline", str(output)]) == 1
    assert (
        drift.main(
            [*args, "--previous-baseline", str(output), "--allow-known-soft-drift"]
        )
        == 0
    )
    records[:] = [record("provider.stable")]
    assert drift.main(args) == 0


@pytest.mark.parametrize(
    ("target", "additive", "exit_code", "field"),
    [
        ("provider.removed", True, 1, "removed"),
        ("provider.appeared", False, 1, "added"),
        ("provider.unknown", False, 2, None),
        ("unknown.opaque", False, 2, None),
        ("missing.addition", True, 2, None),
    ],
)
def test_cli_distinguishes_missing_and_unresolved(
    revisions, tmp_path, monkeypatch, target, additive, exit_code, field
):
    repo, pin, candidate = revisions
    monkeypatch.setattr(drift, "_verify_installed_candidate", lambda sha: None)
    monkeypatch.setattr(
        drift, "load_patch_records", lambda _: [record(target, additive=additive)]
    )
    output = tmp_path / "result.json"
    assert (
        drift.main(
            [
                "--vllm-src",
                str(repo),
                "--candidate-commit",
                candidate,
                "--verified-commit",
                pin,
                "--json-output",
                str(output),
            ]
        )
        == exit_code
    )
    if field:
        report = json.loads(output.read_text())
        assert report[field] == [f"vllm.{target}"]
        if field == "removed":
            assert report["opaque_fingerprints"] == {}
    else:
        assert not output.exists()


def test_reviewed_drift_is_scoped_and_revocable(revisions, tmp_path, monkeypatch):
    repo, pin, candidate = revisions
    records = [record("provider.changed"), record("provider.stable")]
    monkeypatch.setattr(drift, "_verify_installed_candidate", lambda sha: None)
    monkeypatch.setattr(drift, "load_patch_records", lambda _: records)
    policy = tmp_path / "acceptance.json"
    output = tmp_path / "result.json"
    args = [
        "--vllm-src",
        str(repo),
        "--verified-commit",
        pin,
        "--candidate-commit",
        candidate,
        "--json-output",
        str(output),
    ]
    assert drift.main(args) == 1
    target = records[0].target
    fingerprint = json.loads(output.read_text())["fingerprints"][target]
    entry = {
        "verified_commit": pin,
        "target": target,
        "fingerprint": fingerprint,
        "reason": "The replacement does not call the changed implementation.",
    }
    args.extend(["--acceptance-file", str(policy)])
    assert drift.main(args) == 2
    for mismatch in (
        {"verified_commit": candidate},
        {"target": "vllm.provider.other"},
        {"fingerprint": "0" * 64},
    ):
        policy.write_text(json.dumps([entry | mismatch]))
        assert drift.main(args) == 1
    policy.write_text(json.dumps([entry]))
    assert drift.main(args) == 0
    report = json.loads(output.read_text())
    assert report["status"] == "reviewed_drift"
    assert report["reviewed_drifted"] == [target]
    assert report["incremental_drifted"] == report["known_soft_drifted"] == []
    assert report["fingerprints"][target] == fingerprint
    assert set(report["opaque_fingerprints"]) == {
        drift.opaque_target_id(records[1].target)
    }

    cursor = tmp_path / "cursor.json"
    cursor.write_text(json.dumps({"patch_fingerprints": report["opaque_fingerprints"]}))
    args.extend(["--previous-baseline", str(cursor), "--allow-known-soft-drift"])
    records.append(record("provider.guarded"))
    assert drift.main(args) == 1
    mixed = json.loads(output.read_text())
    assert mixed["incremental_drifted"] == ["vllm.provider.guarded"]
    assert mixed["reviewed_drifted"] == [target]
    cursor.write_text(json.dumps(mixed["opaque_fingerprints"]))
    assert drift.main(args) == 0
    assert drift.main(args[:-1]) == 1  # The soft target still needs explicit opt-in.
    policy.write_text("[]")
    assert drift.main(args) == 1
    assert json.loads(output.read_text())["incremental_drifted"] == [target]


def test_review_cannot_accept_added_removed_or_changed_again():
    old, new, later = ("a" * 64, "b" * 64, "c" * 64)
    baseline = {"added": drift.MISSING, "removed": old, "changed": old}
    current = {"added": new, "removed": drift.MISSING, "changed": later}
    # A stale soft cursor cannot override a different, explicitly reviewed body.
    report = drift.evaluate_drift(
        current, baseline, previous=current, accepted=dict.fromkeys(current, new)
    )
    assert report["status"] == "incremental_drift"
    assert report["reviewed_drifted"] == []
    assert report["added"] == ["added"]
    assert report["removed"] == ["removed"]
    assert report["incremental_drifted"] == ["changed"]


def test_review_policy_rejects_ambiguous_or_invalid_entries(tmp_path):
    pin = "a" * 40
    entry = {
        "verified_commit": pin,
        "target": "vllm.provider.changed",
        "fingerprint": "b" * 64,
        "reason": "Reviewed upstream change.",
    }
    path = tmp_path / "acceptance.json"
    for invalid in (
        {},
        [entry, entry],
        [entry, entry | {"fingerprint": "c" * 64}],
        [entry | {"target": "vllm.*"}],
        [entry | {"verified_commit": "abc"}],
        [entry | {"reason": " "}],
        [entry | {"fingerprint": "additive"}],
        [entry | {"unknown": "field"}],
    ):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            drift._read_acceptance(path, pin)
    path.write_text('[{"target":"a","target":"b"}]')
    with pytest.raises(ValueError, match="duplicate field"):
        drift._read_acceptance(path, pin)


def test_repository_drift_policy():
    pin = (drift.ROOT / drift.PIN_PATH).read_text().strip()
    path = drift.ROOT / "scripts/ci/patch_drift_acceptance.json"
    # Pin bump PRs should retire old exceptions rather than accumulating them.
    assert len(drift._read_acceptance(path, pin)) == len(json.loads(path.read_text()))


def test_shallow_candidate_requires_and_can_fetch_verified_reference(
    revisions, tmp_path, monkeypatch, capsys
):
    repo, pin, candidate = revisions
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth=1", repo.as_uri(), str(shallow)], check=True
    )
    monkeypatch.setattr(drift, "_verify_installed_candidate", lambda sha: None)
    monkeypatch.setattr(
        drift, "load_patch_records", lambda _: [record("provider.stable")]
    )
    args = [
        "--vllm-src",
        str(shallow),
        "--candidate-commit",
        candidate,
        "--verified-commit",
        pin,
    ]
    assert drift.main(args) == 2
    assert "verified reference" in capsys.readouterr().err
    assert drift.main([*args, "--fetch-missing"]) == 0


def test_candidate_identity_is_verified_before_loading_registry(
    revisions, monkeypatch, capsys
):
    repo, pin, candidate = revisions
    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.compat",
        SimpleNamespace(
            _installed_vllm_commit=lambda version: pin,
            installed_vllm_version=lambda: "fixture",
        ),
    )
    monkeypatch.setattr(
        drift, "load_patch_records", lambda _: pytest.fail("loaded wrong runtime")
    )
    assert (
        drift.main(
            [
                "--vllm-src",
                str(repo),
                "--candidate-commit",
                candidate,
                "--verified-commit",
                pin,
            ]
        )
        == 2
    )
    assert "does not match candidate" in capsys.readouterr().err


def test_legacy_cursor_migrates_per_target_only_after_a_successful_probe(
    revisions, tmp_path, monkeypatch
):
    repo, pin, green = revisions
    provider = repo / "vllm" / "provider.py"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True)

    accepted_source = git("show", f"{green}:vllm/provider.py")

    def commit(source, message):
        provider.write_text(source)
        git("commit", "-qam", message)
        return git("rev-parse", "HEAD").strip()

    mixed = commit(
        accepted_source.replace("return 0", "return 9", 1), "new stable drift"
    )
    unchanged = commit(accepted_source, "restore stable")
    changed = commit(
        accepted_source.replace("return 2", "return 3"), "new provider drift"
    )
    accepted = "vllm.provider.changed"
    fresh = "vllm.provider.stable"
    alias = "vllm.consumer.preloaded"
    legacy_hash = hashlib.sha256(b"def changed():\n    return 2\n").hexdigest()
    current_key = drift.opaque_target_id(accepted)
    alias_key = drift.opaque_target_id(alias)
    legacy = {current_key: legacy_hash, alias_key: legacy_hash}

    def advance(cursor, sha, *, status, hashes, cpu_status=None):
        return post_merge.advance_cursor(
            cursor,
            verified_pin=pin,
            selected_gear="probe",
            target_sha=sha,
            status=status,
            cpu_status=cpu_status or status,
            patch_fingerprints=hashes,
        )

    cursor = advance(None, green, status="pass", hashes=legacy)
    records = [
        record("provider.changed"),
        record("provider.stable"),
        record("consumer.preloaded", conditional=True),
    ]
    monkeypatch.setattr(drift, "_verify_installed_candidate", lambda sha: None)
    monkeypatch.setattr(drift, "load_patch_records", lambda _: records)
    cursor_file = tmp_path / "cursor.json"
    output = tmp_path / "drift.json"

    def check(sha, previous, expected_rc):
        args = [
            "--vllm-src",
            str(repo),
            "--candidate-commit",
            sha,
            "--verified-commit",
            pin,
            "--json-output",
            str(output),
            "--allow-known-soft-drift",
        ]
        if previous is not None:
            cursor_file.write_text(json.dumps(previous))
            args.extend(("--previous-baseline", str(cursor_file)))
        assert drift.main(args) == expected_rc
        report = json.loads(output.read_text())
        post_merge.assert_zero_sensitive_leaks(
            json.dumps(report["opaque_fingerprints"])
        )
        return report

    # The legacy digests alone, an empty map, and no cursor lack evidence.
    for prior in (legacy, {**cursor, "patch_fingerprints": {}}, None):
        report = check(mixed, prior, 1)
        assert report["known_soft_drifted"] == []
        assert report["incremental_drifted"] == [accepted, fresh]

    report = check(mixed, cursor, 1)
    assert report["known_soft_drifted"] == [accepted]
    assert report["incremental_drifted"] == [fresh]
    brief_cursor = {**cursor, "last_probe_record": None, "probe_history": []}
    assert check(mixed, brief_cursor, 1)["known_soft_drifted"] == [accepted]
    revoked = post_merge.advance_cursor(
        cursor,
        verified_pin=pin,
        selected_gear="rc_qualify",
        target_sha=green,
        status="fail",
        cpu_status="fail",
    )
    assert revoked["last_cpu_green_sha"] == green
    assert revoked["shared_cpu_failed_shas"] == [green]
    assert check(unchanged, revoked, 1)["incremental_drifted"] == [accepted]
    for malformed in (None, green, ["invalid"], [123]):
        assert (
            drift._accepted_cpu_revision(
                {**cursor, "shared_cpu_failed_shas": malformed}
            )
            is None
        )
    assert (
        drift._accepted_cpu_revision({**cursor, "shared_cpu_failed_shas": [mixed]})
        == green
    )
    rejected = advance(
        cursor, mixed, status="fail", hashes=report["opaque_fingerprints"]
    )
    assert rejected["last_cpu_checked_sha"] == mixed
    assert rejected["last_cpu_green_sha"] == green
    assert rejected["patch_fingerprints"] == legacy
    assert check(mixed, rejected, 1)["incremental_drifted"] == [fresh]

    recovered = check(unchanged, rejected, 0)
    assert recovered["known_soft_drifted"] == [accepted]
    # The CPU result alone cannot write fingerprints if the probe failed.
    failed = advance(
        rejected,
        unchanged,
        status="fail",
        cpu_status="pass",
        hashes=recovered["opaque_fingerprints"],
    )
    assert failed["patch_fingerprints"] == legacy
    success = advance(
        rejected, unchanged, status="pass", hashes=recovered["opaque_fingerprints"]
    )
    assert success["patch_fingerprints"][current_key] != legacy_hash
    assert success["patch_fingerprints"][alias_key] == legacy_hash
    post_merge.assert_zero_sensitive_leaks(json.dumps(success))
    success["patch_fingerprints"][accepted] = legacy_hash  # Older named entry.
    assert check(unchanged, success, 0)["known_soft_drifted"] == [accepted]
    assert check(changed, success, 1)["incremental_drifted"] == [accepted]

    # An exact legacy hash for the candidate cannot turn failed or unavailable
    # source into evidence. A green SHA with different source also stays red.
    for claimed_green, recorded_status in (
        (mixed, "fail"),
        ("f" * 40, "pass"),
        (pin, "pass"),
    ):
        unproven = {
            **cursor,
            "last_cpu_green_sha": claimed_green,
            "last_cpu_checked_sha": mixed,
            "last_cpu_status": "fail",
            "last_probe_record": {
                "upstream_sha": claimed_green,
                "cpu_status": recorded_status,
            },
            "probe_history": [],
            "patch_fingerprints": {
                **legacy,
                drift.opaque_target_id(fresh): hashlib.sha256(
                    b"def stable():\n    return 9\n"
                ).hexdigest(),
            },
        }
        assert check(mixed, unproven, 1)["known_soft_drifted"] == []

    # Untagged cursor entries for reexports and alternate definitions do not
    # establish the full provider or guard provenance used by the new checker.
    records[:] = [record("consumer.alias"), record("provider.guarded")]
    ambiguous = {
        **cursor,
        "patch_fingerprints": {
            drift.opaque_target_id("vllm.consumer.alias"): legacy_hash,
            drift.opaque_target_id("vllm.provider.guarded"): hashlib.sha256(
                b"    def guarded():\n        return 2\n"
            ).hexdigest(),
        },
    }
    assert check(unchanged, ambiguous, 1)["known_soft_drifted"] == []
