# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts.ci import public_docs

SHA = "a" * 40
NEXT_SHA = "b" * 40
MATRIX, ENVS = public_docs.PAGES


@pytest.fixture(scope="module")
def pages() -> dict[str, str]:
    return public_docs.render_pages()


def test_wiki_stages_both_pages_and_preserves_other_content(tmp_path, pages):
    unrelated = tmp_path / "Home.md"
    unrelated.write_text("# Home\n", encoding="utf-8")
    public_docs.stage_wiki(tmp_path, pages, SHA)
    blob = f"{public_docs.REPO_URL}/blob/{SHA}"
    matrix = (tmp_path / MATRIX).read_text(encoding="utf-8")
    envs = (tmp_path / ENVS).read_text(encoding="utf-8")
    assert f"[AUTHORING.md]({blob}/tests/ppu/AUTHORING.md)" in matrix
    assert f"({blob}/tests/ppu/policy/models/" in matrix
    assert f"({blob}/recipes/models/" in matrix
    assert f"({blob}/vllm_sail/envs.py)" in envs
    assert f"({blob}/docs/developer_guide/kernels.md#build-settings)" in envs
    assert f"({blob}/docs/user_guide/configuration.md)" in envs
    assert all(f"/commit/{SHA}" in page for page in (matrix, envs))

    public_docs.stage_wiki(tmp_path, pages, NEXT_SHA)
    assert (tmp_path / MATRIX).read_text(encoding="utf-8") == matrix
    assert (tmp_path / ENVS).read_text(encoding="utf-8") == envs
    public_docs.stage_wiki(tmp_path, {**pages, ENVS: pages[ENVS] + "\nnew\n"}, NEXT_SHA)
    assert all(
        f"/commit/{NEXT_SHA}" in (tmp_path / name).read_text(encoding="utf-8")
        for name in public_docs.PAGES
    )
    assert unrelated.read_text(encoding="utf-8") == "# Home\n"


def test_wiki_rejects_unmanaged_page_before_writing_either(tmp_path, pages):
    (tmp_path / ENVS).write_text("# Hand authored\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside automation"):
        public_docs.stage_wiki(tmp_path, pages, SHA)
    assert not (tmp_path / MATRIX).exists()


def test_wiki_rejects_missing_relative_target():
    with pytest.raises(ValueError, match="Invalid generated source link"):
        public_docs.wiki_page("[broken](missing.md)", Path("tests/ppu/README.md"), SHA)


def test_environment_reference_is_scanned_before_artifact_use():
    with patch.object(
        public_docs.ppu_recipe, "render_ci_matrix_markdown", return_value=""
    ):
        with patch.object(
            public_docs.render_env_docs, "render", return_value="http://10.1.2.3"
        ):
            with pytest.raises(
                public_docs.ppu_recipe.ValidationError, match="redaction gate"
            ):
                public_docs.render_pages()


def test_summary_bounds_diffs_and_preserves_command_diff(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (tmp_path / MATRIX).write_text("unchanged\n", encoding="utf-8")
    (base / MATRIX).write_text("unchanged\n", encoding="utf-8")
    (tmp_path / ENVS).write_text("<test>" * 500 * 100, encoding="utf-8")
    resolved = "### Resolved Command Diff\n\nA recipe changed.\n"
    (tmp_path / "resolved-command-diff.md").write_text(resolved, encoding="utf-8")
    tip = public_docs.summarize(tmp_path, base)
    assert "matches the PR base" in tip
    assert "<pre>--- base\n+++ proposed\n@@ -0,0 +1 @@\n+" in tip
    assert "&lt;test&gt;" in tip
    assert tip.endswith(resolved)
    assert len(tip.encode("utf-8")) < 65_000


def test_workflows_isolate_wiki_credential():
    workflows = public_docs.ROOT / ".github" / "workflows"
    preview = yaml.safe_load((workflows / "recipe-validate.yaml").read_text())
    publisher = yaml.safe_load((workflows / "publish-public-wiki.yaml").read_text())
    assert set(preview[True]) == {"pull_request"}
    assert preview["permissions"] == publisher["permissions"] == {"contents": "read"}
    assert set(publisher[True]) == {"push", "workflow_dispatch"}
    assert publisher[True]["push"]["branches"] == ["main"]
    assert publisher["concurrency"]["cancel-in-progress"] is False
    job = publisher["jobs"]["publish"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["environment"] == "public-wiki"
    assert "github.repository == 'vllm-project/vllm-sail'" in job["if"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    checkout, *_, publish = job["steps"]
    assert checkout["with"] == {"ref": "refs/heads/main", "persist-credentials": False}
    assert all("WIKI_TOKEN" not in str(step) for step in job["steps"][:-1])
    assert publish["env"]["WIKI_TOKEN"] == "${{ secrets.WIKI_TOKEN }}"
    assert '[[ "$source_sha" != "$tip" ]]' in publish["run"]
    assert "--force" not in publish["run"]
