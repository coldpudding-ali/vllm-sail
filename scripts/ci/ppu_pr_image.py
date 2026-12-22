# SPDX-License-Identifier: Apache-2.0
"""Select a runtime digest after the trusted PR executor validates a request."""

import base64
import json
import os
import re

from scripts.ci.ppu_ci_command import Controller, GitHub, Rejected
from scripts.ci.ppu_ci_images import pr_image_digest

CONFIG = "scripts/ci/ppu_ci_images.json"
LOCK = "scripts/ci/ppu_recipe_default_image.lock.json"
IMAGE_FILES = {CONFIG, LOCK}


def image_changed(controller, pr, head):
    paths = controller.changed_paths(pr, head)
    if paths is not None:
        return not IMAGE_FILES.isdisjoint(paths)

    # Large PRs can exceed the selector's path limit. A stale branch may
    # carry an old default, so compare with the merge base, not today's main.
    base = pr["base"]["sha"]
    comparison = controller.api(
        "GET", f"/compare/{base}...{head}", params={"per_page": 1}
    )
    ancestor = comparison["merge_base_commit"]["sha"]
    return not controller.trees_match(ancestor, head, lambda path: path in IMAGE_FILES)


def select_digest(controller, number, head):
    if not re.fullmatch(r"[1-9][0-9]*", number) or not re.fullmatch(
        r"[0-9a-f]{40}", head
    ):
        raise Rejected("Invalid PR number or head SHA")
    pr = controller.api("GET", f"/pulls/{number}")
    if pr["head"]["sha"] != head:
        raise Rejected("PR head changed during image selection")
    if pr["base"]["ref"] != controller.default_branch or not image_changed(
        controller, pr, head
    ):
        return ""

    # Read immutable blobs as data only. The contents API can follow symlinks.
    tree = controller.tree_entries(head)

    def read_json(path):
        mode, kind, oid = tree[path]
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("Expected a regular file")
        blob = controller.api("GET", f"/git/blobs/{oid}")
        if blob["encoding"] != "base64" or blob["size"] > 4096:
            raise ValueError("Invalid image metadata")
        return json.loads(base64.b64decode(blob["content"]).decode("utf-8"))

    try:
        return pr_image_digest(
            read_json(CONFIG), read_json(LOCK) if LOCK in tree else None
        )
    except (KeyError, ValueError, TypeError, RecursionError):
        raise Rejected(
            "Invalid PR runtime image. Check the trusted repository, "
            "registry access and that the lock matches the tag's current manifest."
        ) from None


def main():
    github = GitHub(os.environ["GITHUB_TOKEN"], os.environ["GITHUB_API_URL"])
    digest = select_digest(
        Controller(github, {}), os.environ["PR_NUMBER"], os.environ["HEAD_SHA"]
    )
    print("PPU runtime image:", digest or "workflow default")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"image_digest={digest}\n")


if __name__ == "__main__":
    main()
