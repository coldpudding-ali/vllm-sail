# SPDX-License-Identifier: Apache-2.0
"""Validate a worker's optional GSM8K golden candidate before public upload."""

import json
import math
import os
import re
import stat
import sys
from datetime import datetime
from pathlib import Path


def validate(doc, model, checkpoint, hardware):
    # Only the verified workflow checkout is on this isolated CLI's import path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ppu_recipe import redact_and_verify_public_payload

    redact_and_verify_public_payload(doc, allow_loopback=False)

    def require(condition):
        if not condition:
            raise ValueError("Invalid public GSM8K candidate")

    slug = r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}"
    repo = r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*"
    require(re.fullmatch(slug, model) and re.fullmatch(repo, checkpoint))
    require(
        doc["model"] == model
        and doc["checkpoint"] == doc["checkpoint_tail"] == checkpoint
    )
    require(doc["chip"] == {"zhenwu_m890": "890p", "zhenwu_810e": "810e"}[hardware])
    require(doc["schema_version"] == 2 and doc["benchmark"] == "gsm8k")
    require(re.fullmatch(r"\d+\.\d+\.\d+", doc["evalscope_version"]))
    stamp = doc["measured_at"]
    require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", stamp))
    datetime.fromisoformat(stamp)
    dataset = doc["dataset"]
    require(
        dataset.get("dataset_id", "gsm8k@2026-11") == "gsm8k@2026-11"
        and dataset["subset_list"] == ["main"]
        and dataset["few_shot_num"] == 4
        and dataset["few_shot_random"] is False
        and dataset["num_expected"] == 1319
    )
    require(
        dataset.get("filters", {"remove_until": "</think>"})
        == {"remove_until": "</think>"}
    )
    require(
        not dataset.keys()
        - {
            "dataset_id",
            "filters",
            "subset_list",
            "few_shot_num",
            "few_shot_random",
            "num_expected",
        }
    )
    serving = doc["serving"]
    require(set(serving) == {"ppu_count", "config_digest", "variant", "preset"})
    require(type(serving["ppu_count"]) is int and 1 <= serving["ppu_count"] <= 16)
    require(re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", serving["config_digest"]))
    for key in ("variant", "preset"):
        require(serving[key] is None or re.fullmatch(slug, serving[key]))
    gen = doc["generation"]
    require(
        isinstance(gen, dict)
        and {"temperature", "top_p", "max_tokens"}
        <= gen.keys()
        <= {
            "temperature",
            "top_p",
            "max_tokens",
            "top_k",
            "min_p",
            "presence_penalty",
            "repetition_penalty",
            "seed",
        }
    )
    require(all(type(v) in (int, float) and math.isfinite(v) for v in gen.values()))
    require(
        type(doc["score"]) in (float, int)
        and 0.9 <= doc["score"] <= 1
        and type(doc["score_num"]) is int
        and doc["score_num"] == round(doc["score"] * 1319)
    )
    require(doc["tolerance"] == {"mode": "band", "abs": 0.02})
    require(
        set(doc)
        == {
            "model",
            "chip",
            "checkpoint",
            "checkpoint_tail",
            "schema_version",
            "benchmark",
            "dataset",
            "generation",
            "serving",
            "evalscope_version",
            "score",
            "score_num",
            "tolerance",
            "measured_at",
        }
    )


def main():
    src = Path(os.environ["PRIVATE_DIR"]) / "results" / "gsm8k.pending-review.json"
    if not os.path.lexists(src):
        return
    if (
        not stat.S_ISDIR(src.parent.lstat().st_mode)
        or not stat.S_ISREG(src.lstat().st_mode)
        or src.stat().st_size > 16384
    ):
        raise ValueError
    doc = json.loads(src.read_bytes())
    validate(
        doc, os.environ["GOLDEN_KEY"], os.environ["CHECKPOINT"], os.environ["HARDWARE"]
    )
    (Path(os.environ["PUBLIC_DIR"]) / src.name).write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
    with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
        handle.write("ready=true\n")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RecursionError,
        OverflowError,
        AttributeError,
    ):
        raise SystemExit("Could not publish GSM8K review candidate") from None
