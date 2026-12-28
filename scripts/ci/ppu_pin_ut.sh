#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Consume CI wheels in a fresh single-card SAIL runtime, without rebuilding.
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/ci/ppu_ci_deps.sh
source "${ROOT_DIR}/scripts/ci/ppu_ci_deps.sh"
WHEELS_DIR="${WHEELS_DIR:?WHEELS_DIR is required}"
UT_RESULTS_DIR="${UT_RESULTS_DIR:?UT_RESULTS_DIR is required}"
mkdir -p "${UT_RESULTS_DIR}"
exec > >(tee "${UT_RESULTS_DIR}/environment.log") 2>&1

unset VLLM_VERSION PYTHONPATH
export VLLM_USE_RUST_FRONTEND=0 VLLM_USE_RUST_BENCH=0
REQUIRE_PR_ARTIFACT="${REQUIRE_PR_ARTIFACT:-false}"
EXPECTED_VLLM_COMMIT="${EXPECTED_VLLM_COMMIT:?EXPECTED_VLLM_COMMIT is required}"
EXPECTED_SAIL_COMMIT="${EXPECTED_SAIL_COMMIT:?EXPECTED_SAIL_COMMIT is required}"
: "${VLLM_SOURCE_ROOT:?VLLM_SOURCE_ROOT is required}"
python "${ROOT_DIR}/scripts/ci/ppu_wheel_manifest.py" verify "${WHEELS_DIR}"
if [[ "${REQUIRE_PR_ARTIFACT}" == "true" ]]; then
    if ! python "${ROOT_DIR}/scripts/ci/ppu_wheel_manifest.py" verify "${WHEELS_DIR}" \
        --vllm-commit "${EXPECTED_VLLM_COMMIT}" \
        --sail-commit "${EXPECTED_SAIL_COMMIT}"; then
        echo "PPU PIN UT UNVERIFIED: wheel manifest does not match required PR/upstream commits" >&2
        exit 1
    fi
elif ! python "${ROOT_DIR}/scripts/ci/ppu_wheel_manifest.py" verify "${WHEELS_DIR}" \
    --vllm-commit "${EXPECTED_VLLM_COMMIT}"; then
    echo "PPU PIN UT UNVERIFIED: wheel manifest does not match expected vLLM commit ${EXPECTED_VLLM_COMMIT}" >&2
    exit 1
fi

# Copy the read-only wheel mount outside the checkout so packaging UT does not
# copy the large wheels into its temporary source trees.
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
cp -a "${WHEELS_DIR}" "${WORK_DIR}/wheels"
WHEELS_DIR="${WORK_DIR}/wheels"
export PIP_CONSTRAINT="${UT_RESULTS_DIR}/image-constraints.txt"
python "${ROOT_DIR}/scripts/ci/ppu_image_stack.py" capture \
    --sdk /usr/local/PPU_SDK --output "${UT_RESULTS_DIR}/image-stack.json" \
    --constraints "${PIP_CONSTRAINT}"
python -m pip install --no-index --no-deps --force-reinstall \
    "${WHEELS_DIR}"/vllm/*.whl "${WHEELS_DIR}"/vllm-sail/*.whl
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    ppu_ci_install_wheel_dependency nvtx profiling -r "${ROOT_DIR}/requirements/dev.txt"
python "${ROOT_DIR}/scripts/ci/ppu_image_stack.py" verify \
    --sdk /usr/local/PPU_SDK --output "${UT_RESULTS_DIR}/image-stack.json"

# Check the installed packages outside the source checkout first.
cd /tmp
python - <<'PY'
import torch
import vllm
import vllm_sail
# Platform discovery can succeed even if the wheel has unresolved native symbols.
import vllm_sail._upstream_C
from vllm.platforms import current_platform
from vllm_sail.compat import check_vllm_compatibility

check_vllm_compatibility(force=True, strict=True)
assert current_platform.is_ppu(), current_platform
assert torch.cuda.is_available(), "the pin UT pod requires a PPU driver/device"
print("SAIL PyTorch:", torch.__version__, torch.__file__)
print("vLLM:", vllm.__file__)
print("vLLM SAIL:", vllm_sail.__file__)
print("Platform:", type(current_platform).__name__)
print("Device capability:", current_platform.get_device_capability())
PY

cd "${ROOT_DIR}"
git config --global --add safe.directory "${ROOT_DIR}"
python -m pytest tests/ut -q -rs \
    -m "upstream_source or requires_runtime or ppu or cap80 or cap89" \
    --require-upstream-source \
    --junitxml="${UT_RESULTS_DIR}/pin-ut.xml" \
    2>&1 | tee "${UT_RESULTS_DIR}/pin-ut.log"
python - "${UT_RESULTS_DIR}/pin-ut.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
tests = sum(int(s.attrib.get("tests", "0")) for s in suites)
skipped = sum(int(s.attrib.get("skipped", "0")) for s in suites)
if tests <= 0 or tests - skipped <= 0:
    print(
        f"PPU PIN UT UNVERIFIED: zero executed tests (tests={tests}, skipped={skipped})",
        file=sys.stderr,
    )
    raise SystemExit(1)
PY

# The controller may reuse equivalent wheels from another commit. The manifest
# above verifies that commit. Always take PR tests from the current checkout.
if [[ "${REQUIRE_PR_ARTIFACT}" == true ]]; then
    python - "${WORK_DIR}" <<'PY' 2>&1 | tee -a "${UT_RESULTS_DIR}/pin-ut.log"
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.ci import ppu_pin_operator as ops

repo = Path.cwd()
work = Path(sys.argv[1])
isolated = work / "isolated"
config = repo / "scripts/ci/ppu_pin_operator.json"
catalog = json.loads(config.read_bytes())["test_catalog"]
entry, = (test for test in catalog if test["id"] == "per-token-fp8")
print(
    "M890 per-token FP8",
    "test_source=" + os.environ.get("PPU_CI_SOURCE_SHA", "unknown"),
    "wheel_source=" + os.environ["EXPECTED_SAIL_COMMIT"],
    flush=True,
)
ops.copy_test_tree(repo, isolated)
env = ops.clean_environment(os.environ, repo, isolated)
result, = ops.run_files([entry], "ppu15", config, isolated, work, env)
print(entry["test"], result)
try:
    log = (work / "logs/per-token-fp8.log").read_text(encoding="utf-8", errors="replace")
except OSError as error:
    print(f"Cannot read M890 per-token FP8 log: {error}", file=sys.stderr)
    log = ""
print(log)
if result["outcome"] != "success" or not log:
    raise SystemExit("M890 per-token FP8 device checks failed")
junit = work / "junit/per-token-fp8.xml"
if junit.is_file():
    for prop in ET.parse(junit).iter("property"):
        print(prop.get("name"), prop.get("value"))
PY
fi
echo "PPU PIN UT PASS"
