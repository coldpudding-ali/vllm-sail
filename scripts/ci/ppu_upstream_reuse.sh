#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Consume validated CI wheels; never rebuild or replace the preloaded SDK/Torch.
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/ci/ppu_ci_deps.sh
source "${ROOT_DIR}/scripts/ci/ppu_ci_deps.sh"
: "${WHEELS_DIR:?WHEELS_DIR is required}"
: "${REUSE_RESULTS_DIR:?REUSE_RESULTS_DIR is required}"
: "${VLLM_SOURCE_ROOT:?VLLM_SOURCE_ROOT is required}"
: "${EXPECTED_VLLM_COMMIT:?EXPECTED_VLLM_COMMIT is required}"
: "${EXPECTED_SAIL_COMMIT:?EXPECTED_SAIL_COMMIT is required}"
: "${TESTED_SAIL_COMMIT:?TESTED_SAIL_COMMIT is required}"
for commit in "${EXPECTED_VLLM_COMMIT}" "${EXPECTED_SAIL_COMMIT}" "${TESTED_SAIL_COMMIT}"; do
    [[ "${commit}" =~ ^[0-9a-f]{40}$ ]] || { echo "Reuse requires immutable source SHAs" >&2; exit 2; }
done
export REUSE_CARDS="${REUSE_CARDS:-1}"
export REUSE_RUNTIME_EPOCH="${REUSE_RUNTIME_EPOCH:-$(date +%s)}"
[[ "${REUSE_CARDS}" =~ ^[0-8]$ ]] || { echo "Invalid card count" >&2; exit 2; }
mkdir -p "${REUSE_RESULTS_DIR}"
exec > >(tee "${REUSE_RESULTS_DIR}/environment.log") 2>&1
printf '810E skipped: runner unavailable\n'
printf 'tested_sha=%s\nwheel_source_sha=%s\nupstream_sha=%s\n' \
    "${TESTED_SAIL_COMMIT}" "${EXPECTED_SAIL_COMMIT}" "${EXPECTED_VLLM_COMMIT}"
unset VLLM_VERSION PYTHONPATH GH_TOKEN GITHUB_TOKEN
export VLLM_USE_RUST_FRONTEND=0 VLLM_USE_RUST_BENCH=0
if [[ "${REUSE_CARDS}" == 0 ]]; then
    # The Actions container hook bypasses the image's shell initialization.
    # Use the same installed runtime as cluster-run, including its test tools.
    export VIRTUAL_ENV=/opt/vllm/.venv
    [[ -x "$VIRTUAL_ENV/bin/python" ]] || { echo "Missing PR runtime venv" >&2; exit 1; }
    export PATH="$VIRTUAL_ENV/bin:$PATH"
    export VLLM_PLUGINS="" VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
    export HF_HOME="${REUSE_RESULTS_DIR}/../offline-cache"
    export HF_HUB_CACHE="${HF_HOME}/hub" REUSE_CHECKPOINT_ROOT=""
    mkdir -p "${HF_HUB_CACHE}"
else
    unset VLLM_TARGET_DEVICE
    export VLLM_PLUGINS=ppu
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export EXPECTED_VLLM_COMMIT EXPECTED_SAIL_COMMIT TESTED_SAIL_COMMIT
# All invocations are fail-closed, including manual consumers of donor wheels.
python "${ROOT_DIR}/scripts/ci/ppu_wheel_manifest.py" verify "${WHEELS_DIR}" \
    --vllm-commit "${EXPECTED_VLLM_COMMIT}" --sail-commit "${EXPECTED_SAIL_COMMIT}"

# A tests-only working directory prevents checkouts from shadowing installed wheels.
WORK_DIR="$(mktemp -d /tmp/ppu-upstream-reuse.XXXXXX)"
export PIP_CONSTRAINT="${REUSE_RESULTS_DIR}/image-constraints.txt"
cd "${WORK_DIR}"
python "${ROOT_DIR}/scripts/ci/ppu_image_stack.py" capture \
    --sdk /usr/local/PPU_SDK --output "${REUSE_RESULTS_DIR}/image-stack.json" \
    --constraints "${PIP_CONSTRAINT}"
cleanup() {
    code=$?
    trap - EXIT
    if ! python "${ROOT_DIR}/scripts/ci/ppu_image_stack.py" verify \
        --sdk /usr/local/PPU_SDK --output "${REUSE_RESULTS_DIR}/image-stack.json"; then
        code=1
    fi
    cd /tmp
    rm -rf "${WORK_DIR}"
    if [[ "${code}" == "0" ]]; then
        echo "UPSTREAM REUSE PASS (${REUSE_CARDS} cards)"
    fi
    exit "${code}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Reuse only installs the two verified local wheels. The image supplies test tools.
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install --no-index --no-deps --force-reinstall \
    "${WHEELS_DIR}"/vllm/*.whl "${WHEELS_DIR}"/vllm-sail/*.whl
transformers_requirements="$(ppu_ci_wheel_requirements transformers '')"
python - "$transformers_requirements" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

from packaging.requirements import Requirement

# Check installed distributions directly. A local pip candidate is not sufficient.
for spec in ("pytest>=9.1,<10", "tblib", *sys.argv[1].splitlines()):
    requirement = Requirement(spec)
    try:
        installed = version(requirement.name)
    except PackageNotFoundError:
        raise SystemExit(f"Reuse runtime image is missing {requirement}")
    if installed not in requirement.specifier:
        raise SystemExit(f"Reuse runtime image needs {requirement}, found {installed}")
    print(f"Reuse runtime: {requirement.name}=={installed}")
PY
python "${ROOT_DIR}/scripts/ci/ppu_image_stack.py" verify \
    --sdk /usr/local/PPU_SDK --output "${REUSE_RESULTS_DIR}/image-stack.json"

python - <<'PY'
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import tblib
import torch
import torchvision
import vllm
import vllm_sail
from vllm.platforms import current_platform
from vllm_sail.compat import check_vllm_compatibility

check_vllm_compatibility(force=True, strict=True)
expected = int(os.environ.get("REUSE_CARDS", "1"))
count = torch.cuda.device_count()
assert count == expected, f"Expected {expected} visible cards, got {count}"
devices = []
if expected:
    assert current_platform.is_ppu(), current_platform
    assert torch.cuda.is_available(), "reuse requires a real PPU driver/device"
    for index in range(count):
        name = torch.cuda.get_device_name(index)
        capability = tuple(torch.cuda.get_device_capability(index))
        platform_capability = current_platform.get_device_capability(index)
        assert capability == (8, 9), f"non-M890 device: {name}, capability={capability}"
        assert tuple(platform_capability) == (8, 9), platform_capability
        assert "890" in name.upper(), f"non-M890 device name: {name}"
        devices.append({"name": name, "capability": capability})
else:
    assert current_platform.is_cpu() and not torch.cuda.is_available(), current_platform
paths = {"torch": torch.__file__, "vllm": vllm.__file__, "vllm_sail": vllm_sail.__file__}
for package, path in paths.items():
    resolved = Path(path).resolve()
    assert not any(resolved.is_relative_to(root) for root in (Path("/source"), Path("/upstream"))), (package, path)
# Numba is optional for these tests. Keep the version in the receipt when present.
try:
    numba_version = version("numba")
except PackageNotFoundError:
    numba_version = None
identity = {
    "tested_sha": os.environ["TESTED_SAIL_COMMIT"],
    "wheel_source_sha": os.environ["EXPECTED_SAIL_COMMIT"],
    "upstream_sha": os.environ["EXPECTED_VLLM_COMMIT"],
    "hf_home": os.environ["HF_HOME"],
    "hf_hub_cache": os.environ["HF_HUB_CACHE"],
    "checkpoint_root": os.environ["REUSE_CHECKPOINT_ROOT"],
    "devices": devices,
    "device_count": count,
    "platform": type(current_platform).__name__,
    # CpuPlatform has no SAIL predicates when its plugins are disabled.
    "is_ppu": current_platform.is_ppu() if expected else False,
    "cuda_available": torch.cuda.is_available(),
    "torch_version": str(torch.__version__),
    "torchvision_version": str(torchvision.__version__),
    "numba_version": numba_version,
    "tblib_version": str(tblib.__version__),
    "imports": paths,
    "810e": "skipped: runner unavailable",
}
print(json.dumps(identity, sort_keys=True))
(Path(os.environ["REUSE_RESULTS_DIR"]) / "runtime-identity.json").write_text(
    json.dumps(identity, sort_keys=True, indent=2) + "\n"
)
PY

executor=(python -I "${ROOT_DIR}/scripts/ci/ppu_upstream_reuse.py")
if [[ -z "${REUSE_PLAN:-}" && -z "${REUSE_SHARD:-}" ]]; then
    # During rollout the default-branch workflow still invokes this launcher
    # with one M890 and no plan. Never silently drop additional PPU groups.
    REUSE_PLAN="${WORK_DIR}/plan.json"
    "${executor[@]}" plan --scope pr --ppu-shards 1 \
        --upstream "${VLLM_SOURCE_ROOT}" --output "${REUSE_PLAN}"
    REUSE_SHARD="$(python -c 'import json, sys
shard, = [s for s in json.load(open(sys.argv[1]))["shards"] if s["cards_per_node"]]
print(shard["id"])' "${REUSE_PLAN}")"
fi
"${executor[@]}" run --plan "${REUSE_PLAN:?Missing plan}" \
    --shard "${REUSE_SHARD:?Missing shard}" --upstream "${VLLM_SOURCE_ROOT}" \
    --results "${REUSE_RESULTS_DIR}" --deadline "${REUSE_DEADLINE:-0}" \
    --budget "${REUSE_TEST_BUDGET:-0}" \
    2>&1 | tee "${REUSE_RESULTS_DIR}/pytest.log"
