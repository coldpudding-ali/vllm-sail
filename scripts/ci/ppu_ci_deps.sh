# SPDX-License-Identifier: Apache-2.0
# Use the image's dependency set when pip can satisfy the request offline.
ppu_ci_pip_install_online() {
    if python -m pip install "$@"; then
        return
    fi
    if [[ -n "${http_proxy:-}${https_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}" ]]; then
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
            python -m pip install "$@"
        return
    fi
    return 1
}

ppu_ci_install_if_missing() {
    if python -m pip install --dry-run --no-index "$@" >/dev/null 2>&1; then
        return
    fi
    ppu_ci_pip_install_online "$@"
}

ppu_ci_install_wheel_dependency() {
    local package=$1 extra=$2
    shift 2
    local wheel_requirements spec
    wheel_requirements="$(python - "$package" "$extra" <<'PY'
import sys
from importlib.metadata import requires

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

package, extra = sys.argv[1:]
expected_name = canonicalize_name(package)
requirements = []
for spec in requires("vllm-sail") or ():
    requirement = Requirement(spec)
    if canonicalize_name(requirement.name) != expected_name:
        continue
    if requirement.marker and not requirement.marker.evaluate({"extra": extra}):
        continue
    if requirement.url:
        raise SystemExit(f"Expected an index requirement for {package} in vllm-sail metadata")
    # The marker already matched this interpreter and the requested extra.
    requirement.marker = None
    requirements.append(str(requirement))

if not requirements:
    raise SystemExit(f"Missing active {package} requirement in installed vllm-sail metadata")
print(*requirements, sep="\n")
PY
    )" || return
    local requirements=()
    while IFS= read -r spec; do
        requirements+=("$spec")
    done <<< "$wheel_requirements"
    ppu_ci_install_if_missing "$@" "${requirements[@]}"
}

# The --no-deps wheel install leaves older images without the API server's
# JSON library. Resolve its version from the installed SAIL wheel.
ppu_ci_install_server_dependencies() {
    PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
        ppu_ci_install_wheel_dependency meteorjson ''
}
