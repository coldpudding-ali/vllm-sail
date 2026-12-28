#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Selectors use isolated Python. Never install from inside a source checkout.
set -euo pipefail
cd /
package=PyYAML==6.0.3
python_bin=python3
sudo_cmd=()
if (( EUID != 0 )); then sudo_cmd=(/usr/bin/sudo -n -H); fi

install_system_yaml() {
    if python3 -I -m pip --version >/dev/null 2>&1; then
        "${sudo_cmd[@]}" python3 -I -m pip install --quiet --no-cache-dir \
            --break-system-packages "$package"
    else
        apt_with_retry update -qq
        apt_with_retry install -y --no-install-recommends python3-yaml
    fi
}

apt_with_retry() {
    local direct=(env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY)
    local apt=(env DEBIAN_FRONTEND=noninteractive /usr/bin/apt-get)
    "${sudo_cmd[@]}" "${apt[@]}" "$@" ||
        "${direct[@]}" "${sudo_cmd[@]}" "${direct[@]}" "${apt[@]}" "$@"
}

if ! python3 -I -c 'import yaml' >/dev/null 2>&1; then
    if [[ -n "${1:-}" ]] && python3 -I -m venv "$1" >&2 &&
        "$1/bin/python" -I -m pip install --quiet --no-cache-dir "$package" >&2; then
        python_bin="$1/bin/python"
    else
        install_system_yaml >&2
    fi
fi
"$python_bin" -I -c 'import yaml'
if [[ -n "${1:-}" ]]; then
    printf '%s\n' "$python_bin"
fi
