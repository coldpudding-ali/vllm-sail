#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Container entrypoint executed inside K8s PPU worker pods via cluster-run.
set -Eeuo pipefail

mode=${1:?Usage: ppu_k8s_pod_entrypoint.sh pin-ut|upstream-reuse|recipe-sanity|model-test|ppu-probe-bisect|recipe-mount-probe|recipe-mounts|recipe-fast-mounts}
dataset_root=/nas_aisw/datasets
dg_cache_root=/nas_aisw/vllmci_dgcache
if [[ "$mode" == recipe-mount-probe || "$mode" == recipe-mounts || "$mode" == recipe-fast-mounts ]]; then
    hf_home="${dataset_root}/hf_cache"
    gsm="${dataset_root}/datasets/vision/EvalScope/data/gsm8k/v2/gsm8k"
    valid_checkpoint_path() {
        [[ "$1" == "$dataset_root/checkpoints/"* && "$1" =~ ^/[a-zA-Z0-9_./-]+$ &&
            "$1" != */ && "$1" != *//* && "$1/" != *'/../'* && "$1/" != *'/./'* ]]
    }

    if [[ "$mode" == recipe-mount-probe || ( "$mode" == recipe-fast-mounts && "${PR_CANDIDATE:-}" == true ) ]]; then
        [[ "${MODEL_ID:-}" =~ ^[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+$ && "$MODEL_ID" != *..* ]] || {
            echo 'Invalid mount probe input' >&2
            exit 2
        }
        model_cache="$hf_home/hub/models--${MODEL_ID//\//--}"
    fi

    # Only the trusted probe has the full read-only dataset mount. It emits
    # the extra checkpoint path, if needed, into the private worker log.
    if [[ "$mode" == recipe-mount-probe ]]; then
        [[ "${ART_NONCE:-}" =~ ^[0-9a-f]{32}$ ]] || {
            echo 'Invalid mount probe input' >&2
            exit 2
        }
        rev=''
        catalog_only=false
        if [[ ! -d "$hf_home" || ( "${TIER:-}" != fast_sanity && ! -d "$gsm" ) ]]; then
            echo 'HF cache or GSM8K directory is unavailable in the mount probe' >&2
            exit 2
        fi
        # Local Hub snapshots may use a single-component alias instead of a SHA.
        { IFS= read -r rev < "$model_cache/refs/main" || true; } 2>/dev/null
        rev="${rev#"${rev%%[![:space:]]*}"}"
        rev="${rev%"${rev##*[![:space:]]}"}"
        valid_revision=false
        if [[ "$rev" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ && "$rev" != *..* ]]; then
            valid_revision=true
        fi
        if [[ "$valid_revision" == true ]] &&
            snapshot=$(realpath "$model_cache/snapshots/$rev" 2>/dev/null) &&
            [[ -d "$snapshot" ]]; then
            if [[ "${TIER:-}" == fast_sanity ]]; then
                # Never bind a model directory that aliases a broader NAS tree.
                if [[ "$(realpath "$model_cache" 2>/dev/null)" != "$model_cache" ]]; then
                    echo 'Mount probe refused an aliased model cache' >&2
                    exit 2
                fi
            fi
        elif [[ "${PPU_CI_RECIPE_HARDWARE:-}" == zhenwu_810e && ! -e "$model_cache" && ! -L "$model_cache" ]]; then
            catalog_only=true
            SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
            if ! snapshot=$(python3 -I -B - "$MODEL_ID" "${dataset_root}/checkpoints" "${SCRIPT_DIR}/ppu_recipe_810e_checkpoints.json" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

model_id, checkpoint_root, catalog_path = sys.argv[1:]
try:
    root = Path(checkpoint_root).resolve(strict=True)
    entry = json.loads(Path(catalog_path).read_text(encoding="utf-8"))[model_id]
    if "path" in entry:
        candidates = [root / entry["path"]]
    else:
        namespace = root / "LLM" / model_id.split("/", 1)[0]
        candidates = namespace.glob(f"*/{entry['checkpoint_name']}")
    matches = set()
    for candidate in candidates:
        path = candidate.resolve()
        config = path / "config.json"
        if (
            root in path.parents and path.is_dir() and config.is_file()
            and os.access(config, os.R_OK)
            and root in config.resolve().parents
        ):
            matches.add(path)
    if len(matches) != 1:
        raise ValueError
    (path,) = matches
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(path)):
        raise ValueError
except (KeyError, OSError, RuntimeError, TypeError, ValueError):
    sys.exit(2)
print(path)
PY
            ) || [[ "$snapshot" != "$dataset_root/checkpoints/"* ]]; then
                echo 'Cannot resolve scoped 810E checkpoint in the mount probe' >&2
                exit 2
            fi
        else
            if [[ -z "$rev" ]]; then
                echo 'Mount probe found a missing or empty HF cache ref' >&2
            elif [[ "$valid_revision" != true ]]; then
                echo 'Mount probe found an unsupported revision in the HF cache' >&2
            else
                echo 'Mount probe found an unavailable snapshot in the HF cache' >&2
            fi
            exit 2
        fi
        if [[ "$snapshot" == "$hf_home/"* ]]; then
            if [[ "${TIER:-}" == fast_sanity && "$snapshot" != "$model_cache/"* ]]; then
                echo 'Snapshot points outside the selected model cache' >&2
                exit 2
            fi
            snapshot=-
        else
            if ! valid_checkpoint_path "$snapshot"; then
                echo 'Resolved snapshot is not a permitted checkpoint mount' >&2
                exit 2
            fi
        fi
        if [[ "${TIER:-}" == fast_sanity && "$catalog_only" == true ]]; then
            snapshot="catalog:$snapshot"
        fi
        printf 'PPU_RECIPE_MOUNT %s %s\n' "$ART_NONCE" "$snapshot"
        exit 0
    fi

    volumes="${dataset_root}:${dataset_root}:ro,${dg_cache_root}:${dg_cache_root}:rw"
    [[ "${PR_CANDIDATE:?}" =~ ^(true|false)$ ]] || exit 2
    if [[ "$PR_CANDIDATE" == true ]]; then
        [[ "${ART_NONCE:-}" =~ ^[0-9a-f]{32}$ &&
            "${MOUNT_JOB_NAME:-}" =~ ^[a-z0-9][a-z0-9-]*$ ]] || exit 2
        log_file="${MOUNT_LOG_DIR:?}/${MOUNT_JOB_NAME}/monitor.log"
        prefix="[worker-0] PPU_RECIPE_MOUNT ${ART_NONCE} "
        if [[ ! -f "$log_file" || -L "$log_file" ]] ||
            ! snapshot=$(awk -v prefix="$prefix" 'index($0, prefix) == 1 {sub(/\r$/, ""); print substr($0, length(prefix) + 1)}' "$log_file" | sort -u) ||
            { [[ "$snapshot" != - ]] && ! valid_checkpoint_path "${snapshot#catalog:}"; }; then
            echo 'Missing or invalid scoped PR model mounts from the probe' >&2
            exit 2
        fi
        if [[ "$mode" == recipe-fast-mounts ]]; then
            volumes="${dg_cache_root}:${dg_cache_root}:ro"
            if [[ "$snapshot" == catalog:* ]]; then
                snapshot="${snapshot#catalog:}"
            else
                volumes+=",${model_cache}:${model_cache}:ro"
            fi
        else
            [[ "$snapshot" != catalog:* ]] || exit 2
            volumes="${hf_home}:${hf_home}:ro,${gsm}:${gsm}:ro,${dg_cache_root}:${dg_cache_root}:rw"
        fi
        if [[ "$snapshot" != - ]]; then
            volumes+=",${snapshot}:${snapshot}:ro"
        fi
    fi
    for value in "$dataset_root" "$dg_cache_root" "$volumes"; do
        printf '::add-mask::%s\n' "$value"
    done
    printf 'volumes=%s\n' "$volumes" >> "${GITHUB_OUTPUT:?}"
    exit 0
fi
case "${mode}" in
    pin-ut|upstream-reuse|recipe-sanity|model-test|ppu-probe-bisect) ;;
    *) printf 'Unknown K8s pod runtime mode: %s\n' "${mode}" >&2; exit 2 ;;
esac

: "${SOURCE_DIR:?SOURCE_DIR is required}"
: "${SAIL_K8S_SOURCE_REL:?SAIL_K8S_SOURCE_REL is required}"
: "${SAIL_K8S_WHEELS_REL:?SAIL_K8S_WHEELS_REL is required}"
: "${SAIL_K8S_ART_NONCE:?SAIL_K8S_ART_NONCE is required}"
: "${PPU_CI_SOURCE_SHA:?PPU_CI_SOURCE_SHA is required}"
: "${PPU_CI_DEVICE_COUNT:?PPU_CI_DEVICE_COUNT is required}"
: "${PPU_CI_REQUIRE_PR_ARTIFACT:?PPU_CI_REQUIRE_PR_ARTIFACT is required}"

_validate_rel() {
    local label=$1 rel=$2
    [[ "${rel}" =~ ^\.ppu-[a-z0-9-]+-[0-9]+-[0-9]+$ ]] || {
        printf 'Invalid %s: %s\n' "${label}" "${rel}" >&2
        exit 2
    }
}

_validate_rel "SAIL_K8S_SOURCE_REL" "${SAIL_K8S_SOURCE_REL}"
_validate_rel "SAIL_K8S_WHEELS_REL" "${SAIL_K8S_WHEELS_REL}"
if [[ "${mode}" == pin-ut || "${mode}" == upstream-reuse || "${mode}" == ppu-probe-bisect ]]; then
    : "${SAIL_K8S_UPSTREAM_REL:?SAIL_K8S_UPSTREAM_REL is required}"
    _validate_rel "SAIL_K8S_UPSTREAM_REL" "${SAIL_K8S_UPSTREAM_REL}"
fi

[[ "${SAIL_K8S_ART_NONCE}" =~ ^[0-9a-f]{32}$ ]] || {
    echo "SAIL_K8S_ART_NONCE must be a 32-character lowercase hex nonce" >&2
    exit 2
}

max_device_count=8
if [[ "${mode}" == "recipe-sanity" && "${PPU_CI_RECIPE_HARDWARE:-}" == "zhenwu_810e" ]]; then
    max_device_count=16
fi
if [[ ! "${PPU_CI_DEVICE_COUNT}" =~ ^[1-9][0-9]?$ ]] ||
    (( PPU_CI_DEVICE_COUNT > max_device_count )); then
    echo "PPU_CI_DEVICE_COUNT must be between 1 and ${max_device_count}" >&2
    exit 2
fi
[[ "${PPU_CI_REQUIRE_PR_ARTIFACT}" =~ ^(true|false)$ ]] || {
    echo "PPU_CI_REQUIRE_PR_ARTIFACT must be true or false" >&2
    exit 2
}
skip_wheel_install="${PPU_CI_SKIP_WHEEL_INSTALL:-false}"
if [[ "$mode" == ppu-probe-bisect ]]; then
    if [[ -n "${SAIL_K8S_CURSOR_REL:-}" ]]; then
        _validate_rel "SAIL_K8S_CURSOR_REL" "${SAIL_K8S_CURSOR_REL}"
    fi
    [[ "$PPU_CI_DEVICE_COUNT" == 1 && "$PPU_CI_REQUIRE_PR_ARTIFACT" == false && "$skip_wheel_install" == false ]] || {
        echo 'ppu-probe-bisect requires one device and non-PR candidate wheels' >&2
        exit 2
    }
fi
if [[ "${skip_wheel_install}" == "true" ]]; then
    [[ "${mode}" == "recipe-sanity" && "${TIER:-}" == "model_sanity" &&
       "${PPU_CI_REQUIRE_PR_ARTIFACT}" == "false" &&
       "${PPU_CI_RUNTIME_IMAGE_DIGEST:-}" =~ ^@sha256:[0-9a-f]{64}$ ]] || {
        echo "Prebuilt Nightly requires model_sanity and a valid image digest" >&2
        exit 2
    }
elif [[ "${skip_wheel_install}" != "false" ]]; then
    echo "PPU_CI_SKIP_WHEEL_INSTALL must be true or false" >&2
    exit 2
fi

_classify_device_var() {
    local var_name=$1 allow_wildcard=$2
    _dev_state=""
    _dev_canon=""
    _dev_count=0
    if [[ -z "${!var_name+x}" ]]; then
        _dev_state="unset"
        return 0
    fi
    local raw="${!var_name}"
    raw="${raw#"${raw%%[![:space:]]*}"}"
    raw="${raw%"${raw##*[![:space:]]}"}"
    if [[ -z "${raw}" ]]; then
        _dev_state="disabled"
        return 0
    fi
    case "${raw}" in
        [Aa][Ll][Ll])
            if [[ "${allow_wildcard}" == "true" ]]; then
                _dev_state="wildcard"
                return 0
            fi
            echo "Wildcard 'all' is not supported in ${var_name}" >&2
            exit 2
            ;;
        [Vv][Oo][Ii][Dd]|[Nn][Oo][Nn][Ee]|[Nn][Oo][Dd][Ee][Vv][Ff][Ii][Ll][Ee][Ss]|-1)
            _dev_state="disabled"
            return 0
            ;;
    esac
    if [[ "${raw}" == *, || "${raw}" == ,* || "${raw}" == *,,* ]]; then
        echo "Malformed empty device entry in ${var_name}" >&2
        exit 2
    fi
    local IFS=','
    local -a parts=()
    read -r -a parts <<< "${raw}"
    local tok="" canon="" count=0
    for tok in "${parts[@]}"; do
        tok="${tok#"${tok%%[![:space:]]*}"}"
        tok="${tok%"${tok##*[![:space:]]}"}"
        if [[ -z "${tok}" ]] || ! [[ "${tok}" =~ ^([0-9]+|(GPU|PPU|MIG)-[A-Za-z0-9-]+)$ ]]; then
            echo "Invalid device token in ${var_name}" >&2
            exit 2
        fi
        if [[ ",${canon}," == *",${tok},"* ]]; then
            echo "Duplicate device token in ${var_name}" >&2
            exit 2
        fi
        canon="${canon:+${canon},}${tok}"
        count=$((count + 1))
    done
    _dev_state="list"
    _dev_canon="${canon}"
    _dev_count="${count}"
}

_classify_device_var NVIDIA_VISIBLE_DEVICES true
nvidia_state="${_dev_state}"
nvidia_canon="${_dev_canon}"
nvidia_count="${_dev_count}"

_classify_device_var CUDA_VISIBLE_DEVICES false
cuda_state="${_dev_state}"
cuda_canon="${_dev_canon}"
cuda_count="${_dev_count}"

local_ordinals="0"
for ((idx = 1; idx < PPU_CI_DEVICE_COUNT; idx++)); do
    local_ordinals+=",${idx}"
done

resolved_count=0
if [[ "${nvidia_state}" == "list" && "${cuda_state}" == "list" ]]; then
    if [[ "${nvidia_count}" -ne "${PPU_CI_DEVICE_COUNT}" ]]; then
        printf 'Assigned visible device count (%s) does not match PPU_CI_DEVICE_COUNT (%s)\n' \
            "${nvidia_count}" "${PPU_CI_DEVICE_COUNT}" >&2
        exit 2
    fi
    if [[ "${nvidia_canon}" != "${cuda_canon}" && "${cuda_canon}" != "${local_ordinals}" ]]; then
        echo "Conflicting visible device assignments in NVIDIA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES" >&2
        exit 2
    fi
    resolved_count="${nvidia_count}"
elif [[ "${nvidia_state}" == "list" ]]; then
    if [[ "${cuda_state}" == "disabled" ]]; then
        echo "Conflicting visible device assignments: CUDA_VISIBLE_DEVICES disables devices assigned by NVIDIA_VISIBLE_DEVICES" >&2
        exit 2
    fi
    resolved_count="${nvidia_count}"
elif [[ "${cuda_state}" == "list" ]]; then
    if [[ "${nvidia_state}" == "disabled" ]]; then
        echo "Conflicting visible device assignments: NVIDIA_VISIBLE_DEVICES disables devices assigned by CUDA_VISIBLE_DEVICES" >&2
        exit 2
    fi
    resolved_count="${cuda_count}"
else
    echo "No visible PPU devices assigned in NVIDIA_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi

if [[ "${resolved_count}" -ne "${PPU_CI_DEVICE_COUNT}" ]]; then
    printf 'Assigned visible device count (%s) does not match PPU_CI_DEVICE_COUNT (%s)\n' \
        "${resolved_count}" "${PPU_CI_DEVICE_COUNT}" >&2
    exit 2
fi

staged_root="$(realpath "${SOURCE_DIR}")"
root_prefix="${SAIL_K8S_CONTAINER_ROOT:-}"
if [[ -n "${root_prefix}" ]]; then
    mkdir -p "${root_prefix}"
    root_prefix="$(realpath "${root_prefix}")"
fi

source_dir="${root_prefix}/source"
wheels_dir="${root_prefix}/wheels"
upstream_dir="${root_prefix}/upstream"
artifacts_dir="${root_prefix}/artifacts"

if [[ ! -d "${staged_root}/${SAIL_K8S_SOURCE_REL}" || -L "${staged_root}/${SAIL_K8S_SOURCE_REL}" ]]; then
    echo "Staged SAIL source directory is missing or invalid" >&2
    exit 2
fi
if [[ ! -d "${staged_root}/${SAIL_K8S_WHEELS_REL}" || -L "${staged_root}/${SAIL_K8S_WHEELS_REL}" ]]; then
    echo "Staged wheels directory is missing or invalid" >&2
    exit 2
fi

rm -rf "${source_dir}" "${wheels_dir}" "${artifacts_dir}"
mv "${staged_root}/${SAIL_K8S_SOURCE_REL}" "${source_dir}"
mv "${staged_root}/${SAIL_K8S_WHEELS_REL}" "${wheels_dir}"
mkdir -p "${artifacts_dir}"
chmod 0700 "${artifacts_dir}"

if [[ "${mode}" == pin-ut || "${mode}" == upstream-reuse || "${mode}" == ppu-probe-bisect ]]; then
    if [[ ! -d "${staged_root}/${SAIL_K8S_UPSTREAM_REL}" || -L "${staged_root}/${SAIL_K8S_UPSTREAM_REL}" ]]; then
        echo "Staged upstream source directory is missing or invalid" >&2
        exit 2
    fi
    rm -rf "${upstream_dir}"
    mv "${staged_root}/${SAIL_K8S_UPSTREAM_REL}" "${upstream_dir}"
    if [[ "$mode" == ppu-probe-bisect ]]; then
        # prepare-bisect fetches objects without checking out a working tree.
        [[ -d "${upstream_dir}/.git" && ! -L "${upstream_dir}/.git" ]] || {
            echo 'Staged bisect repository is missing .git' >&2
            exit 2
        }
        if [[ -n "${SAIL_K8S_CURSOR_REL:-}" ]]; then
            cursor="${staged_root}/${SAIL_K8S_CURSOR_REL}"
            [[ -d "$cursor" && ! -L "$cursor" ]] || { echo 'Invalid staged cursor directory' >&2; exit 2; }
            [[ ! -e "${root_prefix}/cursor" && ! -L "${root_prefix}/cursor" ]] || exit 2
            mv -- "$cursor" "${root_prefix}/cursor"
        fi
    elif [[ ! -f "${upstream_dir}/vllm/__init__.py" ]]; then
        echo "Staged upstream checkout is missing vllm/__init__.py" >&2
        exit 2
    fi
fi

cleanup_and_pack() {
    local code=$?
    trap - EXIT
    set +e
    local smoke_log="${SAIL_K8S_SMOKE_SERVE_LOG:-/tmp/vllm_serve.log}"
    if [[ "${mode}" == "model-test" && ! -e "${artifacts_dir}/serve.log" && -f "${smoke_log}" && ! -L "${smoke_log}" ]]; then
        cp "${smoke_log}" "${artifacts_dir}/serve.log" >/dev/null 2>&1 || true
    fi
    if [[ -d "${artifacts_dir}" && ! -L "${artifacts_dir}" ]]; then
        local py_bin
        py_bin="$(command -v python3 || command -v python || true)"
        if [[ -n "${py_bin}" ]]; then
            local pack_rc=0
            "${py_bin}" -I -B - "${artifacts_dir}" "${SAIL_K8S_ART_NONCE}" "${TIER:-}" <<'PY' || pack_rc=$?
import base64
import hashlib
import io
import os
import stat
import sys
import tarfile

art_root = os.path.realpath(sys.argv[1])
nonce = sys.argv[2]
tier = sys.argv[3]
max_log_bytes = 2 * 1024 * 1024
max_structured_bytes = 24 * 1024 * 1024
max_total_bytes = 32 * 1024 * 1024
total_bytes = 0

entries = []
for dirpath, dirs, files in os.walk(art_root, topdown=True, followlinks=False):
    dirs[:] = [
        d for d in sorted(dirs)
        if not os.path.islink(os.path.join(dirpath, d))
    ]
    if tier == "model_sanity" and dirpath == os.path.join(art_root, "results"):
        # The runner has already compiled these work directories into
        # summary.json and the per-question baseline.
        dirs[:] = [d for d in dirs if d not in {"evalscope", "bench"}]
    for fname in sorted(files):
        full = os.path.join(dirpath, fname)
        try:
            st = os.lstat(full)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        rel = os.path.relpath(full, art_root).replace(os.sep, "/")
        is_log = rel.endswith((".log", ".txt"))
        entries.append((is_log, rel, full, st.st_size))

entries.sort(key=lambda item: (item[0], item[1]))

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for is_log, rel, full, fsize in entries:
        if not is_log and (fsize > max_structured_bytes or total_bytes + fsize > max_total_bytes):
            msg = f"Structured artifact {rel} exceeds size budget ({fsize} bytes)"
            print(msg, file=sys.stderr, flush=True)
            print(f"SAIL_K8S_ARTIFACT_BUNDLE_ERROR {nonce} oversized_structured_artifact rel={rel} bytes={fsize}", flush=True)
            sys.exit(1)
        try:
            with open(full, "rb") as handle:
                if is_log and fsize > max_log_bytes:
                    handle.seek(fsize - max_log_bytes)
                    payload = b"[truncated to last 2 MiB]\n" + handle.read(max_log_bytes)
                else:
                    payload = handle.read()
        except OSError:
            continue
        if not is_log and (len(payload) > max_structured_bytes or total_bytes + len(payload) > max_total_bytes):
            msg = f"Structured artifact {rel} exceeds size budget ({len(payload)} bytes)"
            print(msg, file=sys.stderr, flush=True)
            print(f"SAIL_K8S_ARTIFACT_BUNDLE_ERROR {nonce} oversized_structured_artifact rel={rel} bytes={len(payload)}", flush=True)
            sys.exit(1)
        if total_bytes + len(payload) > max_total_bytes:
            continue
        total_bytes += len(payload)
        info = tarfile.TarInfo(name=rel)
        info.size = len(payload)
        info.mode = 0o600
        info.type = tarfile.REGTYPE
        info.mtime = 0
        info.uid = 0
        info.gid = 0
        info.uname = ""
        info.gname = ""
        tf.addfile(info, io.BytesIO(payload))

raw = buf.getvalue()
digest = hashlib.sha256(raw).hexdigest()
b64 = base64.b64encode(raw).decode("ascii")
chunks = [b64[i:i + 76] for i in range(0, len(b64), 76)]
print(f"SAIL_K8S_ARTIFACT_BUNDLE_BEGIN {nonce} sha256={digest} bytes={len(raw)}", flush=True)
for idx, chunk in enumerate(chunks):
    print(f"SAIL_K8S_ARTIFACT_BUNDLE_CHUNK {nonce} {idx} {chunk}", flush=False)
print(f"SAIL_K8S_ARTIFACT_BUNDLE_END {nonce} chunks={len(chunks)}", flush=True)
PY
            if [[ "${pack_rc}" -ne 0 && "${code}" -eq 0 ]]; then
                code=${pack_rc}
            fi
        fi
    fi
    exit "${code}"
}
trap cleanup_and_pack EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

verified_vllm_commit=$(tr -d '[:space:]' < "${source_dir}/.github/vllm-main-verified.commit")
candidate_vllm_commit="${PPU_CI_CANDIDATE_UPSTREAM_COMMIT:-}"
if [[ -n "${candidate_vllm_commit}" ]]; then
    [[ "${candidate_vllm_commit}" =~ ^[0-9a-f]{40}$ ]] || {
        echo "PPU_CI_CANDIDATE_UPSTREAM_COMMIT must be an immutable SHA-1 value" >&2
        exit 2
    }
    if [[ -n "${PPU_CI_EXPECTED_VLLM_COMMIT:-}" && "${PPU_CI_EXPECTED_VLLM_COMMIT}" != "${candidate_vllm_commit}" ]]; then
        echo "PPU_CI_EXPECTED_VLLM_COMMIT must match PPU_CI_CANDIDATE_UPSTREAM_COMMIT" >&2
        exit 2
    fi
fi
expected_vllm_commit="${PPU_CI_EXPECTED_VLLM_COMMIT:-${candidate_vllm_commit:-${verified_vllm_commit}}}"
expected_sail_commit="${PPU_CI_WHEEL_SOURCE_SHA:-${PPU_CI_SOURCE_SHA}}"
for commit in "${verified_vllm_commit}" "${expected_vllm_commit}" "${expected_sail_commit}" "${PPU_CI_SOURCE_SHA}"; do
    [[ "${commit}" =~ ^[0-9a-f]{40}$ ]] || {
        echo "PPU CI expected commits must be immutable SHA-1 values" >&2
        exit 2
    }
done

_probe_torch_device_count() {
    local cuda_override=${1-}
    local py_bin="" cand="" out=""
    local -a env_cmd=(env -u CUDA_VISIBLE_DEVICES)
    if [[ -n "${cuda_override}" ]]; then
        env_cmd=(env "CUDA_VISIBLE_DEVICES=${cuda_override}" NVIDIA_VISIBLE_DEVICES=void)
    fi
    for cand in python python3; do
        py_bin="$(command -v "${cand}" 2>/dev/null || true)"
        [[ -n "${py_bin}" ]] || continue
        out="$(
            cd /tmp && "${env_cmd[@]}" "${py_bin}" -I -B -c 'import torch; print(int(torch.cuda.device_count()))' 2>/dev/null || true
        )"
        if [[ "${out}" =~ ^[0-9]+$ ]]; then
            printf '%s\n' "${out}"
            return 0
        fi
    done
    printf 'unavailable\n'
}

unmasked_count="$(_probe_torch_device_count)"
resolved_cuda=""
if [[ "${unmasked_count}" =~ ^[0-9]+$ ]]; then
    if (( unmasked_count < PPU_CI_DEVICE_COUNT )); then
        printf 'Container exposes %s PPU device(s), expected at least %s\n' \
            "${unmasked_count}" "${PPU_CI_DEVICE_COUNT}" >&2
        exit 2
    elif (( unmasked_count == PPU_CI_DEVICE_COUNT )); then
        # Isolated non-privileged K8s pods only mount the allocated cards,
        # so PyTorch/CUDA enumerates them as 0..K-1 rather than host indices.
        if [[ "${cuda_state}" == "list" ]]; then
            if [[ "${cuda_canon}" == "${local_ordinals}" ]]; then
                resolved_cuda="${local_ordinals}"
            else
                probe_count="$(_probe_torch_device_count "${cuda_canon}")"
                if [[ "${probe_count}" =~ ^[0-9]+$ && "${probe_count}" -eq "${PPU_CI_DEVICE_COUNT}" ]]; then
                    resolved_cuda="${cuda_canon}"
                elif [[ "${nvidia_state}" == "list" && "${cuda_canon}" != "${nvidia_canon}" ]]; then
                    echo "Conflicting visible device assignments in NVIDIA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES" >&2
                    exit 2
                else
                    printf 'CUDA_VISIBLE_DEVICES=%s exposes %s PPU device(s), expected %s\n' \
                        "${cuda_canon}" "${probe_count}" "${PPU_CI_DEVICE_COUNT}" >&2
                    exit 2
                fi
            fi
        else
            resolved_cuda="${local_ordinals}"
        fi
    else
        # Privileged or unisolated containers see more host devices and keep host indices.
        if [[ "${nvidia_state}" == "list" && "${cuda_state}" == "list" && "${nvidia_canon}" != "${cuda_canon}" ]]; then
            echo "Conflicting visible device assignments in NVIDIA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES" >&2
            exit 2
        fi
        resolved_cuda="${nvidia_canon:-${cuda_canon}}"
    fi
    masked_count="$(_probe_torch_device_count "${resolved_cuda}")"
    if [[ ! "${masked_count}" =~ ^[0-9]+$ || "${masked_count}" -ne "${PPU_CI_DEVICE_COUNT}" ]]; then
        printf 'Resolved CUDA_VISIBLE_DEVICES=%s exposes %s PPU device(s), expected %s\n' \
            "${resolved_cuda}" "${masked_count}" "${PPU_CI_DEVICE_COUNT}" >&2
        exit 2
    fi
else
    if [[ "${nvidia_state}" == "list" && "${cuda_state}" == "list" && "${nvidia_canon}" != "${cuda_canon}" ]]; then
        echo "Conflicting visible device assignments in NVIDIA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES" >&2
        exit 2
    fi
    if [[ "${cuda_state}" == "list" ]]; then
        resolved_cuda="${cuda_canon}"
    elif [[ "${nvidia_canon}" == "${local_ordinals}" ]]; then
        resolved_cuda="${local_ordinals}"
    else
        printf 'Unable to probe container PPU isolation to safely map NVIDIA_VISIBLE_DEVICES=%s\n' \
            "${nvidia_canon}" >&2
        exit 2
    fi
fi

printf '[k8s-entrypoint] requested=%s unmasked=%s resolved_cuda=%s\n' \
    "${PPU_CI_DEVICE_COUNT}" "${unmasked_count}" "${resolved_cuda}" >&2

# Propagate validated K8s PPU device visibility to CUDA_VISIBLE_DEVICES while disabling container-toolkit wildcard mounts.
export CUDA_VISIBLE_DEVICES="${resolved_cuda}"
export NVIDIA_VISIBLE_DEVICES=void
export PYTHONPYCACHEPREFIX=/tmp/pycache
export HF_MODULES_CACHE=/tmp/hf-modules
if [[ "${skip_wheel_install}" == "true" ]]; then
    export WHEELS_DIR=""
else
    export WHEELS_DIR="${wheels_dir}"
fi
export REQUIRE_PR_ARTIFACT="${PPU_CI_REQUIRE_PR_ARTIFACT}"
export PPU_CI_SKIP_WHEEL_INSTALL="${skip_wheel_install}"
export EXPECTED_VLLM_COMMIT="${expected_vllm_commit}"
export EXPECTED_SAIL_COMMIT="${expected_sail_commit}"
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_RUST_BENCH=0
if [[ -n "${candidate_vllm_commit}" ]]; then
    export VLLM_SAIL_CANDIDATE_UPSTREAM_COMMIT="${candidate_vllm_commit}"
fi

prepare_recipe_environment() {
    dataset_root="${PPU_CI_DATASET_ROOT:-${dataset_root}}"
    dg_cache_root="${PPU_CI_DG_CACHE_DIR:-${dg_cache_root}}"
    if [[ -n "${PPU_CI_RECIPE_HARDWARE:-}" ]]; then
        python -I -B - "${PPU_CI_RECIPE_HARDWARE}" <<'PY'
import sys

import torch

expected = {"zhenwu_m890": (8, 9), "zhenwu_810e": (8, 0)}[sys.argv[1]]
actual = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
if not actual or any(capability != expected for capability in actual):
    raise SystemExit(f"Expected {sys.argv[1]} capability {expected}, got {actual}")
PY
    fi
    export HF_HOME="${PPU_CI_HF_HOME:-${dataset_root}/hf_cache}"
    if [[ "$mode" == recipe-sanity && "${TIER:-fast_sanity}" == fast_sanity &&
          "$PPU_CI_REQUIRE_PR_ARTIFACT" == true ]]; then
        # A catalog-only 810E checkpoint has no HF mount. Keep HF_HOME next
        # to checkpoints so the offline asset resolver finds the same path.
        mkdir -p "$HF_HOME/hub"
        # A timed-out seed leaves only complete kernels in the writable tree.
        local cache script_dir
        script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
        cache="$(mktemp -d "${TMPDIR:-/tmp}/ppu-dgcache.XXXXXX")"
        mkdir "$cache/warm"
        timeout 10s python3 -IS "$script_dir/ppu_k8s_dgcache.py" "$dg_cache_root" "$cache" || true
        rm -rf -- "$cache/pending_dir"
        dg_cache_root="$cache/warm"
    fi
    [[ -d "${HF_HOME}" ]] || { echo "PPU_CI_HF_HOME is not a directory" >&2; exit 2; }
    [[ -d "${dg_cache_root}" ]] || { echo "PPU_CI_DG_CACHE_DIR is not a directory" >&2; exit 2; }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export DG_JIT_CACHE_DIR="${dg_cache_root}" DG_CACHE_DIR="${dg_cache_root}"
}

case "${mode}" in
    pin-ut)
        export VLLM_SOURCE_ROOT="${upstream_dir}"
        export UT_RESULTS_DIR="${artifacts_dir}"
        bash "${source_dir}/scripts/ci/ppu_pin_ut.sh"
        ;;
    upstream-reuse)
        export HF_HOME="${HF_HOME:-/nas_aisw/datasets/hf_cache}"
        checkpoint_root="${PPU_CI_REUSE_CHECKPOINT_ROOT:-/nas_aisw/datasets/checkpoints/LLM}"
        [[ -d "${HF_HOME}/hub" ]] || {
            echo "HF_HOME must contain the offline hub cache" >&2
            exit 2
        }
        [[ -d "${checkpoint_root}" ]] || {
            echo "Reuse checkpoint root is missing" >&2
            exit 2
        }
        export HF_HUB_CACHE="${HF_HOME}/hub"
        export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
        export TRANSFORMERS_CACHE="${HF_HOME}/hub"
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export REUSE_CHECKPOINT_ROOT="${checkpoint_root}"
        export VLLM_SOURCE_ROOT="${upstream_dir}"
        export REUSE_RESULTS_DIR="${artifacts_dir}/reuse"
        export REUSE_CARDS="${PPU_CI_DEVICE_COUNT}"
        export TESTED_SAIL_COMMIT="${PPU_CI_SOURCE_SHA}"
        bash "${source_dir}/scripts/ci/ppu_upstream_reuse.sh"
        ;;
    recipe-sanity)
        : "${MODEL_ID:?MODEL_ID is required for recipe-sanity}"
        : "${RECIPE_PATH:?RECIPE_PATH is required for recipe-sanity}"
        : "${POLICY_PATH:?POLICY_PATH is required for recipe-sanity}"
        prepare_recipe_environment
        export PPU_RECIPE_SOURCE_SHA="${PPU_CI_SOURCE_SHA}"
        export PPU_CI_DEVICE_COUNT
        export TIER="${TIER:-fast_sanity}"
        if [[ "${TIER}" == "model_sanity" ]]; then
            export GSM8K_DATASET_PATH="${dataset_root}/datasets/vision/EvalScope/data/gsm8k/v2/gsm8k"
            [[ -r "${GSM8K_DATASET_PATH}" && -d "${GSM8K_DATASET_PATH}" && -r "${HF_HOME}/hub" ]] || {
                echo "GSM8K dataset is missing from the runner mount" >&2
                exit 2
            }
        fi
        export VARIANT="${VARIANT:-}"
        export PRESET="${PRESET:-}"
        export LAYER_MODE="${LAYER_MODE:-auto}"
        export PPU_CI_QUEUE_S="${PPU_CI_QUEUE_S:-0}"
        export RESULTS_DIR="${artifacts_dir}"
        export VLLM_PORT="${VLLM_PORT:-9985}"
        recipe_command=(bash "${source_dir}/scripts/ci/ppu_e2e_recipe_sanity.sh")
        if [[ -n "${SAIL_K8S_RECIPE_TIMEOUT_MINUTES:-}" ]]; then
            if [[ ! "${SAIL_K8S_RECIPE_TIMEOUT_MINUTES}" =~ ^[1-9][0-9]{0,2}$ ]]; then
                echo "SAIL_K8S_RECIPE_TIMEOUT_MINUTES must be a positive integer" >&2
                exit 2
            fi
            # Keep the artifact packer outside the workload's signal group.
            recipe_command=(timeout --kill-after=15s "${SAIL_K8S_RECIPE_TIMEOUT_MINUTES}m" "${recipe_command[@]}")
        fi
        "${recipe_command[@]}"
        ;;
    ppu-probe-bisect)
        [[ "${TARGET_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || {
            echo 'Invalid bisect target SHA' >&2; exit 2
        }
        [[ "${CONTROL_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || {
            echo 'Invalid bisect control SHA' >&2; exit 2
        }
        PPU_CI_RECIPE_HARDWARE="${PPU_CI_RECIPE_HARDWARE:-zhenwu_m890}"
        [[ "${PPU_CI_RECIPE_HARDWARE}" == zhenwu_m890 ]] || {
            echo 'ppu-probe-bisect requires zhenwu_m890 hardware' >&2; exit 2
        }
        prepare_recipe_environment
        if [[ -f "${upstream_dir}/.git/HEAD" ]] && ! git -C "${upstream_dir}" remote get-url origin >/dev/null 2>&1; then
            git -C "${upstream_dir}" remote add origin "${SAIL_UPSTREAM_GIT_URL:-https://github.com/vllm-project/vllm.git}"
        fi
        export PPU_CI_SOURCE_SHA PPU_CI_WHEEL_SOURCE_SHA PPU_CI_DEVICE_COUNT PPU_CI_RECIPE_HARDWARE
        export SAIL_ROOT="${source_dir}" SAIL_UPSTREAM_DIR="${upstream_dir}" SAIL_WHEELS_DIR="${wheels_dir}/vllm-sail"
        (
            bisect_work_dir="$(mktemp -d "${TMPDIR:-/tmp}/ppu-probe-bisect.XXXXXX")"
            trap 'rm -rf -- "$bisect_work_dir"' EXIT
            art_real="$(realpath "${artifacts_dir}")"
            work_real="$(realpath "${bisect_work_dir}")"
            if [[ "${work_real}" == "${art_real}" || "${work_real}" == "${art_real}/"* || "${art_real}" == "${work_real}/"* ]]; then
                echo 'SAIL_BISECT_WORK_DIR must reside outside artifacts_dir' >&2
                exit 2
            fi
            export SAIL_BISECT_WORK_DIR="${bisect_work_dir}"
            cursor_args=()
            if [[ -n "${SAIL_K8S_CURSOR_REL:-}" && -f "${root_prefix}/cursor/cursor.json" && ! -L "${root_prefix}/cursor/cursor.json" ]]; then
                cursor_args=(--cursor-file "${root_prefix}/cursor/cursor.json")
            fi
            # Evaluated by bisect separately for each candidate, not by this shell.
            # shellcheck disable=SC2016
            probe_cmd='
              set -euo pipefail
              python3 "${SAIL_ROOT}/scripts/ci/ppu_upstream_post_merge.py" ppu-bisect-probe \
                --in-container \
                --vllm-repo "${SAIL_UPSTREAM_DIR}" \
                --sail-root "${SAIL_ROOT}" \
                --sail-wheels-dir "${SAIL_WHEELS_DIR}" \
                --bisect-dir "${SAIL_BISECT_WORK_DIR}" \
                --candidate-sha "${CANDIDATE_SHA}" \
                --verified-pin-file "${SAIL_ROOT}/.github/vllm-main-verified.commit" \
                --output-json "${PROBE_RESULT_JSON}"
            '
            python3 "${source_dir}/scripts/ci/ppu_upstream_post_merge.py" bisect \
                --acceptance-digest "${ACCEPTANCE_DIGEST:-}" \
                --vllm-repo "${upstream_dir}" \
                --last-green-sha "${CONTROL_SHA}" \
                --fallback-green-shas "${FALLBACK_GREEN_SHAS:-}" \
                ${cursor_args[@]+"${cursor_args[@]}"} \
                --verified-pin-file "${source_dir}/.github/vllm-main-verified.commit" \
                --red-sha "${TARGET_SHA}" \
                --probe-cmd "${probe_cmd}" \
                --default-stage ppu_probe_smoke \
                --output-json "${artifacts_dir}/bisect-result.json" >/dev/null || true
        )
        ;;
    model-test)
        MODEL_ID=${MODEL_ID:-${MODEL_PATH:-}}
        : "${MODEL_ID:?MODEL_ID or legacy MODEL_PATH is required for model-test}"
        : "${SERVED_NAME:?SERVED_NAME is required for model-test}"
        : "${TP_SIZE:?TP_SIZE is required for model-test}"
        [[ "${MODEL_ID}" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || {
            echo "MODEL_ID must be an owner/name Hugging Face ID" >&2
            exit 2
        }
        export HF_HOME="${HF_HOME:-/nas_aisw/datasets/hf_cache}"
        [[ -d "${HF_HOME}" ]] || { echo "HF_HOME is not a directory" >&2; exit 2; }
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export EXTRA_SERVE_FLAGS="${EXTRA_SERVE_FLAGS:-}"
        export SERVE_LOG="${artifacts_dir}/serve.log"
        bash "${source_dir}/scripts/ci/ppu_e2e_smoke.sh"
        ;;
esac
