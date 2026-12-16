FROM ghcr.io/actions/actions-runner:latest

USER root
RUN apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      g++ \
      make \
      cmake \
      ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/cpu-ut/python
RUN uv python install 3.10 3.11 3.12 3.13 --no-cache && \
    chmod -R a+rX /opt/cpu-ut
RUN find /opt/cpu-ut/python -type f -name 'libpython*.so*' -exec dirname {} \; | sort -u > /etc/ld.so.conf.d/cpu-ut-python.conf && \
    test -s /etc/ld.so.conf.d/cpu-ut-python.conf && \
    /sbin/ldconfig

COPY requirements/dev.txt /tmp/requirements-dev.txt
RUN <<'SH'
set -eu
export UV_CACHE_DIR=/tmp/cpu-ut-uv-cache
for ver in 3.10 3.11 3.12 3.13; do
    uv venv --python "$ver" --seed "/opt/cpu-ut/venv/$ver" --managed-python
    uv pip install --python "/opt/cpu-ut/venv/$ver/bin/python" -r /tmp/requirements-dev.txt pytest-xdist
done
rm -rf "$UV_CACHE_DIR" /tmp/requirements-dev.txt
chmod -R a+rX /opt/cpu-ut/venv
SH

RUN <<'SH'
set -eu
cmake_version=$(cmake --version | awk 'NR == 1 {print $3}')
dpkg --compare-versions "$cmake_version" ge 3.26
c++ --version
make --version
for ver in 3.10 3.11 3.12 3.13; do
    runuser -u runner -- env -i PATH=/usr/bin:/bin "/opt/cpu-ut/venv/$ver/bin/python" -B - "$ver" <<'PY'
import importlib.util
import sys

assert sys.version_info[:2] == tuple(map(int, sys.argv[1].split("."))), sys.version
assert importlib.util.find_spec("torch") is None
assert importlib.util.find_spec("vllm") is None
import pytest, pytest_cov, xdist, transformers, pydantic, yaml, setuptools_scm, ruff
PY
done
SH

USER runner
