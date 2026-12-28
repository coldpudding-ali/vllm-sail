# SPDX-License-Identifier: Apache-2.0
"""Seed a pod-local DeepGEMM cache from a concurrently updated RO export."""

import os
import shutil
import stat
import sys
from pathlib import Path


def _entries(directory):
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.name.startswith((".", "tmp")):
                yield Path(entry.path)


def _inventory(path):
    info = path.lstat()
    if stat.S_ISREG(info.st_mode):
        yield path, info
    elif stat.S_ISDIR(info.st_mode):
        yield path, info
        for child in _entries(path):
            yield from _inventory(child)


def seed(source: Path, cache: Path, budget: int = 512 * 1024 * 1024) -> None:
    candidates = []
    try:
        for path in _entries(source):
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode):
                candidates.append((info.st_mtime_ns, path))
    except OSError:
        return

    pending = cache / "pending_dir"
    for _, entry in sorted(candidates, reverse=True):
        if budget < 4096:
            break
        try:
            # Plan the entire kernel before writing anything. Never follow
            # symlinks or publish a directory assembled across two revisions.
            plan = list(_inventory(entry))
            size = sum(s.st_size for _, s in plan if stat.S_ISREG(s.st_mode))
            if not size or size > budget:
                continue
            pending.mkdir()
            for path, info in plan:
                target = pending / path.relative_to(source)
                if stat.S_ISDIR(info.st_mode):
                    target.mkdir()
                else:
                    shutil.copyfile(path, target, follow_symlinks=False)
                    if target.is_symlink() or target.stat().st_size != info.st_size:
                        raise OSError("cache file changed while copying")
            for path, info in plan:
                current = path.lstat()
                if (
                    current.st_ino != info.st_ino
                    or current.st_mtime_ns != info.st_mtime_ns
                ):
                    raise OSError("cache entry changed while copying")
            (pending / entry.name).replace(cache / "warm" / entry.name)
            budget -= size
        except OSError:
            # A trusted writer may replace a file or evict the whole entry.
            continue
        finally:
            shutil.rmtree(pending, ignore_errors=True)


if __name__ == "__main__":
    seed(Path(sys.argv[1]), Path(sys.argv[2]))
