"""Run identity and atomic encode-point checkpoints."""

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager


class ResumeError(ValueError):
    pass


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", delete=False) as f:
        try:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            if os.path.exists(f.name):
                os.unlink(f.name)


def check_identity(old, new, key="run"):
    if isinstance(old, dict) and isinstance(new, dict):
        for field in sorted(old.keys() | new.keys()):
            if field not in old or field not in new:
                raise ResumeError(f"{key}.{field} changed")
            check_identity(old[field], new[field], f"{key}.{field}")
    elif old != new:
        raise ResumeError(f"{key} changed")


@contextmanager
def open_run(directory, result, identity):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ResumeError("another process owns this run label") from exc
        plan = directory / "identity.json"
        if plan.exists():
            check_identity(json.loads(plan.read_text()), identity)
        elif result.exists() or any(
            not (p.is_file() and p.match(".identity.json.*.tmp")) for p in directory.iterdir()
        ):
            raise ResumeError("existing run has no resume identity")
        else:
            write_atomic(plan, identity)
        yield
    finally:
        os.close(fd)


def completed_point(path, encode, digest):
    if path.exists():
        entry = json.loads(path.read_text())
        stream = path.parent / "stream.ivf"
        if not stream.is_file() or digest(stream) != entry["stream_blake3"]:
            raise ResumeError(f"{entry['clip']} point {entry['point']} stream checksum changed")
        return entry
    entry = encode()
    write_atomic(path, entry)
    return entry
