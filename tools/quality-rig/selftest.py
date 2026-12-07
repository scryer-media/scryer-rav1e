"""Deterministic checks for the rig. These need no media or encoder."""

import copy
import csv
import io
import math
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from bdrate import bd_rate
from checkpoint import ResumeError, completed_point, open_run


def verify():
    from rig import RIG, aggregate_classes, cmd_table, load_json

    anchor = [(100, 30), (200, 32), (400, 34)]
    assert abs(bd_rate(anchor, [(r / 2, v) for r, v in anchor]) + 50) < 1e-8
    assert bd_rate(anchor, [(1, 50), (2, 51)]) is None
    print("BD-rate: fixed -50% and disjoint ranges passed")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        directory, result = root / "run", root / "result.json"
        identity = {"commit": "abc", "encoder": {"version": "1"}, "matrix": [30], "clip": "123"}
        point = directory / "q030" / "point.json"
        calls = []

        def encode():
            calls.append(1)
            (point.parent / "stream.ivf").write_bytes(b"stream")
            return {"clip": "grain-01", "point": 30, "stream_blake3": "verified"}

        def digest(path):
            return "verified" if path.read_bytes() == b"stream" else "changed"

        directory.mkdir()
        (directory / ".identity.json.interrupted.tmp").write_text("{")
        with open_run(directory, result, identity):
            point.parent.mkdir()
            (point.parent / "partial.tmp").write_text("{")
            first = completed_point(point, encode, digest)
        with open_run(directory, result, identity):
            assert completed_point(point, encode, digest) == first and len(calls) == 1
        for key in identity:
            changed = copy.deepcopy(identity)
            changed[key] = "changed"
            try:
                with open_run(directory, result, changed):
                    raise AssertionError("mismatch accepted")
            except ResumeError as exc:
                assert key in str(exc)
        (point.parent / "stream.ivf").write_bytes(b"damaged")
        try:
            completed_point(point, encode, digest)
            raise AssertionError("changed stream accepted")
        except ResumeError:
            pass
    print("Resume: interrupted point, cache hit, four identity mismatches and damaged stream passed")
    fixture = RIG / "fixtures/miniature.json"
    rows = load_json(fixture)["summary"]["bd_rate_percent"]["fork s1"]
    grain = next(r for r in aggregate_classes(rows) if r[:2] == ("grain", "psnr_y"))
    assert grain[2] == -2 and math.isclose(grain[3], math.sqrt(128)) and grain[4:] == (1, 2)
    for as_csv in (False, True):
        output = io.StringIO()
        with redirect_stdout(output):
            cmd_table(SimpleNamespace(result=fixture, anchor=None, csv=as_csv))
        if as_csv:
            overall = next(r for r in csv.DictReader(output.getvalue().splitlines())
                           if r["scope"] == "overall" and r["metric"] == "psnr_y")
            assert overall["ahead"] == "2" and overall["measured"] == "3"
        else:
            assert "| fork s1 | grain | psnr_y | -2.00 | 11.31 | 1/2 |" in output.getvalue()
    print("Report: fixture class means, sample SD, win counts, text and CSV passed")
