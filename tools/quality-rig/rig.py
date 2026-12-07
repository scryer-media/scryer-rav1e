#!/usr/bin/env python3
"""Quality and correctness rig for the rav1e fork.

Subcommands:
  setup   build the reference encoders out of tree under work/build
  corpus  extract the fixed clip set into work/corpus and verify checksums
  run     encode every clip at every point with every encoder, gate the fork's
          streams on bit-exact decodes, measure metrics, write a result file
  diff    compare two result files (before/after a change)
  table   print the BD-rate table of one result file

Everything this rig writes goes under work/, which git ignores.
"""

import argparse
import csv
import concurrent.futures
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bdrate import bd_rate  # noqa: E402
from checkpoint import ResumeError, completed_point, open_run, write_atomic

RIG = Path(__file__).resolve().parent
WORK = RIG / "work"
REPO = RIG.parent.parent
METRICS = ["ssimulacra2", "xpsnr_y", "vmaf", "psnr_y", "psnr_avg"]


class RigError(Exception):
    pass


# ---------------------------------------------------------------- utilities

def log(msg):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def run(argv, cwd=None, capture=True, check=True):
    p = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE if capture else None, text=True)
    if check and p.returncode != 0:
        tail = (p.stderr or "")[-4000:]
        raise RigError(f"command failed ({p.returncode}): {' '.join(map(str, argv))}\n{tail}")
    return p


def tool(name, env):
    path = os.environ.get(env) or shutil.which(name)
    if not path:
        raise RigError(f"{name} not found; put it on PATH or set {env}")
    return path


def b3(path):
    return run([tool("b3sum", "RIG_B3SUM"), "--no-names", str(path)]).stdout.strip()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


# ---------------------------------------------------------------- y4m

def y4m_info(path):
    with open(path, "rb") as f:
        header = f.readline().decode().split()
    info = {"width": None, "height": None, "chroma": "420jpeg", "fps": None}
    for tok in header[1:]:
        k, v = tok[0], tok[1:]
        if k == "W":
            info["width"] = int(v)
        elif k == "H":
            info["height"] = int(v)
        elif k == "C":
            info["chroma"] = v
        elif k == "F":
            n, d = v.split(":")
            # dav1d writes F0:0 when the container carries no frame rate.
            info["fps"] = Fraction(int(n), int(d)) if int(n) and int(d) else None
    c = info["chroma"]
    m = re.search(r"p(\d+)$", c)
    info["bitdepth"] = int(m.group(1)) if m else 8
    if not c.startswith("420"):
        raise RigError(f"{path}: only 4:2:0 is supported, got C{c}")
    bps = 2 if info["bitdepth"] > 8 else 1
    w, h = info["width"], info["height"]
    info["frame_bytes"] = (w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)) * bps
    return info


def y4m_frames(path):
    """Yield raw frame payloads of a y4m file."""
    info = y4m_info(path)
    size = info["frame_bytes"]
    with open(path, "rb") as f:
        f.readline()
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith(b"FRAME"):
                raise RigError(f"{path}: bad frame marker")
            data = f.read(size)
            if len(data) != size:
                raise RigError(f"{path}: truncated frame")
            yield data


def raw_frames(path, size):
    with open(path, "rb") as f:
        while True:
            data = f.read(size)
            if not data:
                return
            if len(data) != size:
                raise RigError(f"{path}: truncated raw frame")
            yield data


def frames_equal(a, b):
    """Compare two frame iterators; returns (equal, frames, first_mismatch)."""
    n = 0
    sentinel = object()
    ia, ib = iter(a), iter(b)
    while True:
        fa = next(ia, sentinel)
        fb = next(ib, sentinel)
        if fa is sentinel and fb is sentinel:
            return True, n, None
        if fa is sentinel or fb is sentinel:
            return False, n, f"frame count differs at {n}"
        if fa != fb:
            return False, n, f"frame {n} differs"
        n += 1


# ---------------------------------------------------------------- setup

def cmd_setup(args):
    build = WORK / "build"
    if args.libaom_src:
        out = build / "libaom"
        out.mkdir(parents=True, exist_ok=True)
        log(f"building libaom from {args.libaom_src}")
        run(["cmake", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DENABLE_TESTS=0",
             "-DENABLE_DOCS=0", "-DENABLE_EXAMPLES=0", "-DENABLE_TOOLS=0",
             "-DCONFIG_AV1_HIGHBITDEPTH=1", str(Path(args.libaom_src).resolve())], cwd=out)
        run(["ninja", "aomenc", "aomdec"], cwd=out)
        write_json(out / "source.json", git_describe(args.libaom_src))
    if args.svt_src:
        out = build / "svt-av1-hdr"
        out.mkdir(parents=True, exist_ok=True)
        log(f"building SVT-AV1-HDR from {args.svt_src}")
        # CMAKE_OUTPUT_DIRECTORY would otherwise default to Bin/ inside the
        # source tree; everything stays under work/build.
        run(["cmake", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
             "-DBUILD_SHARED_LIBS=OFF", f"-DCMAKE_OUTPUT_DIRECTORY={out / 'bin'}",
             str(Path(args.svt_src).resolve())], cwd=out)
        run(["ninja", "SvtAv1EncApp"], cwd=out)
        write_json(out / "source.json", git_describe(args.svt_src))
    log("setup done")


def git_describe(path):
    head = run(["git", "-C", str(path), "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(run(["git", "-C", str(path), "status", "--porcelain"]).stdout.strip())
    return {"commit": head, "dirty": dirty}


# ---------------------------------------------------------------- corpus

def corpus_path(name):
    return WORK / "corpus" / f"{name}.y4m"


def extract_clip(clip, source, ffmpeg):
    out = corpus_path(clip["name"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pix = "yuv420p10le" if clip["bitdepth"] == 10 else "yuv420p"
    common = ["-map", "0:v:0", "-frames:v", str(clip["frames"]), "-pix_fmt", pix,
              "-sws_flags", "bicubic+accurate_rnd+full_chroma_int+bitexact",
              "-fflags", "+bitexact", "-strict", "-1", "-y", str(out)]
    if "lavfi" in source:
        argv = [ffmpeg, "-hide_banner", "-v", "error", "-f", "lavfi", "-i", source["lavfi"]]
        if source.get("vf"):
            argv += ["-vf", source["vf"]]
        argv += common
    else:
        argv = [ffmpeg, "-hide_banner", "-v", "error", "-ss", str(source["start"]),
                "-i", source["path"], "-vf", source["vf"], "-r", "24000/1001"] + common
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        temp = Path(directory) / out.name
        argv[-1] = str(temp)
        if run(argv, check=False).returncode:
            raise RigError(f"{clip['name']}: extraction failed")
        temp.replace(out)
    return out


def cmd_corpus(args):
    ffmpeg = tool("ffmpeg", "RIG_FFMPEG")
    corpus = load_json(RIG / "corpus.json")
    local_path = WORK / "corpus-sources.json"
    local = load_json(local_path) if local_path.exists() else {}
    failed = False
    for clip in corpus["clips"]:
        name = clip["name"]
        source = clip.get("source") or local.get(name)
        out = corpus_path(name)
        if not out.exists() or args.force:
            if not source:
                log(f"{name}: no source (add it to {local_path})")
                failed = True
                continue
            log(f"{name}: extracting")
            extract_clip(clip, source, ffmpeg)
        info = y4m_info(out)
        if (info["width"], info["height"], info["bitdepth"], info["fps"]) != (
            960, 540, clip["bitdepth"], Fraction(24000, 1001)
        ):
            log(f"{name}: unexpected dimensions, bit depth or frame rate")
            failed = True
        digest = b3(out)
        frames = sum(1 for _ in y4m_frames(out))
        if frames != clip["frames"]:
            log(f"{name}: expected {clip['frames']} frames, got {frames}")
            failed = True
        if args.record:
            clip["blake3"] = digest
        elif clip.get("blake3") and clip["blake3"] != digest:
            log(f"{name}: checksum mismatch ({digest} != {clip['blake3']})")
            failed = True
        else:
            log(f"{name}: ok {digest[:16]}")
    if args.record and not failed:
        write_json(RIG / "corpus.json", corpus)
        log("recorded checksums in corpus.json")
    if failed:
        raise RigError("corpus incomplete or changed")


# ---------------------------------------------------------------- encoders

def build_fork(fork_dir):
    fork_dir = Path(fork_dir).resolve()
    log(f"building fork in {fork_dir}")
    run(["cargo", "build", "--locked", "--release", "--bin", "rav1e"], cwd=fork_dir)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    binary = fork_dir / target / "release" / "rav1e"
    version = run([str(binary), "--version"]).stdout.strip().splitlines()
    info = git_describe(fork_dir)
    info.update({"version": version[0], "build": version, "binary_blake3": b3(binary)})
    return str(binary), info


def encoder_binaries(args, matrix):
    """Resolve each requested encoder's binary; several matrix entries may share one."""
    bins, info, fork = {}, {}, None
    for name in args.encoders:
        kind = matrix["encoders"][name]["binary"]
        if kind == "fork":
            fork = fork or build_fork(args.fork_dir)
            bins[name], info[name] = fork
        elif kind == "aomenc":
            aomenc = os.environ.get("RIG_AOMENC") or str(WORK / "build/libaom/aomenc")
            if not Path(aomenc).exists():
                raise RigError("aomenc not built; run setup --libaom-src")
            help_text = run([aomenc, "--help"], check=False).stdout
            line = next((l.strip() for l in help_text.splitlines() if "AV1 Encoder" in l), "")
            src = WORK / "build/libaom/source.json"
            info[name] = {"version": line, **(load_json(src) if src.exists() else {}),
                          "binary_blake3": b3(aomenc)}
            bins[name] = aomenc
        elif kind == "svt-av1-hdr":
            svt = os.environ.get("RIG_SVT_AV1_HDR") or str(WORK / "build/svt-av1-hdr/bin/SvtAv1EncApp")
            if not Path(svt).exists():
                raise RigError("SVT-AV1-HDR not built; run setup --svt-src or set RIG_SVT_AV1_HDR")
            version = run([svt, "--version"], check=False).stdout.strip()
            src = WORK / "build/svt-av1-hdr/source.json"
            info[name] = {"version": version, **(load_json(src) if src.exists() else {}),
                          "binary_blake3": b3(svt)}
            bins[name] = svt
        else:
            raise RigError(f"{name}: unknown binary kind {kind}")
    return bins, info


def aomdec_path():
    p = os.environ.get("RIG_AOMDEC") or str(WORK / "build/libaom/aomdec")
    if not Path(p).exists():
        raise RigError("aomdec not built; run setup --libaom-src")
    return p


def timed(argv):
    """Run argv under /usr/bin/time -l; return wall seconds and peak memory."""
    t0 = time.monotonic()
    p = subprocess.run(["/usr/bin/time", "-l"] + argv, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    wall = time.monotonic() - t0
    if p.returncode != 0:
        raise RigError(f"encode failed ({p.returncode}): {' '.join(argv)}\n{p.stderr[-4000:]}")
    rss = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
    peak = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
    return wall, {
        "max_rss_bytes": int(rss.group(1)) if rss else None,
        "peak_footprint_bytes": int(peak.group(1)) if peak else None,
    }


# ---------------------------------------------------------------- metrics

def metric_frames(dist, src, ffmpeg, threads):
    """PSNR, XPSNR and VMAF in one ffmpeg pass."""
    with tempfile.TemporaryDirectory(dir=WORK / "tmp") as td:
        vmaf_log = Path(td) / "vmaf.json"
        graph = (
            "[0:v]settb=1/24,setpts=N[d];[1:v]settb=1/24,setpts=N[r];"
            "[d]split=3[d0][d1][d2];[r]split=3[r0][r1][r2];"
            "[d0][r0]psnr[o0];[r1][d1]xpsnr[o1];"
            f"[d2][r2]libvmaf=model=version=vmaf_v0.6.1:n_threads={threads}"
            f":log_fmt=json:log_path={vmaf_log}[o2]"
        )
        p = run([ffmpeg, "-hide_banner", "-nostats", "-i", str(dist), "-i", str(src),
                 "-filter_complex", graph, "-map", "[o0]", "-map", "[o1]", "-map", "[o2]",
                 "-f", "null", "-"])
        err = p.stderr
        m = re.search(r"PSNR y:([\d.inf]+) u:([\d.inf]+) v:([\d.inf]+) average:([\d.inf]+)", err)
        x = re.search(r"XPSNR\s+y:\s*([\d.inf]+)", err)
        if not m or not x:
            raise RigError(f"could not parse ffmpeg metrics for {dist}\n{err[-2000:]}")
        vm = load_json(vmaf_log)
        return {
            "psnr_y": float(m.group(1)),
            "psnr_avg": float(m.group(4)),
            "xpsnr_y": float(x.group(1)),
            "vmaf": vm["pooled_metrics"]["vmaf"]["mean"],
        }


def ssimulacra2(dist, src, bitdepth, hdr, ffmpeg, jobs):
    """Mean and 10th percentile SSIMULACRA2 over all frames."""
    exe = tool("ssimulacra2", "RIG_SSIMULACRA2")
    matrix = "bt2020" if hdr else "bt709"
    fmt = "rgb48be" if bitdepth > 8 else "rgb24"
    vf = f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format={fmt}"
    with tempfile.TemporaryDirectory(dir=WORK / "tmp") as td:
        td = Path(td)
        for tag, path in (("s", src), ("d", dist)):
            run([ffmpeg, "-hide_banner", "-v", "error", "-i", str(path), "-vf", vf,
                 "-start_number", "0", str(td / f"{tag}_%05d.png")])
        frames = sorted(td.glob("s_*.png"))

        def score(png):
            out = run([exe, str(png), str(png.with_name("d" + png.name[1:]))]).stdout
            return float(out.strip().split()[-1])

        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            scores = list(pool.map(score, frames))
    ordered = sorted(scores)
    p10 = ordered[max(0, int(len(ordered) * 0.1) - 1)] if ordered else None
    return {"ssimulacra2": sum(scores) / len(scores), "ssimulacra2_p10": p10}


# ---------------------------------------------------------------- run

def gate_fork(ivf, recon, bitdepth, frame_bytes, out_dir, dav1d):
    """Decode with dav1d and aomdec; both must equal the encoder's recon."""
    dav1d_y4m = out_dir / "dav1d.y4m"
    aom_yuv = out_dir / "aomdec.yuv"
    run([dav1d, "-q", "-i", str(ivf), "-o", str(dav1d_y4m)])
    run([aomdec_path(), "--rawvideo", f"--output-bit-depth={bitdepth}", "-o", str(aom_yuv), str(ivf)])
    ok1, n1, why1 = frames_equal(y4m_frames(recon), y4m_frames(dav1d_y4m))
    ok2, n2, why2 = frames_equal(y4m_frames(recon), raw_frames(aom_yuv, frame_bytes))
    aom_yuv.unlink()
    return {
        "dav1d_matches_recon": ok1,
        "aomdec_matches_recon": ok2,
        "frames": n1,
        "detail": "; ".join(x for x in (why1 and f"dav1d: {why1}", why2 and f"aomdec: {why2}") if x),
    }, dav1d_y4m


def encode_point(enc_name, enc, binary, clip, speed, q, threads, run_dir, tools):
    point_dir = run_dir / clip["name"] / f"{enc_name}-s{speed}" / f"q{q:03d}"
    point_dir.mkdir(parents=True, exist_ok=True)
    # An encoder surviving interruption can only write into its own attempt.
    with tempfile.TemporaryDirectory(dir=point_dir) as attempt:
        work = Path(attempt)
        entry = measure_point(enc_name, enc, binary, clip, speed, q, threads, work, tools)
        for artifact in work.iterdir():
            artifact.replace(point_dir / artifact.name)
        entry["argv"] = [a.replace("/" + work.name + "/", "/") for a in entry["argv"]]
        return entry


def measure_point(enc_name, enc, binary, clip, speed, q, threads, point_dir, tools):
    src = corpus_path(clip["name"])
    info = y4m_info(src)
    ivf = point_dir / "stream.ivf"
    recon = point_dir / "recon.y4m"
    subst = {"bin": binary, "input": str(src), "output": str(ivf), "recon": str(recon),
             "speed": str(speed), "q": str(q), "threads": str(threads),
             "bitdepth": str(info["bitdepth"])}
    argv = [a.format(**subst) for a in enc["argv"]]
    if clip.get("hdr"):
        argv += enc.get("hdr_argv", [])
    wall, mem = timed(argv)
    size = ivf.stat().st_size
    seconds = clip["frames"] / float(info["fps"])
    entry = {
        "encoder": enc_name, "clip": clip["name"], "speed": speed, enc["point_name"]: q,
        "point": q, "argv": ["$ENCODER", *[a.replace(str(WORK), "$WORK") for a in argv[1:]]],
        "bytes": size, "kbps": size * 8 / seconds / 1000, "encode_seconds": wall,
        "fps": clip["frames"] / wall, **mem, "stream_blake3": b3(ivf),
    }
    if enc.get("reconstruction"):
        gate, decoded = gate_fork(ivf, recon, info["bitdepth"], info["frame_bytes"],
                                  point_dir, tools["dav1d"])
        entry["gate"] = gate
    else:
        decoded = point_dir / "dav1d.y4m"
        run([tools["dav1d"], "-q", "-i", str(ivf), "-o", str(decoded)])
    entry.update(metric_frames(decoded, src, tools["ffmpeg"], threads))
    entry.update(ssimulacra2(decoded, src, info["bitdepth"], clip.get("hdr"), tools["ffmpeg"],
                             tools["jobs"]))
    if not tools["keep"]:
        decoded.unlink(missing_ok=True)
        recon.unlink(missing_ok=True)
    return entry


def summarize(results, anchor):
    """BD-rate of every encoder/speed against the anchor, per clip and metric."""
    curves = {}
    for e in results["encodes"]:
        key = (e["encoder"], e["speed"])
        curves.setdefault(key, {}).setdefault(e["clip"], []).append(e)
    anchors = [k for k in curves if k[0] == anchor]
    out = {}
    if not anchors:
        return out
    akey = anchors[0]
    for key, clips in sorted(curves.items()):
        label = f"{key[0]} s{key[1]}"
        row = {}
        for clip, pts in sorted(clips.items()):
            apts = curves[akey].get(clip)
            if not apts:
                continue
            row[clip] = {
                m: bd_rate([(p["kbps"], p[m]) for p in apts], [(p["kbps"], p[m]) for p in pts])
                for m in METRICS
            }
            row[clip]["encode_seconds"] = sum(p["encode_seconds"] for p in pts)
            row[clip]["peak_footprint_bytes"] = max(p["peak_footprint_bytes"] or 0 for p in pts)
        out[label] = row
    return {"anchor": f"{akey[0]} s{akey[1]}", "bd_rate_percent": out}


def environment():
    def first(argv):
        try:
            return run(argv, check=False).stdout.strip().splitlines()[0]
        except Exception as exc:  # noqa: BLE001
            return f"unavailable: {exc}"

    cpu = run(["sysctl", "-n", "machdep.cpu.brand_string"], check=False).stdout.strip()
    return {
        "machine": f"{platform.system()} {platform.release()} {platform.machine()} {cpu}",
        "macos": platform.mac_ver()[0],
        "ffmpeg": first([tool("ffmpeg", "RIG_FFMPEG"), "-hide_banner", "-version"]),
        "dav1d": first([tool("dav1d", "RIG_DAV1D"), "--version"]),
        "ssimulacra2": tool("ssimulacra2", "RIG_SSIMULACRA2"),
        "python": platform.python_version(),
    }


def cmd_run(args):
    matrix = load_json(RIG / "matrix.json")
    corpus = load_json(RIG / "corpus.json")
    names = {c["name"] for c in corpus["clips"]}
    classes = {name.split("-")[0] for name in names}
    for selected, choices in [(args.clips, names), (args.classes, classes)]:
        unknown = set(selected or []) - choices
        if unknown:
            raise RigError(f"unknown corpus selection: {sorted(unknown)}")
    clips = [c for c in corpus["clips"] if (not args.clips or c["name"] in args.clips)
             and (not args.classes or c["name"].split("-")[0] in args.classes)]
    if not clips:
        raise RigError("no clips match the selection")
    if len(set(args.encoders)) != len(args.encoders) or (
        args.fork_speeds and len(set(args.fork_speeds)) != len(args.fork_speeds)
    ):
        raise RigError("duplicate encoders or speeds would schedule the same point twice")
    for c in clips:
        path = corpus_path(c["name"])
        if not path.is_file():
            raise RigError(f"{c['name']}: missing corpus clip")
        digest = b3(path)
        if c.get("blake3") and c["blake3"] != digest:
            raise RigError(f"{c['name']}: clip checksum changed")
        c["blake3"] = digest
    unknown = [e for e in args.encoders if e not in matrix["encoders"]]
    if unknown:
        raise RigError(f"unknown encoders: {unknown}")
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    bins, versions = encoder_binaries(args, matrix)
    threads = args.threads or matrix["threads"]
    tools = {"ffmpeg": tool("ffmpeg", "RIG_FFMPEG"), "dav1d": tool("dav1d", "RIG_DAV1D"),
             "jobs": args.jobs, "keep": args.keep}
    label = args.label or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise RigError("invalid run label")
    run_dir = WORK / "runs" / label
    out = WORK / "results" / f"{label}.json"
    identity = {
        "schema": 1, "encoders": versions,
        "matrix": {e: matrix["encoders"][e] for e in args.encoders},
        "clips": {c["name"]: c for c in clips}, "threads": threads,
        "fork_speeds": args.fork_speeds, "parallel": args.parallel,
        "keep": args.keep, "anchor": args.anchor,
    }
    with open_run(run_dir, out, identity):
        if out.exists():
            results = load_json(out)
            for entry in results["encodes"]:
                stream = (run_dir / entry["clip"] / f"{entry['encoder']}-s{entry['speed']}"
                          / f"q{entry['point']:03d}" / "stream.ivf")
                if not stream.is_file() or b3(stream) != entry["stream_blake3"]:
                    raise ResumeError(f"{entry['clip']} point {entry['point']} stream checksum changed")
            print_table(results)
            if results["gate_failures"]:
                raise RigError("completed run has decode gate failures")
            return
        run_points(args, matrix, clips, versions, threads, tools, bins, label, run_dir, out)


def run_points(args, matrix, clips, versions, threads, tools, bins, label, run_dir, out):
    results = {
        "label": label, "started": datetime.datetime.now().astimezone().isoformat(),
        "environment": environment(), "encoders": versions, "threads": threads,
        "parallel_tasks": args.parallel,
        "corpus": clips, "matrix": {k: matrix["encoders"][k] for k in args.encoders},
        "encodes": [], "gate_failures": [],
    }
    # One task is every point of one encoder and speed on one clip, run in
    # order. With --parallel > 1 several tasks share the machine, so the
    # timing and memory columns are taken under load.
    tasks = []
    for clip in clips:
        for enc_name in args.encoders:
            enc = matrix["encoders"][enc_name]
            speeds = args.fork_speeds if (enc_name == "fork" and args.fork_speeds) else enc["speeds"]
            for speed in speeds:
                tasks.append((clip, enc_name, enc, speed))
    # Longest tasks first: the fork's slow speeds dominate.
    tasks.sort(key=lambda t: (t[2]["binary"] != "fork", t[3]))

    def run_task(task):
        clip, enc_name, enc, speed = task
        out = []
        for q in enc["points"]:
            point = run_dir / clip["name"] / f"{enc_name}-s{speed}" / f"q{q:03d}" / "point.json"
            state = "resume" if point.exists() else "encode"
            log(f"{state} {clip['name']} {enc_name} s{speed} {enc['point_name']}={q}")
            out.append(completed_point(point, lambda: encode_point(
                enc_name, enc, bins[enc_name], clip, speed, q, threads, run_dir, tools), b3))
        return out

    with concurrent.futures.ThreadPoolExecutor(max(1, args.parallel)) as pool:
        done = list(pool.map(run_task, tasks))
    order = {(c["name"], e): (i, j) for i, c in enumerate(clips) for j, e in enumerate(args.encoders)}
    for e in sorted((e for es in done for e in es),
                    key=lambda e: (order[(e["clip"], e["encoder"])], e["speed"], e["point"])):
        e["parallel_tasks"] = args.parallel
        results["encodes"].append(e)
        g = e.get("gate")
        if g and not (g["dav1d_matches_recon"] and g["aomdec_matches_recon"]):
            results["gate_failures"].append({"clip": e["clip"], "speed": e["speed"], "q": e["point"], **g})
            log(f"GATE FAILURE: {e['clip']} q{e['point']}: {g}")
    results["finished"] = datetime.datetime.now().astimezone().isoformat()
    results["summary"] = summarize(results, args.anchor)
    write_atomic(out, results)
    log(f"wrote {out}")
    print_table(results)
    if results["gate_failures"]:
        raise RigError(f"{len(results['gate_failures'])} fork streams failed the decode gate")


# ---------------------------------------------------------------- reports

def fmt(v, spec="+.2f"):
    return "n/a" if v is None else format(v, spec)


def aggregate_classes(rows):
    for group in [*sorted({clip.split("-")[0] for clip in rows}), "overall"]:
        clips = [r for name, r in rows.items() if group == "overall" or name.split("-")[0] == group]
        for metric in METRICS:
            values = [r[metric] for r in clips if r.get(metric) is not None]
            mean = statistics.fmean(values) if values else None
            spread = statistics.stdev(values) if len(values) >= 2 else None
            yield group, metric, mean, spread, sum(v < 0 for v in values), len(values)


def print_classes(label, rows, flag=False):
    print("| encoder | class | metric | mean % | SD | ahead / measured |" +
          (" change below SD |" if flag else ""))
    print("|---|---|---|---:|---:|---:|" + ("---|" if flag else ""))
    for group, metric, mean, spread, wins, n in aggregate_classes(rows):
        below = "yes" if spread is not None and abs(mean) < spread else ""
        print(f"| {label} | {group} | {metric} | {fmt(mean)} | {fmt(spread, '.2f')} | {wins}/{n} |"
              + (f" {below} |" if flag else ""))


def print_table(results):
    s = results.get("summary") or {}
    if not s:
        print("no anchor in this result; BD-rate not computed")
        return
    print(f"\nBD-rate % against {s['anchor']} (negative = fewer bits than the anchor)\n")
    if (results.get("parallel_tasks") or 1) > 1:
        print(f"Timing and memory taken under load: {results['parallel_tasks']} tasks ran in parallel.\n")
    print("| encoder | clip | " + " | ".join(METRICS) + " | encode s | peak MiB |")
    print("|---|---|" + "---|" * len(METRICS) + "---|---|")
    for label, rows in s["bd_rate_percent"].items():
        avgs = {m: [] for m in METRICS}
        for clip, r in rows.items():
            for m in METRICS:
                if r[m] is not None:
                    avgs[m].append(r[m])
            print(f"| {label} | {clip} | " + " | ".join(fmt(r[m]) for m in METRICS)
                  + f" | {r['encode_seconds']:.1f} | {r['peak_footprint_bytes'] / 2**20:.0f} |")
        mean = {m: (sum(v) / len(v) if v else None) for m, v in avgs.items()}
        print(f"| {label} | **mean** | " + " | ".join(fmt(mean[m]) for m in METRICS) + " | | |")
    print()
    for label, rows in s["bd_rate_percent"].items():
        print_classes(label, rows)
    print()


def cmd_table(args):
    results = load_json(args.result)
    if args.anchor:
        results["summary"] = summarize(results, args.anchor)
    if args.csv:
        writer = csv.writer(sys.stdout)
        writer.writerow(("scope", "encoder", "group", "point", "metric", "value", "sd", "ahead", "measured"))
        for label, rows in (results.get("summary") or {}).get("bd_rate_percent", {}).items():
            for clip, row in sorted(rows.items()):
                for metric in METRICS:
                    writer.writerow(("clip", label, clip, "", metric, row[metric], "", "", ""))
            for group, metric, mean, spread, wins, n in aggregate_classes(rows):
                writer.writerow(("overall" if group == "overall" else "class", label, group,
                                 "", metric, mean, spread, wins, n))
        for point in results["encodes"]:
            for metric in ["kbps", *METRICS]:
                writer.writerow(("point", f"{point['encoder']} s{point['speed']}", point["clip"],
                                 point["point"], metric, point[metric], "", "", ""))
        return
    print_table(results)
    print("| encoder | clip | point | kbps | ssimulacra2 | xpsnr_y | vmaf | psnr_y | psnr_avg | s | gate |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for e in results["encodes"]:
        g = e.get("gate")
        gate = "n/a" if not g else ("ok" if g["dav1d_matches_recon"] and g["aomdec_matches_recon"] else "FAIL")
        print(f"| {e['encoder']} s{e['speed']} | {e['clip']} | {e['point']} | {e['kbps']:.0f} | "
              f"{e['ssimulacra2']:.2f} | {e['xpsnr_y']:.2f} | {e['vmaf']:.2f} | {e['psnr_y']:.2f} | "
              f"{e['psnr_avg']:.2f} | {e['encode_seconds']:.1f} | {gate} |")


def cmd_diff(args):
    a, b = load_json(args.before), load_json(args.after)
    key = lambda e: (e["encoder"], e["speed"], e["clip"], e["point"])  # noqa: E731
    ea = {key(e): e for e in a["encodes"]}
    eb = {key(e): e for e in b["encodes"]}
    # Only encoders present in both runs are compared; a run of the fork
    # alone can be checked against a full baseline.
    shared = {k[0] for k in ea} & {k[0] for k in eb}
    ea = {k: v for k, v in ea.items() if k[0] in shared}
    eb = {k: v for k, v in eb.items() if k[0] in shared}
    common = sorted(set(ea) & set(eb))
    only = sorted(set(ea) ^ set(eb))
    identical = [k for k in common if ea[k]["stream_blake3"] == eb[k]["stream_blake3"]]
    print(f"before: {a['label']}  after: {b['label']}")
    for side, r in (("before", a), ("after", b)):
        f = r["encoders"].get("fork")
        if f:
            print(f"  {side} fork: {f['version']} commit {f['commit'][:12]}{' (dirty)' if f['dirty'] else ''}")
    print(f"encodes compared: {len(common)}; byte-identical streams: {len(identical)}"
          f"; only in one file: {len(only)}")
    changed = [k for k in common if k not in identical]
    for k in changed:
        print(f"  changed: {k[0]} s{k[1]} {k[2]} point {k[3]}: "
              f"{ea[k]['kbps']:.1f} -> {eb[k]['kbps']:.1f} kbps")
    groups = {}
    for k in common:
        groups.setdefault((k[0], k[1], k[2]), []).append(k)
    print("\nBD-rate % of after against before (negative = after is better)\n")
    print("| encoder | clip | " + " | ".join(METRICS) + " | time ratio | peak mem ratio |")
    print("|---|---|" + "---|" * len(METRICS) + "---|---|")
    per_encoder = {}
    for (enc, speed, clip), ks in sorted(groups.items()):
        values = {m: bd_rate([(ea[k]["kbps"], ea[k][m]) for k in ks],
                             [(eb[k]["kbps"], eb[k][m]) for k in ks])
                  if not all(k in identical for k in ks) else 0.0 for m in METRICS}
        per_encoder.setdefault((enc, speed), {})[clip] = values
        row = [fmt(values[m]) for m in METRICS]
        ta = sum(ea[k]["encode_seconds"] for k in ks)
        tb = sum(eb[k]["encode_seconds"] for k in ks)
        ma = max(ea[k]["peak_footprint_bytes"] or 0 for k in ks)
        mb = max(eb[k]["peak_footprint_bytes"] or 0 for k in ks)
        print(f"| {enc} s{speed} | {clip} | " + " | ".join(row)
              + f" | {tb / ta:.3f} | {(mb / ma) if ma else float('nan'):.3f} |")
    for (enc, speed), rows in per_encoder.items():
        print_classes(f"{enc} s{speed}", rows, flag=True)
    fails = b.get("gate_failures") or []
    print(f"\nafter-run gate failures: {len(fails)}")
    if args.require_identical and (changed or only):
        raise RigError("streams differ between the two runs")


def cmd_selftest(_args):
    from selftest import verify
    verify()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup")
    p.add_argument("--libaom-src", help="libaom source checkout to build aomenc/aomdec from")
    p.add_argument("--svt-src", help="SVT-AV1-HDR source checkout to build SvtAv1EncApp from")
    p.set_defaults(fn=cmd_setup)
    p = sub.add_parser("corpus")
    p.add_argument("--force", action="store_true", help="re-extract existing clips")
    p.add_argument("--record", action="store_true", help="write current checksums to corpus.json")
    p.set_defaults(fn=cmd_corpus)
    p = sub.add_parser("run")
    p.add_argument("--label", help="result name (default: timestamp)")
    p.add_argument("--fork-dir", default=str(REPO), help="rav1e checkout to build (default: this one)")
    p.add_argument("--encoders", nargs="+",
                   default=["svt-av1-hdr", "libaom", "svt-av1-hdr-grain", "fork"])
    p.add_argument("--anchor", default="svt-av1-hdr", help="encoder the BD-rates are computed against")
    p.add_argument("--parallel", type=int, default=1,
                   help="clip/encoder tasks to run at once; above 1, timings are taken under load")
    p.add_argument("--clips", nargs="*", help="subset of clip names")
    p.add_argument("--classes", nargs="+", help="subset of corpus classes")
    p.add_argument("--fork-speeds", nargs="*", type=int, help="override the fork's speed list")
    p.add_argument("--threads", type=int, help="encoder threads (default from matrix.json)")
    p.add_argument("--jobs", type=int, default=os.cpu_count(), help="parallel SSIMULACRA2 jobs")
    p.add_argument("--keep", action="store_true", help="keep decoded and reconstructed y4m files")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("diff")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--require-identical", action="store_true",
                   help="fail unless every common stream is byte-identical")
    p.set_defaults(fn=cmd_diff)
    p = sub.add_parser("table")
    p.add_argument("result")
    p.add_argument("--csv", action="store_true", help="write a machine-readable table")
    p.add_argument("--anchor", help="recompute BD-rates against this encoder")
    p.set_defaults(fn=cmd_table)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except (RigError, ResumeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
