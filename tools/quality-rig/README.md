# quality-rig

Measures this fork against reference AV1 encoders and checks that every
stream the fork writes decodes bit for bit to the encoder's own
reconstruction. It is a standalone script set, not part of the cargo
workspace. Everything it writes goes to `work/`, which git ignores.

Requirements on `PATH` (or the matching `RIG_*` variable): `ffmpeg` built
with libvmaf (the `psnr`, `xpsnr` and `libvmaf` filters), `dav1d`,
`ssimulacra2` (from libjxl), `b3sum`, `cmake` and `ninja`. Python 3 with the
standard library only.

## Run

```sh
# once: build aomenc/aomdec and SVT-AV1-HDR's SvtAv1EncApp, out of tree under work/build
python3 rig.py setup --libaom-src <libaom checkout> --svt-src <SVT-AV1-HDR checkout>

# once: extract the clips and check them against corpus.json
python3 rig.py corpus

# the whole matrix; builds the fork from --fork-dir (default: this checkout)
python3 rig.py run --label before --parallel 4 --jobs 2

# after a change
python3 rig.py run --label after --fork-dir <other checkout>
python3 rig.py diff work/results/before.json work/results/after.json
python3 rig.py diff work/results/before.json work/results/after.json --require-identical
```

`run` exits non-zero if any fork stream fails the decode gate (dav1d and
aomdec output must both equal the reconstruction written with `-r`). `diff`
reports which streams are byte-identical, BD-rates of the second run
against the first, and time and memory ratios; `--require-identical` fails
unless every stream is unchanged. `table` prints a result's BD-rates and
per-point numbers; `--anchor` recomputes them against another encoder.

The reference is SVT-AV1-HDR (`svt-av1-hdr`, the default anchor), run as
it ships at preset 2 and its default tune; `svt-av1-hdr-grain` is the same
encoder with its film-grain tune. libaom is the second reference. `diff`
compares only the encoders present in both result files, so a fork-only
run can be checked against a full baseline.

Useful `run` options: `--encoders`, `--anchor` (default `svt-av1-hdr`),
`--clips`, `--classes`, `--fork-speeds`, `--threads`, `--parallel`, `--jobs`, `--keep`.
`--parallel N` runs N clip/encoder tasks at once; the points of one task
stay in order. With N above 1 the time and memory columns are taken under
load, and the result file and tables say so.

To resume an interrupted run, repeat the command with the same label.
The rig records the encoder versions and binary hashes, fork commit,
matrix entries, clip checksums, selected speeds and run settings before
encoding. Each completed point gets an atomic checkpoint after decoding
and measurement. A resume verifies its stream checksum before reuse.
The rig reports which setting changed if a label has a different identity.
Use a fresh label for a changed run or for a run from before checkpointing.

`--classes grain hdr` selects those classes. Adding `--clips` restricts
the selection to clips present in both lists. `table --csv` exports point,
clip, class and overall rows. Class rows report the arithmetic mean BD-rate,
sample standard deviation across measured clips, and the number ahead of
the anchor. A single measured clip has no sample standard deviation.
`diff` flags class changes whose absolute mean is smaller than that deviation.
`python3 rig.py selftest` runs deterministic checks without encoders.

## Corpus

`corpus.json` lists three clips in each of eight classes, with 129 frames
per clip at 960x540 and a BLAKE3 checksum. HDR entries use 10-bit PQ with
BT.2020 primaries and a non-constant-luminance matrix. Private sources are recorded in
`work/corpus-sources.json`, which is not committed:

```json
{"grain-01": {"path": "/path/to/source.mkv", "start": 600, "vf": "crop=960:540:480:270"}}
```

`start` is in seconds; `vf` is the ffmpeg filter that produces 960x540.
Synthetic clip recipes are in `corpus.json` itself.

Encoder settings, quality points and thread count are in `matrix.json`.
Each result file records the exact command lines, tool versions and the
fork's commit.
