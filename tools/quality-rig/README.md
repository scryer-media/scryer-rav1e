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
`--clips`, `--fork-speeds`, `--threads`, `--parallel`, `--jobs`, `--keep`.
`--parallel N` runs N clip/encoder tasks at once; the points of one task
stay in order. With N above 1 the time and memory columns are taken under
load, and the result file and tables say so.

## Corpus

`corpus.json` lists the clips: 129 frames each at 960x540, with their
BLAKE3 checksums. One clip has a hard scene cut near frame 64 and one has
slow continuous movement and no cut. Clips cut from local files are described in
`work/corpus-sources.json`, which is not committed:

```json
{"grain-01": {"path": "/path/to/source.mkv", "start": 600, "vf": "crop=960:540:480:270"}}
```

`start` is in seconds; `vf` is the ffmpeg filter that produces 960x540.
The synthetic clip's recipe is in `corpus.json` itself.

Encoder settings, quality points and thread count are in `matrix.json`.
Each result file records the exact command lines, tool versions and the
fork's commit.
