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
# once: build aomenc/aomdec (and SvtAv1EncApp, if a source tree is given)
python3 rig.py setup --libaom-src <libaom checkout> [--svt-src <SVT-AV1-PSY checkout>]

# once: extract the clips and check them against corpus.json
python3 rig.py corpus

# the whole matrix; builds the fork from --fork-dir (default: this checkout)
python3 rig.py run --label before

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

Useful `run` options: `--encoders`, `--anchor` (default `svt-av1-psy`),
`--clips`, `--fork-speeds`, `--threads`, `--keep`.

## Corpus

`corpus.json` lists the clips: 48 frames each at 960x540, with their
BLAKE3 checksums. Clips cut from local files are described in
`work/corpus-sources.json`, which is not committed:

```json
{"grain-01": {"path": "/path/to/source.mkv", "start": 600, "vf": "crop=960:540:480:270"}}
```

`start` is in seconds; `vf` is the ffmpeg filter that produces 960x540.
The synthetic clip's recipe is in `corpus.json` itself.

Encoder settings, quality points and thread count are in `matrix.json`.
Each result file records the exact command lines, tool versions and the
fork's commit.
