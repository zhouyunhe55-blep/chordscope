# Data preparation

Data preparation preserves source identity, labels, audio timing, and train/validation/test membership. Downloaded audio, source feature arrays, derived audio, and caches remain local under `datasets/` and `runs/`.

## Retained data sources

| Source | Role | Preparation entry points |
| --- | --- | --- |
| GuitarSet | Annotated guitar recordings and controlled recording-condition comparisons | `scripts/download_robustness_data.py`, `training/robustness/prepare.py` |
| Guitar-TECHS | Synchronized DI and real microphone views, with string MIDI | `scripts/download_guitar_techs.py`, `scripts/download_guitar_techs_room.py`, `training/robustness/paired_data.py` |
| Band100 | Multi-instrument training subset | `scripts/download_band100.py`, `scripts/audit_band100.py` |
| GeneralUser GS renderings | Controlled 21-family chord arrangements | `scripts/setup_complex_soundfont.py`, `training/robustness/complex_data.py` |
| JAAH | Author-provided jazz NNLS features and labels | `training/robustness/jazz_features.py` |
| JSIR | Jazz annotation coverage audit | `scripts/audit_jazz_annotations.py`, `scripts/audit_jazz_degrees.py` |

GuitarSet and Guitar-TECHS source manifests record their published CC BY 4.0 terms. Soundfont files, JAAH/JSIR assets, and other source material retain their respective upstream terms and provenance records. Source audio is not redistributed through this repository.

## Label representation

Audio fine-tuning preserves ChordFormer's six structural fields. Raw labels, source identifiers, and unknown fields remain distinguishable. Unspecified extensions in chart-derived jazz labels are treated as unknown in partial-label experiments, rather than automatically absent. Unspecified inversion is not evidence that the bass equals the root.

Complex synthetic labels are checked against generated pitch classes and bass. When multiple permitted harmonic interpretations share a pitch set, conflicting fields are masked. MIDI-derived paired supervision uses actual onset groupings and stable common-note intervals. Ambiguous or invalid sections remain unknown.

## Split and identity rules

Partition recordings or work groups before producing clips and sound-condition variants. Related performances, transformations, and synchronized views must remain together as specified by the retained protocol. Clip counts and microphone-view counts are not independent song counts.

The larger GuitarSet comparison retains 95 training, 24 validation, and 59 test performances, yielding 161/42/112 clips. The paired protocol holds out a different player/device/room setup. Complex renderings have 2,016/252/252 arrangements and different instrument programs across splits. JAAH feature learning uses 80/12/20 recordings with grouped titles. Exact protocol identities and hashes are retained in the corresponding result snapshots.

## Local outputs and checks

Source manifests retain URLs/versions, checksums, recording/group identity, duration, label provenance, and split. Derived caches include preprocessing configuration and input identity, preventing incompatible cache reuse. Validate finite audio, interval order, bounds, overlap, and target coverage before training.

Use the downloader and preparation entry points for the intended protocol rather than mixing caches from different input representations. ChordFormer uses native CQT; JAAH's 49-dimensional feature inputs are a separate representation.

The optional lightweight CPU dataset path uses `training/adapters.py` to prepare published RWC-Pop, GuitarSet, and JazzSAMBA annotations. Its root/family target alphabet and split metadata are separate from the ChordFormer research protocols.
