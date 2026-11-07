# Reference annotation processing

Run from the repository root with Python 3.10+. Annotation conversion itself uses only the standard library and the shared backend chord parser; GPU inference is not required.

```bash
python evaluation/process_annotations.py --root /root/autodl-tmp/chordscope/datasets
python -m unittest discover -s evaluation -p 'test_*.py' -v
```

Prerequisites: `prepare_data.py` and `plan_clips.py` have generated `manifests/recordings.jsonl` and `manifests/clips.jsonl`. Replace the dataset root for a different machine. This step does not download audio or copy the server datasets to the Mac.

## Output

Default output directory: `datasets/processed/references-v1/`.

| File | Contents |
| --- | --- |
| `recordings/*.json` | Raw and canonical labels, source row, timing validity, source annotation SHA-256, review status |
| `clips/*.json` | References intersected with each clip and shifted to clip-relative seconds |
| `recordings.jsonl` | Recording manifest pointing to the derived reference documents |
| `clips.jsonl` | 371 clip plans pointing to their own derived references |
| `pilot_review.jsonl` | Default engineering review selection: 15 rock and 15 jazz clips |
| `label_inventory.json` | Counts of all original symbols, including unsupported symbols |
| `quality_report.json` | Timing issues, unsupported symbols, duration coverage, source hashes and pilot composition |

The source archives, CSV files, raw reference JSON and original manifests are never modified. Individual output files use atomic replacement; run only one writer per output directory. Review edited references should be kept separately, because rerunning this pipeline regenerates its derived files. Output paths in manifests refer to the current machine.

## Label handling

Examples: `AbM7 → Ab:maj7`, `G-7 → G:min7`, `A-7b5 → A:hdim7`, `C#o7 → C#:dim7`, `N.C. → N`. Unambiguous parentheses around alterations are removed before using the shared parser, e.g. `Bb7#5(b9) → Bb:7#5b9`.

This version uses `chordscope-canonical-v1`, not the complete Harte vocabulary. Symbols outside the production parser's vocabulary remain visible as `raw_label`, with `label: X` and `parse_status: unsupported`. In particular, suspended sevenths/ninths, minor-major sevenths, `6/9`, and ambiguous bare `#5` are not guessed or simplified to triads. Pitch spelling is preserved; enharmonic equivalence is not inferred.

## Time handling and review gates

- Reject duplicate recording/clip identities and inconsistent clip provenance; detect dataset-scoped work identities crossing partitions. Cross-dataset work matching still requires curated shared work IDs.
- Report nonpositive, out-of-range, overlapping and out-of-order intervals. A recording with timing anomalies is quarantined in full rather than silently reordered, trimmed or repaired.
- Quarantined recording references retain original rows; their clip documents are review previews, not scoreable sequences. Nonpositive intervals do not appear in preview intersections but remain in the recording reference and anomaly report.
- On clean recordings, intersect each annotation with `[clip_start, clip_end]`, then subtract the clip start. Preserve gaps rather than inventing `N` labels.
- `valid_annotated_seconds` excludes entire quarantined recordings. `mapped_seconds` additionally excludes unknown/unsupported labels. `mapped_time_fraction` is mapping coverage on clean annotations, **not transcription accuracy**.
- All outputs remain not reviewed and `eligible_for_formal_evaluation=false`. The existing scoring CLI refuses these until a human-reviewed reference is provided. Files with missing RWC reference remain empty annotation templates, not model-generated truth.

## Balanced engineering review

Sampling is deterministic and round-robin across work identities for each style. Only official `train` or `pilot_unassigned` partitions are eligible; official jazz validation/test and timing-quarantined recordings are excluded. The 15+15 selection has 15 independent jazz works but only six rock works. It is a development/review set, not an independent test set or a balanced population sample. Request a different size with `--pilot-per-style` and inspect reported counts if insufficient candidates exist.

Generate actual CPU audio clips from that selection:

```bash
python evaluation/prepare_clips.py \
  --root /root/autodl-tmp/chordscope/datasets \
  --plan /root/autodl-tmp/chordscope/datasets/processed/references-v1/pilot_review.jsonl \
  --output /root/autodl-tmp/chordscope/datasets/processed/pilot-balanced \
  --ffmpeg /root/miniconda3/envs/moss-music/bin/ffmpeg --limit 30
```

The next human tasks are to verify the six timing anomalies against source charts/audio, annotate the rock candidates, and review converted vocabulary and references. No training or real model inference is performed by this pipeline.
