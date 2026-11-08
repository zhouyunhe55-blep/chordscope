# Unified source-supervised training

This baseline reuses published annotations. It does not generate MOSS pseudo-labels or require every source annotation to be re-created by hand. The production inference API and its parser are unchanged.

## Dependencies and commands

Use the server's existing `moss-music` Conda environment, which already has CUDA-enabled PyTorch, NumPy, SciPy and SoundFile. Add `mir_eval==0.8.2` without replacing the installed CUDA build. For a new environment, see `training/requirements.txt` and install an appropriate PyTorch build for that machine.

From the application root:

```bash
python -m training.adapters --root /root/autodl-tmp/chordscope/datasets
FFMPEG_BIN=/root/miniconda3/envs/moss-music/bin/ffmpeg \
  python -m unittest discover -s tests -p 'test_training.py' -v
python -m training.train \
  --data /root/autodl-tmp/chordscope/datasets/unified-v1 \
  --output /root/autodl-tmp/chordscope/reports/lightweight-run \
  --cache /root/autodl-tmp/chordscope/cache/chord-training \
  --ffmpeg /root/miniconda3/envs/moss-music/bin/ffmpeg \
  --device cuda --epochs 5 \
  --max-recordings-per-dataset 3 --max-chunks-per-record 1
```

The last command is an **engineering smoke test**, not a full training or benchmark result. Remove the two `--max-*` options to use all eligible recordings and all non-overlapping 30-second chunks. Feature preparation runs on CPU; optimization uses the selected `cpu` or `cuda` device. No MOSS service is needed.

Run the same training command with `--resume` and a larger `--epochs` value to continue from `last.pt`. Resume requires the same source manifest fingerprints, implementation fingerprints, seed, batch size, context, learning rate, device and subset limits. It restores model, optimizer, epoch, best loss, loader RNG and PyTorch RNG. Only load checkpoints produced by your own trusted runs. Use a new output directory for a changed experiment.

## Adapter prerequisites

The following inputs are expected below the dataset root:

- `supplemental/rwc-curated/01_annotations_preprocessed/chords/RWC-P/*.csv`, `rwc-curated-commit.txt`, and `rwc-metadata.csv`. The metadata is the file from that same pinned `rwc-music/rwc-annotations` commit.
- `prepared/RWC_OpenAccess_WAV/RWC-P/*.wav` from Zenodo record 17177919.
- `supplemental/guitarset/annotation.zip`, `audio_mono-mic.zip` and `supplemental/guitarset-metadata-probe.json` from Zenodo 3371780, version 1.1.0.
- Existing `manifests/recordings.jsonl` and JazzSAMBA preferred audio/raw annotations produced by the earlier preparation tools.

GuitarSet archive sizes and official MD5 hashes are checked before extraction. All selected audio receives a SHA-256 identity. RWC audio IDs and durations are checked against curated metadata. Source references include commit/version and annotation hashes. This is a source/version and structural timing check; it does not claim a fresh listening audit of every boundary.

## Output schema

Default output: `datasets/unified-v1/`. The adapter refuses an existing output directory; use `--output /path/inside/datasets/unified-v2` for a new build. Source directories and source manifests cannot be overwritten. Build output is staged in a temporary directory and promoted only after success.

- `train.jsonl`, `val.jsonl`, `test.jsonl`: one self-contained record per eligible recording.
- `quarantine.json`: excluded recordings, source labels and reasons.
- `label_inventory.json`: original symbols, canonical representations and conversion/projection losses.
- `metadata.json`: fixed vocabulary, split policy, seed, source counts and loss durations.
- `audio/guitarset/`: selected Rock/Jazz microphone recordings; other dataset audio is referenced without copying.

Records use `schema_version=chordscope-training-v1`, `vocabulary_version=harte-pitchset-family-v1`, dataset-relative audio paths, source audio hashes, duration, intervals, group IDs, split, style, reference origin and checks. A different machine can provide `--data-root` when training if the same directory structure and bytes are available.

`training_ready` means published source reference passed the declared structural checks, not locally human-reviewed truth. This flag is separate from the older review/export scoring workflow; no artificial `reviewed` status is assigned. Normal source data enters training automatically, while abnormal recordings remain quarantined.

## Canonical vocabulary and loss accounting

Harte parsing uses pinned `mir_eval` 0.8.2. JazzSAMBA aliases are translated before parsing. Examples:

- `G-7` and `G:min7` share a representation.
- `C:6` and `C:maj6` share a representation.
- `C:maj/3` and `C:maj/E` share an absolute bass pitch class.
- `C:(1,5)` remains a power chord; it is not labeled major.

Every interval keeps its original symbol, translated Harte symbol, exact **octave-folded pitch-class set**, root, bass and source row. Octave/register and spelling remain in the original symbol, not in the numeric pitch-class representation. `canonical_key` describes pitch-class identity rather than the complete original voicing.

The first model predicts 13 root states (12 roots plus N) and 15 families: maj, min, 7, maj7, min7, dim, dim7, hdim7, aug, sus2, sus4, 5, maj6, min6, minmaj7. Extensions and inversions are retained in data but not predicted by these heads. Their projection loss is reported. Missing defining tones mask the family target rather than inventing a third. An explicitly omitted perfect fifth may retain the declared family. Unknown/unparseable labels and annotation gaps are masked, never turned into N. No-chord N supervises the root/no-chord head but not the family head.

This is an explicit baseline target alphabet, not a claim to predict full jazz extensions or bass. Report masked duration and projection loss alongside model results. Loss categories can overlap and must not be added to obtain total excluded duration.

## Timing policy

Nonpositive, overlapping, out-of-order and non-finite intervals quarantine a recording. Sub-sample endpoint differences up to 0.1 ms may be snapped to the file end. A no-chord N interval extending at most three seconds beyond the file may be trimmed to its boundary, with original times and an adjustment record retained. This handles common terminal CD-silence differences without shifting any internal chord times. Larger overruns and non-N overruns are quarantined; they are not automatically shifted or relabeled.

The published GuitarSet timing issue `04_Jazz1-200-B_comp` is quarantined. The other known issue is outside the selected Rock/Jazz subset. Performed annotations are identified by provenance metadata, never by annotation list position. Original ZIP/JAMS data remains unchanged.

## Splits and style

- JazzSAMBA official train/val/test membership is preserved, then abnormal recordings are excluded.
- RWC-Pop uses a deterministic 70/15/15 recording-group partition before quarantine. Metadata labels it Pop/J-pop; its role is **auxiliary popular music**, not verified rock.
- GuitarSet selects only the Rock and Jazz styles. All performers, keys, tempi, comping and solo versions with the same progression number stay together, including across styles. The three progression families occupy three different partitions. This strict structural split tests unseen progression templates, is small, and is not the standard published GuitarSet benchmark protocol.
- Duplicate recording identities and exact-audio hashes crossing partitions are rejected. Cross-dataset composition equivalence still requires curated shared work identities; source-scoped IDs alone cannot prove it absent.

On the initial build: 270 source recordings, 260 eligible, 10 quarantined. Eligible split sizes: 132 train / 63 val / 65 test. Source eligibility: RWC-Pop 97/100; GuitarSet 143/144; JazzSAMBA 20/26. Musical and style scope must remain visible when reporting results.

## Model and validation

The model is a small contextual MLP using the existing 24-dimensional FFT chroma/bass features at a 100 ms hop. Five centered frames provide 120 inputs by default, with edge padding confined to each 30-second chunk. Feature caches are keyed by source audio hash, annotation fingerprint, chunk bounds, feature version and vocabulary version. Hashes are rechecked before cached features are used.

Training uses masked root/family cross-entropy, AdamW and gradient clipping. Model selection and early stopping use validation loss only. `best.pt`, `last.pt`, `history.json`, `run.json` and `summary.json` record the experiment. Source/style frame metrics and their valid denominators are reported separately. No test audio is loaded or scored by the training entry point. A smoke run caps recordings per dataset and round-robins across styles within each dataset; it is not a population sample.

These frame metrics are not the earlier exact-symbol metric or formal mir_eval triads/sevenths benchmark scores. A complete held-out evaluation, uncertainty/error analysis, source-balanced sampling experiments and product model integration remain subsequent work. RWC can dominate duration in a full natural-sampling run; do not hide that with a single aggregate score.

In `summary.json`, elapsed seconds measure optimization in the current invocation only; feature preparation and earlier invocations before resume are not included. The six-epoch smoke history is preserved across both invocations.
