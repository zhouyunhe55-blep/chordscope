# Accuracy diagnosis and controlled optimization

Status on 2026-11-08: optimization code and CPU fixture tests are available locally. The GPU server's SSH port 38197 refused connections, so the new real-data audit and candidate runs have **not** been executed. No new accuracy improvement is claimed, and the deployed `lightweight-c404be00a00bd86c` artifact remains active.

## Evidence and hypotheses

The completed baseline selected epoch 10 by validation loss and stopped at epoch 18 after eight non-improving epochs. Validation frames were 61.81% RWC-Pop, 12.09% GuitarSet Jazz, 13.26% GuitarSet Rock and 12.85% JazzSAMBA. JazzSAMBA validation has one eligible recording; many frames do not provide many independent works. GuitarSet progression 2 is train, 3 validation and 1 test. Keep that strict split instead of shuffling related performances across partitions.

The first model uses only 24 FFT chroma/bass dimensions and a 0.5-second context window, with fixed LR 0.001 and natural duration-weighted sampling. Its family classifier reads absolute pitch classes. These are candidate bottlenecks, not proof of incorrect source labels. Actual class distributions, source losses and musical alignment need the real-data audit.

## New diagnostics

`python -m training.diagnostics --data DATA --output REPORT --verify-audio` checks training/validation audio hashes, source balance, family duration distributions, gaps/masking, adjustments and group/audio leakage. It flags families absent in training and computes distribution divergence. It does not open test labels or assign new annotations.

Optimized evaluation records unweighted frame root/family losses and accuracy, pitched root+family joint accuracy, per-record and per-source/style metrics, confusion matrices, per-class support/precision/recall and valid denominators. Macro statistics prevent long recordings from hiding poor performance elsewhere. The primary candidate selection metric is target-style macro joint accuracy: equal Rock/Jazz weight, equal source weight within a style, and equal recording weight within a source. Auxiliary popular music remains visible in micro and source reports.

**Do not compare this joint/macro percentage directly to the old 40.03% family-only frame accuracy.** Reevaluate the original checkpoint with the new evaluation code, then compare identical metrics and supervision masks on the same validation manifest. Test data remains reserved.

## Three candidate arms

1. `balanced-baseline`: original model/context, source-and-record-balanced sampling, stronger weight decay and validation-plateau LR reduction.
2. `root-relative`: a separate root model and root-relative family branch, 1.1-second context, feature-space transposition, capped square-root family weighting and 0.02 label smoothing.
3. `root-relative-expanded`: the same model/strategy with conservatively recovered and alternate training references.

These are combination experiments, not single-factor causal ablations. No test-set or aggregate improvement is guaranteed.

The root-relative model learns families from reference-root-aligned inputs during training. Every actual evaluation/inference uses the **predicted** root; true validation roots are only used for a separately labeled oracle-family diagnostic. It is never substituted for the end-to-end score. Feature-space transposition rolls chroma/bass pitch classes and shifts pitched-root targets; it preserves N, unknown masks and family labels. This is regularization of the existing representation, not newly recorded audio.

Sampling balances source/style groups and then recordings, reducing domination by long tracks. Validation sampling stays natural; record/source/style macro metrics are computed afterward. Class weights come only from training labels. The LR scheduler halves LR on a source-macro loss plateau (patience 2, minimum 1e-5), while early stopping uses the target macro joint metric (patience 12). Max epochs are 50. Checkpoints include optimizer, scheduler and RNG state; changed data/code/settings require a new experiment directory.

## Reuse source labels without reannotation

`training.expand_data` creates a separate derived training dataset. It can recover training recordings whose only issue is zero-duration source events, or only terminal N annotations extending beyond the actual file. It never clips a non-N overrun or guesses an overlapping chord. Positive-duration source spans are preserved; corrections have an audit trail. It does not repair published timing problems by guessing offsets.

Available JazzSAMBA alternate mixtures and their own published CSV annotations are added only for official training work IDs, with audio hashes and the same work group. Duplicate audio is skipped. More takes do not imply more independent compositions. Original validation/test files are copied byte-for-byte; held-out identity fields are checked for leakage but their targets are not used to choose repairs or train models. Original archives, references and unified-v1 are retained. Actual recovery/alternate counts cannot be known until the server run completes.

## Server execution after connectivity is restored

Sync the latest project code first. The server's `moss-music` environment already has the required dependencies.

```bash
cd /root/autodl-tmp/chordscope/application
screen -dmS chordscope-opt-v2 bash scripts/run-optimization.sh
```

The runner audits original data, reevaluates the original best checkpoint, runs all three candidate arms, and writes comparisons. Reports live under `reports/optimization-v2/`; individual trials keep history, per-class metrics and best/last checkpoints. The new training manifest is `datasets/unified-train-expanded-v1/`. Environment overrides include `CHORDSCOPE_ROOT`, `PYTHON_BIN`, `FFMPEG_BIN`, `DEVICE`, `EXPERIMENT_ROOT` and `BASELINE_RUN`.

Use a new `EXPERIMENT_ROOT` when changing settings. The script can resume interrupted trials with matching fingerprints. `comparison.json` asserts matching validation manifests and scored-frame counts, reports positive and negative deltas, and does not activate a model. Review source/style regressions and held-out evaluation policy before publishing a winner.

Current CPU serving supports both model architectures; the existing artifact is backward compatible. No candidate replaces it automatically. Serving still predicts the same limited root/family vocabulary, not complete bass/extensions.

## Verification

Run `FFMPEG_BIN=/path/to/ffmpeg python -m unittest discover -s tests -p 'test_*.py' -v`. Seventeen local tests passed, including old/new CPU artifact inference, augmentation invariance, equal sampling mass, target masks, byte-identical held-out splits, training-only safe recovery and a synthetic optimization/resume loop. Synthetic fixtures prove mechanics, not real-music accuracy. Backend regression and the original artifact readiness were also rechecked.
