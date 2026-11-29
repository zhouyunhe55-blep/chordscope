# Model assets and retained results

The active product models are identified in the [model card](../docs/MODEL_CARD.md). This directory retains reproducibility metadata and consolidated result snapshots, with third-party model binaries retrieved separately.

| Directory | Purpose |
| --- | --- |
| `chordformer/` | Pinned upstream source/checkpoint identities and five weight hashes |
| `lightweight/` | Supported portable CPU serving weights and manifest |
| `training-checkpoints/` | Integrity-linked CPU best/last checkpoints and associated metadata |
| `large-timbre-v1/` | Retained recording-condition training/evaluation snapshot |
| `paired-harmony-v3/` | Retained paired-recording supervision snapshot |
| `complex-training-v1/` | Retained complex-chord training/evaluation snapshot |
| `jazz-adaptation-v1/` | Retained independent jazz-feature model snapshot |
| `band100-v2/` | Multi-instrument data provenance and composition identities |

`checksums.json` verifies the bundled CPU artifacts, including their linked checkpoint metadata. Run `python scripts/verify-model-artifacts.py`. The CPU model predicts roots/no-chord and fifteen chord families; it is separate from the Windows ensemble.

ChordFormer binaries are installed under ignored `vendor/ChordFormer/`; SheetSage2/MERT and Demucs weights are installed under ignored `cache/` paths. Original recordings, feature arrays, derived audio, and research checkpoint binaries remain local. The snapshots here retain source identities, protocols, checkpoint hashes, and aggregate measurements.

See the [technical description](../docs/TECHNICAL_DESCRIPTION.md), [training guide](../docs/TRAINING.md), and [evaluation summary](../docs/EVALUATION.md). Dataset and model ownership remains with the respective sources.
