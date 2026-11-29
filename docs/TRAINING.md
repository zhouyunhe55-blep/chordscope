# Model training

The project retains trainable adaptations of the ChordFormer backbone and an independent jazz-feature model. The application continues to use the default models identified in the [model card](MODEL_CARD.md). Training a research variant does not change that configuration.

## Shared protocol

Audio fine-tuning starts from original ChordFormer fold 0. CQT selection, six-component targets, checkpoint identities, and cached-feature hashes remain tied to the native model. Data are grouped by recording/work identity before deriving clips or alternative recording conditions. Validation loss selects checkpoints; test data are evaluated after selection. Multiple fixed seeds are retained in the final result snapshots.

Training uses PyTorch, AdamW, and gradient clipping. Unknown target fields are masked. Clean-data replay or teacher constraints are applied where specified by the relevant protocol. The [data guide](DATA_PREPARATION.md) identifies inputs and the [evaluation summary](EVALUATION.md) defines result scope.

## Timbre conditioning

`training/robustness/tone.py` implements the 18,496-parameter recording-condition adapter described in the [architecture](TECHNICAL_DESCRIPTION.md). The conditioning variant updates the adapter, fourth Conformer layer, and output head while freezing the first three layers. Controls isolate ordinary final-layer fine-tuning and adapter-only learning.

```powershell
.\.venv\python.exe scripts/verify_tone_native.py
.\.venv\python.exe -m training.robustness.tone_train --help
```

The trainer requires a prepared prefix-feature manifest and a separate output directory. Its options include method, epochs, steps, and seed. The retained larger-data protocol uses three seeds per method, 12 epochs, and 100 steps per epoch. See `model_artifacts/large-timbre-v1/` for the final summaries and protocol records.

## Paired recording learning

`training/robustness/paired_model.py` trains the first two Conformer layers and output projection, with pitch-class, boundary, and optional paired-representation supervision. The last two layers are frozen. Clean GuitarSet training samples are replayed during optimization.

Prepare Guitar-TECHS data and the clean replay cache before invoking `python -m training.robustness.paired_train`. The entry point reads its fixed local data/protocol paths. The retained protocol compares supervised paired learning and added representation consistency across three seeds, with eight epochs and 80 steps per epoch. The held-out player/recording setup is defined before training.

Final checkpoint identities, protocols, and evaluation records are under `model_artifacts/paired-harmony-v3/`.

## Complex chord learning

`training/robustness/complex_train.py` compares uniform sampling, family-balanced sampling, and additional extension-presence supervision with a common backbone initialization and budget. It updates the first two Conformer layers and output projection. Pitch-class supervision is included.

Prepare the 21-family catalog, rendered audio/cache, Band100 training data, clean GuitarSet cache, and paired-recording cache before invoking `python -m training.robustness.complex_train`. The trainer reads its prepared local paths. Three methods across three seeds use six epochs and 80 steps per epoch. Ambiguous generated pitch sets supervise only consistent target fields.

Final protocols, label audits, checkpoint identities, and evaluation records are under `model_artifacts/complex-training-v1/`.

## Jazz feature learning

`training/robustness/jazz_model.py` uses 49-dimensional NNLS chroma/context features. A root/family model supplies predicted root probabilities to extension models. Comparisons use absolute-pitch features or soft predicted-root alignment with masked, partially specified extension labels.

Prepare the mapped JAAH feature protocol before invoking `python -m training.robustness.jazz_train`. The retained protocol uses three seeds, at most six epochs, and 120 steps per epoch. Checkpoint selection includes the initial state and uses validation loss. JSIR annotations contribute coverage auditing, not audio/feature training.

Final feature provenance, protocols, identities, and scores are under `model_artifacts/jazz-adaptation-v1/`. These checkpoints are independent feature models, not ChordFormer weights.

## Reproduction and model files

Original audio, source features, derived caches, and research checkpoint binaries stay in local `datasets/` and `runs/`. Public result snapshots retain protocols, source identities, checksums, and aggregate scores. Obtain source assets under their own terms, prepare the matching caches, and use a fresh run directory when changing a protocol.

The optional lightweight CPU baseline has a separate training path through `training/adapters.py`, `training/train.py`, and `training/release.py`. Its serving weights and integrity-linked checkpoints remain under `model_artifacts/`; they are not the Windows ChordFormer ensemble.

Publishing retains immutable release snapshots. Windows activates a verified serving-directory copy without requiring symlink privileges; systems using symlinks retain the pointer-based path. Republish operations preserve prior snapshots and reject unexpected user files in the managed serving directory.
