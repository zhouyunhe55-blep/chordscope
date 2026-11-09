# Serving the trained lightweight model

The full-data baseline completed 18 epochs with validation early stopping; the selected checkpoint is from epoch 10. Independent test data has not been scored. This model predicts roots/no-chord and 15 chord families, not complete jazz extensions, bass or inversions.

## Publish a completed run

Use the Python environment containing PyTorch, mir_eval and the training dependencies:

```bash
python -m training.release \
  --run /root/autodl-tmp/chordscope/reports/full-baseline-20261108-1030 \
  --destination /root/autodl-tmp/chordscope/models/chordscope-lightweight
```

Publishing requires `status.json` to say completed and matching checkpoint/summary signatures and metrics. It exports the **best** model weights without optimizer state, checks that the CPU architecture can load them, writes a manifest, and atomically updates `current` to an immutable SHA-256 release directory. Original best/last training checkpoints remain unchanged. Keep ad-hoc exported releases under ignored `models/`; the verified portable baseline and original training checkpoints are explicitly versioned under `model_artifacts/`.

The manifest records the checkpoint hash, architecture/context, feature/vocabulary versions, feature code hash, training signature, best epoch and limitations. Every worker invocation checks the weights and feature implementation. Changing acoustic features requires compatibility verification and generally retraining; do not simply re-export to bypass the feature hash check.

## Backend configuration

```bash
export ANALYSIS_ENGINE=lightweight
export LIGHTWEIGHT_MODEL_DIR=/root/autodl-tmp/chordscope/models/chordscope-lightweight/current
export LIGHTWEIGHT_PYTHON=/root/miniconda3/envs/moss-music/bin/python
```

Start the existing single-worker API using `scripts/start-api.sh`. That server script defaults to the lightweight engine when a published artifact exists; an explicit `ANALYSIS_ENGINE=moss` overrides this. The root local launcher now automatically selects the bundled `model_artifacts/lightweight` CPU model on fresh checkouts unless an engine is explicitly configured. Starting the API directly still requires the engine/model environment settings.

The API environment itself does not need PyTorch: an asynchronous worker uses `LIGHTWEIGHT_PYTHON` in the project root, hides CUDA devices, and performs CPU inference. Worker timeout/cancellation kills its process group. One analysis runs at a time. This is appropriate for the current low-concurrency application, not a production throughput design. Health checks validate the artifact/runtime and cache successful checks for 60 seconds; predictions recheck artifact contents.

On Mac, copy the published `manifest.json` and `weights.pt` to a local artifact directory, install `training/requirements.txt` into the local inference environment, then set the three variables in the ignored root `.env.local`. Use a local absolute path and Python executable, not the server's paths. `./start.sh` or `start.command` loads those settings. This workspace's artifact is already installed under `models/chordscope-lightweight/current`; the Mac virtualenv has CPU PyTorch installed.

## API behavior

`GET /api/health` retains the legacy `model` readiness field for the configured default and adds `engine` plus per-engine readiness under `engines`. No internal artifact directory is exposed in health responses.

Upload audio through the existing endpoint, then submit an analysis:

```json
{
  "asset_id": "ID_RETURNED_BY_UPLOAD",
  "style": "rock",
  "engine": "lightweight"
}
```

`engine` can be `lightweight` or `moss`. Omitting it uses `ANALYSIS_ENGINE`. The MOSS request path remains unchanged. If the lightweight artifact/runtime is unavailable, creation returns HTTP 503 and releases the busy slot. Existing SQLite databases gain an `engine` column; old analysis rows are attributed to MOSS.

Lightweight output uses the existing schema: contiguous chord intervals, immutable original result, review versions and JSON/CSV/LAB exports. JSON results preserve model ID, checkpoint hash and training signature. Intervals follow a 100 ms frame grid and are merged when consecutive labels match. They are not exact hand-annotated boundaries. Every prediction remains `needs_review`; no softmax confidence is advertised as calibrated certainty. The shared label parser now accepts the model's minor-major seventh family so generated labels can be revised/exported consistently.

The UI identifies the lightweight engine and its root/family limitation. This does not replace the MOSS weights or establish superiority over MOSS. Accuracy testing, error analysis and full model comparison remain separate work.

## Verification and rollback

Backend tests cover engine selection/unavailability, migration, revisions, exports and worker cleanup. Serving tests reject incomplete training runs and tampered weights, then exercise portable CPU inference. A real 30-second RWC-G recording passed the live server API upload/analysis/export workflow. A synthetic one-second clip passed the Mac frontend proxy/CPU workflow; it is a plumbing test, not an accuracy result.

To switch back to MOSS, set `ANALYSIS_ENGINE=moss`, start MOSS separately, and restart the API. To roll back a lightweight version, repoint `current` to a prior verified release. Analyses keep their original model metadata, so changing the active model does not rewrite history. The server database/code were backed up before migration under `backups/pre-lightweight-*`.

## Full recordings

The lightweight engine now supports full recordings up to 20 minutes / 200 MB by default. MOSS remains limited to 30-second clips. See [LONG_AUDIO.md](LONG_AUDIO.md) for context-preserving batched inference, visualization and configuration details.
