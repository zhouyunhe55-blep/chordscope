# Local trained-model integration on Mac

Verified on 2026-11-09 on macOS ARM64. The trained lightweight chord recognizer runs on CPU and needs neither a GPU nor a running training server.

## Installed model

- Model: `lightweight-c404be00a00bd86c`, full-data baseline best epoch 10 (18 epochs completed).
- Server artifact was downloaded again and its SHA-256 verified: `c404be00a00bd86cd5c1c68284d5a6aa13715808a9707bb6f58e9937e407cfa3`.
- Local artifact: `models/chordscope-lightweight/current/manifest.json` and `weights.pt`.
- Runtime: local `.venv`, CPU PyTorch. The serving model factory no longer imports the training loader. Source-label parsing dependencies are loaded only when parsing source labels.
- This is the existing lightweight baseline, not MOSS and not the pending optimization candidate. The server currently has no GPU; no new training was started.

## Start and use

From the project root, run `./start.sh`, or double-click `start.command`. Open http://127.0.0.1:3000/. Stop an existing launch before starting another copy.

Ignored root `.env.local` selects `ANALYSIS_ENGINE=lightweight`, the absolute local artifact path in `LIGHTWEIGHT_MODEL_DIR`, and the local Python executable in `LIGHTWEIGHT_PYTHON`. These settings are already installed on this Mac. Do not use the server Python or model paths here.

Upload a recording up to 20 minutes / 200 MB with the lightweight engine. Entire recordings are analyzed; see LONG_AUDIO.md. The workflow supports playback, waveform/chroma evidence, chord timeline, review edits and JSON/CSV/LAB export. Results require review: the model predicts roots/no-chord and 15 families, without full jazz extensions or inversions.

For a direct integrity/readiness check:

```bash
.venv/bin/python -m training.predict --artifact models/chordscope-lightweight/current --check
```

The first import of local dependencies may be slow while files are read. Model readiness must succeed before analysis. This Mac's initial cold-loading delay was observed in Python package-file reads; the completed integration check below ran after loading. Timing is not a general latency guarantee.

## Verified workflow

The actual Next.js proxy and FastAPI worker processed a six-second synthetic two-chord signal on CPU in approximately 1.04 seconds after warm-up. Health identified the trained lightweight model as ready. Upload, analysis, waveform, chroma, audio playback endpoint and all three exports succeeded. This checks integration, not musical accuracy or browser rendering. Evidence: `verification/2026-11-09/mac-model-integration/smoke.json`.

The portable lightweight weights and all four training checkpoints are now versioned in `model_artifacts/`; fresh clones select the bundled CPU artifact automatically. Local machine-specific configuration remains outside Git. Original development copies under `models/` remain ignored. See MODEL_SERVING.md for model provenance, release checks and rollback, and OPTIMIZATION.md for future GPU experiments.
