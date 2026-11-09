# Project guide

## Purpose and scope

ChordScope is a local portfolio and research prototype for reviewing harmony in rock and jazz. The product combines a working CPU chord recognizer with playback, acoustic evidence, interval editing and export. A separately deployed MOSS music-understanding service is available through an adapter. Published source labels are reused for lightweight training; MOSS reannotation is not required.

The current deliverable includes all application/training/evaluation source code, a trained portable lightweight model, all four lightweight training checkpoints and their associated configuration/history records. The MOSS base model is an external third-party download. VexFlow notation is postponed; the current visualizations are waveform, chroma and chord timeline.

## Setup on Mac

1. Clone the GitHub repository. Use Node.js 20.9+, pnpm/Corepack and a compatible Python environment. Conda with Python 3.12 is a good starting point.
2. Run `python3 scripts/verify-model-artifacts.py`; it should verify 15 files, including four training checkpoints and the serving artifact.
3. Run `./start.sh`, or double-click `start.command`. The script automatically selects the bundled lightweight artifact when no engine is explicitly selected, prepares missing packages, finds FFmpeg and starts both services.
4. Open http://127.0.0.1:3000/. The backend runs at http://127.0.0.1:18000/; `/docs` documents the API. Keep the launcher terminal open. Ctrl+C stops both processes.

For an isolated manual environment:

```bash
conda create -n chordscope python=3.12 -y
conda activate chordscope
python -m pip install -r backend/requirements.txt -r training/requirements.txt imageio-ffmpeg
PYTHON_BIN="$(command -v python)" ./start.sh
```

Optional settings are documented in `.env.example`. Existing `.env.local` values take precedence; remove obsolete server paths if moving a checkout to another computer. `LIGHTWEIGHT_MODEL_DIR` must point to a directory with the bundled manifest and weights, and `LIGHTWEIGHT_PYTHON` to a Python interpreter with PyTorch. The launcher supplies portable defaults, so neither needs manual configuration in a fresh checkout. First dependency downloads may take time; first frontend startup allows five minutes. Inspect `logs/` for errors. Do not run two launcher copies on the same ports.

## Use the workspace

Upload an audio recording, select a style for organization, then analyze. The default CPU engine accepts up to 20 minutes / 200 MB and processes the complete recording. It returns root/family chord intervals. Playback and clicking a chord share the same time axis. Waveform and the chroma overview provide acoustic references. They are not ground-truth labels.

Edit chord labels or interval boundaries, split/merge adjacent spans and save a revision. Revisions must continuously cover the recording. Export the selected version in JSON, CSV or LAB. Original predictions remain immutable and record their model/checkpoint identity. Results require human review.

## Source layout

| Path | Responsibility |
| --- | --- |
| `frontend/` | Next.js/React English workspace and API proxy |
| `backend/app/` | FastAPI, SQLite, decoding, evidence, model workers and review/export APIs |
| `training/` | Unified adapters/loader, vocabulary, baseline, experimental optimization and serving release tools |
| `evaluation/` | Dataset/clip preparation, reference processing and offline scoring |
| `model_artifacts/` | Git-versioned serving weights, checkpoints, metadata and checksums |
| `scripts/` | Launchers, model verification, dataset downloads and optimization runner |
| `infra/moss/` | Optional upstream deployment and model download tooling |
| `docs/`, `verification/`, `进度.md` | Usage/design details, validation evidence and implementation history |

The ignored `data/`, `datasets/`, `cache/`, `logs/` and development `models/` directories are runtime storage. Their source songs, user data and archives are not required for bundled-model inference and are not redistributed in Git.

## Data and training

The unified pipeline supports RWC-Pop, GuitarSet rock/jazz and JazzSAMBA. RWC-Pop is auxiliary popular music, not automatically a rock dataset. The pipeline preserves complex source symbols and projection losses, validates structural timing/audio identity, quarantines anomalies and retains grouped splits. See TRAINING.md and DATA_PREPARATION.md for inputs and commands.

The completed full-data baseline used 132 training and 63 validation recordings and reserved 65 test recordings. Early stopping selected epoch 10 of 18 completed epochs. Independent test accuracy remains unmeasured. Four archived checkpoints include both this run and the earlier engineering smoke run; the launcher selects the formal baseline's portable inference weights.

Training checkpoints retain original paths, implementation hashes and runtime constraints. They are provenance/reproducibility artifacts, not a guarantee that `--resume` works with arbitrary new code, datasets or hardware. Actual resumption requires matching fingerprints. OPTIMIZATION.md describes the next controlled experiments; do not treat prepared code as completed improved training.

## Optional MOSS

Use the deployment scripts and pinned model version under `infra/moss/` to obtain the upstream MOSS model and start its GPU service. The included CPU model is a different architecture. MOSS currently supports short clips (30 seconds); full-recording CPU analysis does not imply full-song MOSS support. When connecting a remote MOSS service, the audio path must also be available to that service; a localhost tunnel alone does not transfer audio files.

## Validation and limitations

See the README commands for checksum checks and regression tests. The current engineering record includes 20 backend and four serving tests, frontend type validation and a live 180.25-second / ~66 MiB upload through the Next.js proxy. The features and labels remain compatible with the published model. These checks are separate from independent transcription evaluation.

Remaining work includes VexFlow notation, model comparison controls, training-monitor UI, GPU optimization runs, independent test evaluation and richer jazz voicing/extension modeling. The application is a local single-user prototype: one inference task at a time, loopback networking and SQLite. No multi-user access-control or production deployment claim is made.
