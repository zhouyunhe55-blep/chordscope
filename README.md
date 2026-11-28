# ChordScope

An music analysis portfolio for **rock and jazz**, built with Next.js and a Python/FastAPI backend. Upload a recording, inspect its predicted chords alongside playback and acoustic evidence, correct intervals, and export a reviewed version.

The repository includes the trained **lightweight CPU model**, all four lightweight training checkpoints and their metadata. The portfolio runs on a Mac without a GPU or a connection to the training server.

## Research plan

See the [Chinese research proposal for robust chord recognition under distortion and live recording conditions](docs/ROBUST_CHORD_RECOGNITION_PLAN.md). It proposes paired timbre-consistency training and component-wise fusion of mix, accompaniment and bass evidence, with controlled experiments and a staged evaluation plan. The proposal describes the full research objectives; broad robustness and accuracy gains remain unvalidated.

An offline experimental implementation is now available: [setup and reproduction](docs/ROBUSTNESS_IMPLEMENTATION.md), [initial results and limitations](docs/ROBUSTNESS_RESULTS.md). It includes paired-effects training, learned gates and grouped evaluation. The pilot does not establish consistent gains under distortion, and the production model remains unchanged.

The [second-stage plan](docs/TIMBRE_ADAPTATION_PLAN.md) adds a pinned SheetSage2 comparison and tone-conditioned adaptation of the final ChordFormer encoder layer. This is experimental work, with no automatic production-model replacement.

The [second-stage implementation](docs/TIMBRE_IMPLEMENTATION.md) and [local comparison results](docs/TIMBRE_RESULTS.md) are available. SheetSage2 ran on the same development audio as the unchanged fivefold engine; tone-conditioned adaptation remains an unproven research path. External weights are not included in Git.

## Windows GPU workflow

The Windows launcher now uses **ChordFormer** by default. Uploads can automatically run full-recording chord analysis, Demucs vocal/instrumental separation and per-stem ChordFormer analysis on CUDA. History groups tracks by original upload. Instrumental tracks show suggested guitar fingerings; vocal tracks show generated SATB-style arrangements. These displays are suggestions derived from chord labels, not transcription of performed guitar fingerings, four sung voices or precise rhythms.

```powershell
conda create --prefix .\.venv python=3.12 pip -y
.\.venv\python.exe -m pip install -r backend/requirements.gpu.lock.txt
.\.venv\python.exe scripts/setup_chordformer.py
cd frontend
pnpm install --frozen-lockfile
cd ..
.\start.ps1
```

Install Git, Node.js 20.9+ and pnpm first. CUDA inference requires a compatible NVIDIA GPU/driver. The setup downloads pinned third-party source and five verified checkpoints; model weights, environments, caches and uploaded recordings are not added to Git. Demucs caches its weights on first use. Review upstream license/attribution terms before redistributing third-party assets. See [Windows instructions](docs/WINDOWS_LOCAL.md) and [model provenance](model_artifacts/chordformer/manifest.json).

## Quick start

Install Node.js 20.9+, pnpm (or Corepack), and a compatible Python 3.10+ installation or Conda. Python 3.12 is recommended for a new Conda environment. Initial dependency downloads require internet access.

```bash
git clone https://github.com/zhouyunhe55-blep/aimusic.git
cd aimusic
python3 scripts/verify-model-artifacts.py
./start.sh
```

On macOS, double-clicking `start.command` also starts both services. Open [the workspace](http://127.0.0.1:3000/); API documentation is at [localhost:18000/docs](http://127.0.0.1:18000/docs). Press Ctrl+C in the launcher terminal to stop services. Initial dependency installation and frontend compilation may take several minutes.

With no explicit configuration, the launcher selects `model_artifacts/lightweight`, installs missing backend/inference dependencies and locates FFmpeg. It uses a project virtual environment or the configured Conda environment; see [startup details](docs/LOCAL_START.md). Optional `.env.local` settings override the automatic choices; start from [.env.example](.env.example). The app binds to loopback and is intended for single-user local use.

## Current functionality

- Full-recording CPU chord analysis: **20 minutes / 200 MB** by default, with contiguous timestamps through the end of the recording.
- Playback, waveform, pitch-class/chroma evidence, a chord timeline and click-to-seek navigation.
- Chord label/interval edits, split/merge actions, immutable original predictions and saved revisions.
- JSON, CSV and LAB exports of the selected result version.
- Engine provenance, artifact verification and a separate MOSS inference adapter.
- Published-label dataset adapters, unified vocabulary with preserved raw labels, quarantine, grouped train/validation/test splits, training and optimization scripts.

**The Windows workflow now includes VexFlow notation, guitar diagrams and suggested four-part arrangements.** A frontend engine comparison screen and training dashboard also remain pending. MOSS has a separate 30-second clip limit and needs a separately started GPU service. The default Mac workflow uses the bundled lightweight model.

## Included models

| Files | Purpose |
| --- | --- |
| `model_artifacts/lightweight/weights.pt` | Portable best-model inference weights, approximately 96 KiB |
| `model_artifacts/lightweight/manifest.json` | Architecture, vocabulary, feature hash, checkpoint identity and limitations |
| `model_artifacts/training-checkpoints/full-baseline-20261108-1030/{best,last}.pt` | Both full-data training checkpoints |
| `model_artifacts/training-checkpoints/lightweight-smoke-v1/{best,last}.pt` | Both engineering smoke-training checkpoints |
| `model_artifacts/checksums.json` | Sizes/SHA-256 hashes for 15 bundled artifact and metadata files |

The formal lightweight baseline completed 18 epochs and selected epoch 10 by validation loss (3.1484). It predicts roots/no-chord and 15 chord families. Full bass/inversions and jazz extensions are not predicted by its heads. The independent test set has **not** been evaluated. The proposed optimization experiments have not yet run; no improved accuracy is claimed.

All project-trained lightweight weight/checkpoint files are ordinary Git files. The separate third-party [MOSS-Music-8B-Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct) base weights are obtained through the included deployment downloader, not bundled in Git. See [model inventory](model_artifacts/README.md). Audio datasets, uploaded songs, local databases, credentials, installed dependencies and caches are not included.

## Architecture

```text
Browser → Next.js (English UI, /api proxy)
                   ↓
          FastAPI (one analysis at a time)
             ├─ SQLite: assets, analyses, revisions
             ├─ FFmpeg: normalized 24 kHz mono audio
             ├─ CPU worker: verified lightweight model
             └─ Optional external MOSS GPU service
```

The backend uses filesystem storage and SQLite. Redis/RQ is not required. CPU inference preserves global acoustic features and model context while processing bounded batches; visualization is downsampled separately. See [full-recording behavior](docs/LONG_AUDIO.md).

## Documentation

| Guide | Contents |
| --- | --- |
| [Project guide](docs/PROJECT_GUIDE.md) | Setup, usage, folder structure, data/training path, validation and current limits |
| [Local startup](docs/LOCAL_START.md) | Python/Conda selection, ports and troubleshooting |
| [Mac model setup](docs/MAC_LOCAL_MODEL.md) | CPU integration and verification |
| [Model serving](docs/MODEL_SERVING.md) | Publishing, artifact verification and rollback |
| [Unified training](docs/TRAINING.md) | Dataset adapters, vocabulary, splits and training |
| [Optimization](docs/OPTIMIZATION.md) | Prepared controlled experiments and metric interpretation |
| [Product status](docs/PROJECT_STATUS.md) | Implemented and pending frontend/backend capabilities |
| [Progress](进度.md) | Dated implementation and validation history |
| [MOSS deployment](infra/moss/README-MOSS.md) | Optional upstream GPU environment and download scripts |

Earlier Chinese design documents remain for project history; the application UI and current project guide are English. Historical plans and pilot counts may differ from the latest status.

## Verification

```bash
python3 scripts/verify-model-artifacts.py
.venv/bin/python -m training.predict --artifact model_artifacts/lightweight --check
# Backend tests need FFmpeg; set FFMPEG_BIN if ffmpeg is not on PATH.
PYTHONPATH=backend .venv/bin/python -m pytest backend/tests -q
.venv/bin/python -m unittest discover -s tests -p 'test_serving.py' -v
```

Latest full-recording verification: 20 backend tests, four CPU serving tests and frontend TypeScript checks passed. A 180.25-second / ~66 MiB synthetic upload passed the actual frontend proxy, CPU inference, visual evidence endpoints and all exports with complete coverage. These checks establish engineering behavior, not musical recognition accuracy. Evidence is under `verification/2026-11-09/`.
