# ChordScope

ChordScope turns recordings into an interactive workspace for exploring harmony. Upload audio, inspect chord changes, listen to vocal and instrumental tracks, generate a lead sheet, refine chord labels, and export the result.

[![Watch the product walkthrough](docs/media/demo-poster.jpg)](docs/media/ChordScope-Demo.mp4)

[Product walkthrough](docs/media/ChordScope-Demo.mp4) · [English captions](docs/media/ChordScope-Demo.srt)

## Features

- Full-recording chord analysis with timestamped chord changes.
- Vocal and instrumental separation, independent playback, and per-track chord analysis.
- Lead sheets with transcribed melody, rests, measures, chord symbols, and inline guitar diagrams.
- Vocal melody and combined vocal/instrumental melody views.
- Click-to-seek navigation and playback following that yields to manual browsing.
- Editable chord labels and timing, with updated ABC, MIDI, and JSON downloads.
- A Recent recordings page that groups related tracks by upload.
- A monochrome interface with lead-sheet and guitar-diagram views.

## Model design

The application uses a ChordFormer five-checkpoint ensemble for chord analysis, Demucs `htdemucs` for separation, and SheetSage2 for joint melody/chord/beat transcription. The timeline and lead sheet retain their respective model outputs.

The project's model-development work includes a trainable timbre-conditioning adapter, paired-recording supervision with pitch and boundary auxiliary tasks, and complex-chord training with family-balanced sampling and extension supervision. These trained research variants are documented separately from the application's default weights.

Read the [technical description](docs/TECHNICAL_DESCRIPTION.md), [model card](docs/MODEL_CARD.md), and [evaluation summary](docs/EVALUATION.md) for architecture, training contributions, and measured scope.

## Run locally on Windows

Requirements: Git, Conda, Node.js 20.9 or newer, pnpm, and a compatible NVIDIA GPU/driver for the complete workflow.

```powershell
git clone https://github.com/zhouyunhe55-blep/chordscope.git aimusic
cd aimusic
conda create --prefix .\.venv python=3.12 pip -y
.\.venv\python.exe -m pip install -r backend/requirements.gpu.lock.txt
.\.venv\python.exe scripts/setup_chordformer.py
.\scripts\setup_sheetsage2.ps1
Push-Location frontend
pnpm install --frozen-lockfile
Pop-Location
.\start.ps1
```

Open `http://127.0.0.1:3000`. API documentation is at `http://127.0.0.1:18000/docs`. Subsequent starts only require `start.ps1`; Ctrl+C stops the services. Setup downloads pinned model assets. Demucs downloads its model on first use.

See [Windows setup](docs/WINDOWS_LOCAL.md) for configuration and troubleshooting. The included lightweight CPU model remains available through the shell launcher on macOS/Linux for chord analysis; the complete separation and lead-sheet workflow uses the Windows CUDA setup.

## Repository layout

| Directory | Contents |
| --- | --- |
| `frontend/` | Next.js, React, TypeScript, abcjs, and SVG guitar diagrams |
| `backend/app/` | FastAPI, preprocessing, task orchestration, SQLite, and exports |
| `training/` | Inference adapters, trainable research variants, and training tools |
| `evaluation/` | Dataset preparation, scoring, and evaluation tools |
| `model_artifacts/` | Model provenance, checksums, CPU weights, and result snapshots |
| `scripts/` | Setup, launch, download, and verification tools |
| `docs/` | Current product, architecture, model, training, and evaluation documentation |

Uploaded recordings, datasets, downloaded third-party weights, environments, and runtime caches are stored locally and excluded from Git. Model identities and source attribution remain in manifests.

## Documentation

| Document | Purpose |
| --- | --- |
| [Windows setup](docs/WINDOWS_LOCAL.md) | Install, start, configure, and troubleshoot |
| [User guide](docs/USAGE.md) | Upload, browse, edit, and export |
| [Technical description](docs/TECHNICAL_DESCRIPTION.md) | Model construction and application architecture |
| [Model card](docs/MODEL_CARD.md) | Active models, provenance, and output interpretation |
| [Training](docs/TRAINING.md) | Trainable models and reproduction entry points |
| [Data preparation](docs/DATA_PREPARATION.md) | Data sources, labels, splits, and storage |
| [Evaluation](docs/EVALUATION.md) | Retained results, metrics, and verification |

## Attribution

ChordScope builds on [ChordFormer](https://github.com/mwaseemrandhawa/ChordFormer), [Demucs](https://github.com/facebookresearch/demucs), [SheetSage2](https://huggingface.co/m-a-p/SheetSage2), [MERT](https://huggingface.co/m-a-p/MERT-v2-FullSong), and [abcjs](https://github.com/paulrosen/abcjs). Model and dataset assets retain their upstream terms; SheetSage2 weights are identified as CC BY-NC 4.0 in the local adapter.

The application runs locally as a single-user workspace. Automatic transcriptions are editable musical starting points; individual recordings do not carry a measured accuracy score.
