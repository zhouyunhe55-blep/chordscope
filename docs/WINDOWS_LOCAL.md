# Windows local setup

The complete workflow uses ChordFormer, Demucs, and SheetSage2 on the local NVIDIA GPU. The working checkout is `G:\project\music\aimusic`. Run commands from the repository root.

## Install

Install Git, Conda, Node.js 20.9 or newer, pnpm, and a compatible NVIDIA driver. The verified local runtime uses Python 3.12 and PyTorch 2.6.0 with CUDA 12.4 on an RTX 4070 with 12 GB VRAM.

```powershell
conda create --prefix .\.venv python=3.12 pip -y
.\.venv\python.exe -m pip install -r backend/requirements.gpu.lock.txt
.\.venv\python.exe scripts/setup_chordformer.py
.\scripts\setup_sheetsage2.ps1
Push-Location frontend
pnpm install --frozen-lockfile
Pop-Location
```

ChordFormer setup retrieves pinned source, applies the compatibility patch, and verifies five checkpoints. SheetSage2 setup creates `.envs/sheetsage2` and retrieves pinned transcription/base snapshots. Demucs downloads `htdemucs` on first use. Setup requires network access; cached inference runs locally.

## Start and stop

```powershell
.\start.ps1
```

- Website: `http://127.0.0.1:3000`
- API: `http://127.0.0.1:18000`
- API reference: `http://127.0.0.1:18000/docs`

Keep the terminal open. Ctrl+C stops the application. Logs are under `logs/`. The Windows launcher defaults to ChordFormer and configures the frontend API proxy.

## Configuration

The Windows launcher reads environment variables from its terminal session. Set overrides before starting:

```powershell
$env:ANALYSIS_ENGINE = 'chordformer'
$env:CHORDSCOPE_DEVICE = 'cuda'
$env:FRONTEND_PORT = '3000'
$env:BACKEND_PORT = '18000'
$env:MAX_AUDIO_SECONDS = '1200'
$env:MAX_UPLOAD_MB = '200'
.\start.ps1
```

Other overrides include `CHORDSCOPE_DATA`, `FFMPEG_BIN`, and `SHEETSAGE2_PYTHON`. Run the API with one worker: task ownership and compute scheduling are maintained in-process.

The macOS/Linux shell launcher reads `.env.local` as trusted shell settings and supports the bundled lightweight CPU model for a reduced chord-analysis workflow. CUDA separation and the current SheetSage2 adapter require a compatible runtime.

## Local storage

| Path | Purpose |
| --- | --- |
| `data/` | SQLite history, decoded uploads, and analysis outputs |
| `data/stems/` | Full-duration vocal/instrumental files |
| `data/lead-sheets/` | Notation, MIDI, JSON, and edited scores |
| `vendor/ChordFormer/` | Pinned source and checkpoints |
| `cache/torch/` | Demucs weights |
| `cache/sheetsage2/` | Transcription and base-model snapshots |
| `.envs/sheetsage2/` | Isolated transcription dependencies |

## Troubleshooting

If the website cannot open, inspect `logs/frontend.log` and `logs/backend.log` and confirm the launch terminal is running. Release an occupied port through its owner or configure a different port.

For model availability, run `.\.venv\python.exe -m training.chordformer --check`. For lead-sheet failures, inspect `data/lead-sheets/<asset-id>/worker.log` and verify SheetSage2 installation.

For development hot-reload failures, open the frontend directly on its configured port. An added proxy must support HTTP and WebSockets. Restart the development server after configuration changes.

New uploads separate automatically when **Separate vocal & instrumental tracks** is enabled before **Analyze & separate**. Existing original analyses can start separation through their track panel.
