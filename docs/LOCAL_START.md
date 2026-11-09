# One-command local startup

From the repository root:

```bash
./start.sh
```

On macOS, you can also double-click `start.command` in Finder. The terminal stays open while the app runs. Press **Ctrl+C** to stop both the frontend and backend, including their child processes.

Open `http://127.0.0.1:3000`. API documentation is at `http://127.0.0.1:18000/docs`. The launcher points the Next.js API proxy to the backend automatically. Backend and frontend logs are appended under `logs/`.

## First run

Install Node.js 20.9+ (or a compatible newer version), pnpm or Corepack, and Python 3.10+ or Conda before starting. Internet access is needed for missing dependencies. The launcher:

1. Uses `PYTHON_BIN` when set, then an existing project `.venv`, then the Conda environment `chord-api`. If Conda is available without that environment, it creates a Python 3.12 environment in the project `.venv`. Without Conda, it creates a regular Python virtual environment there.
2. Installs missing backend packages and frontend packages from the pnpm lockfile. If no engine is explicitly configured, selects the Git-versioned CPU artifact in `model_artifacts/lightweight` and installs missing PyTorch inference dependencies.
3. Locates FFmpeg. If no executable is available, installs the `imageio-ffmpeg` wheel in the selected Python environment and uses its bundled binary.
4. Checks both ports, starts the backend, waits for readiness, starts the frontend, then waits for the web page to respond.

Package downloads or environment creation can take a few minutes. Existing Conda/virtual environments may receive missing Python packages. For isolation, create a project `.venv` before starting, or explicitly set `PYTHON_BIN`.

The launcher starts **local** frontend and backend services. It does not connect to the remote API automatically or start/train MOSS. A fresh checkout includes the lightweight weights and automatically enables CPU inference without a model download. Explicit environment settings take precedence. Without a ready configured engine, history/review features remain available; see MODEL_SERVING.md. Existing server history is not copied into the local database.

## Optional settings

Environment variables can be set in the terminal or in the ignored root `.env.local`. That file is sourced as shell code; use only your own trusted settings.

```bash
FRONTEND_PORT=3001
BACKEND_PORT=18001
CONDA_ENV=chord-api
# PYTHON_BIN=/absolute/path/to/python
# FFMPEG_BIN=/absolute/path/to/ffmpeg
# CHORDSCOPE_DATA=/absolute/path/to/local/data
# MOSS_URL=http://127.0.0.1:30000
```

Defaults are frontend 3000, backend 18000, and local data under `data/`. The script rejects occupied ports and does not stop unrelated services. If a previous SSH tunnel occupies 18000, stop that tunnel or choose another `BACKEND_PORT`. Use one launcher instance per project directory to avoid Next.js development lock conflicts.

If startup fails, inspect `logs/backend.log` and `logs/frontend.log`. No credentials, generated audio, logs, virtual environments or installed frontend packages are committed to the repository.
