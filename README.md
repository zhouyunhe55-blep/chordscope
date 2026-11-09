# ChordScope

An English-language chord review workspace for rock and jazz music, built with Next.js, FastAPI, and SQLite. MOSS-Music provides the existing inference adapter; human review works independently of the GPU service.

## Local startup

Run `./start.sh` from the repository root, or double-click `start.command` on macOS. The first run prepares missing dependencies, then starts the frontend at http://127.0.0.1:3000 and the backend at http://127.0.0.1:18000. Press Ctrl+C to stop both services. A GPU is not required for local review; MOSS inference is started separately.

See [Local startup guide](docs/LOCAL_START.md) for prerequisites, ports, environment selection and troubleshooting.

## Available

- Audio upload and a single-task analysis workflow when MOSS is online.
- Waveform playback and synchronized chord navigation.
- CPU-based chroma evidence for existing recordings.
- Chord label and boundary editing, interval splitting and merging.
- Immutable original predictions, saved revisions, conflict detection, and review status.
- JSON, CSV, and LAB exports for the selected version.

Predictions require review. Successful parsing is not evidence of transcription accuracy. Local lightweight inference supports full recordings up to 20 minutes / 200 MB by default. MOSS retains its 30-second clip limit. A lightweight baseline has been trained; independent accuracy evaluation remains pending. See [long-audio behavior](docs/LONG_AUDIO.md).

See [Workspace guide](docs/USAGE.md), [Development progress](进度.md), and [MOSS deployment](infra/moss/README-MOSS.md). Earlier design documents are retained in Chinese for project history.

Model weights, dataset archives, uploaded audio, caches, and credentials are excluded from the repository. The development API is bound to loopback and is accessed through an SSH tunnel; it is not a public multi-user service.

## Dataset and offline experiment tools

The CPU data pipeline is available locally and on the server. See [Data preparation](docs/DATA_PREPARATION.md) for archive extraction, provenance and pilot manifests, and [Offline experiments](docs/OFFLINE_EXPERIMENTS.md) for clip preparation, model integration and scoring.

| Tool | Purpose |
| --- | --- |
| `evaluation/prepare_data.py` | Verify extraction prerequisites, extract archives, record hashes and audio metadata, preserve raw references and official jazz splits |
| `evaluation/plan_clips.py` | Plan review windows while preserving recording identity and split |
| `evaluation/prepare_clips.py` | Decode bounded 24 kHz mono clips with validated cache reuse |
| `evaluation/run_benchmark.py` | Record a dry-run plan, or explicitly send serial requests to a separately running MOSS service |
| `evaluation/score_intervals.py` | Score reviewed canonical intervals using duration-weighted exact-symbol agreement and coverage |

Run the data/offline regression suite from the repository root:

```bash
python -m unittest discover -s evaluation -p 'test_*.py' -v
```

These twelve tests use the Python standard library; actual clip preparation additionally needs `soundfile` and FFmpeg. For the application, use `backend/requirements.txt` and the existing deployment instructions. Server paths in the guides are examples: replace them with your local dataset directory when running on another machine. Keep generated data under the ignored `datasets/` directory.

The current pilot contains 26 jazz recordings and six rock candidates, with 371 review windows. Six jazz recordings require timing review; the rock candidates still need manually reviewed chord references. The raw data is ready for engineering work, but formal evaluation references are not complete. No model accuracy or training result is claimed. Full extraction completed with 1,091 archive members (approximately 19.45 GiB); archives and audio are intentionally not uploaded to GitHub.

Reference preparation now includes [annotation processing](docs/ANNOTATION_PROCESSING.md): conservative label conversion, timing quarantine, clip-relative references and a balanced engineering review selection. Run `python evaluation/process_annotations.py --root /path/to/datasets` after preparing the recording and clip manifests. Raw references are retained; generated outputs do not receive automatic human-review approval.

## Lightweight chord training

[Unified training guide](docs/TRAINING.md) covers RWC-Pop and GuitarSet adapters, JazzSAMBA integration, loss-aware Harte vocabulary conversion, automatic structural checks and quarantine, grouped splits, the shared loader and a resumable root/family MLP baseline. It reuses published labels; no MOSS reannotation is required. Small GPU smoke runs validate engineering behavior, not final recognition quality. The production inference service still uses MOSS until the new baseline has a separately evaluated integration.

[Model serving guide](docs/MODEL_SERVING.md) describes publishing completed best checkpoints, CPU inference on server/Mac, backend engine selection, model provenance and rollback. The lightweight model is integrated as an optional engine; MOSS remains supported.

See [accuracy optimization](docs/OPTIMIZATION.md) for controlled experiments and [product status](docs/PROJECT_STATUS.md) for completed and pending frontend/backend capabilities. New GPU experiments are pending server connectivity; the existing serving artifact is retained.

Mac CPU model setup and latest verification: [MAC_LOCAL_MODEL.md](docs/MAC_LOCAL_MODEL.md).
