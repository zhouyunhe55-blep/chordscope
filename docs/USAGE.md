# ChordScope workspace guide

ChordScope is an English-language workspace for inspecting chord changes in rock and jazz recordings.

## Offline review

GPU inference is optional for reviewing existing analyses. Start the CPU API and frontend; the header reports **Model offline · Review available** when MOSS is unavailable. New inference is disabled in the interface. No training job or GPU service is started by the review workflow.

1. Select an existing analysis from **Recent analyses**.
2. Play the recording or click a chord to seek to its start.
3. Expand **Pitch-class evidence · Chroma** to inspect 12 pitch-class energy bands. This FFT-based view is an acoustic reference and does not establish chord ground truth.
4. Choose **Edit chords** to change labels and interval boundaries. **Split** divides an interval at its midpoint; **Merge next** keeps the left label.
5. Keep intervals continuous, ordered, and within the recording duration. Accepted labels include `C:maj`, `C5`, `Dm7b5`, `G7b9`, `C/E`, `N` (no chord), and `X` (unknown). Unsupported input is rejected with a visible error.
6. Select **I have reviewed these intervals** only after checking the recording. Save a new revision to preserve the changes.
7. Use **Version** to switch between the original prediction and saved revisions. Exports use the selected version, with JSON retaining provenance and review state.

Original predictions are immutable. Saving from a stale version returns a conflict; select the latest revision and reapply your changes. User review is recorded explicitly and is not a claim of measured accuracy.

## Development

Backend: Python 3.12 in the `chord-api` Conda environment, FastAPI, SQLite, and NumPy. Only one API process is supported. MOSS remains isolated in its own environment.

```bash
cd backend
python -m pip install -r requirements.txt
export CHORDSCOPE_DATA=/absolute/path/to/data
export FFMPEG_BIN=/absolute/path/to/ffmpeg
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

For local development against the remote CPU API:

```bash
ssh -N -L 18000:127.0.0.1:8000 -p 19222 root@connect.nmb1.seetacloud.com
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

The frontend proxies `/api` to `http://127.0.0.1:18000` by default. Set `API_URL` before starting it to use a different API origin.

## Verification

```bash
cd backend
python -m pytest -q
cd ../frontend
pnpm build
```

Tests cover label parsing, malformed intervals, uploads, playback ranges, mocked inference, revision conflicts, original prediction preservation, selected-version exports, and CPU chroma. They do not assess transcription accuracy. Browser checks cover English text, offline review, saving a revision, switching back to the original, and responsive layouts.

## Status

Training is deferred until GPU access is available and the datasets are downloaded, verified, and aligned. No MOSS weights have been updated. Chroma is computed on CPU; it is not a trained model. Dataset downloads run separately and are unaffected by review development.

Progress is maintained in `进度.md`. Earlier Chinese design and deployment documents remain as historical records; current product UI and this guide are in English. The internal MOSS prompt remains at the previously verified configuration pending a separate inference regression check.
