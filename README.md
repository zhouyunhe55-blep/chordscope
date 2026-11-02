# ChordScope

An English-language chord review workspace for rock and jazz music, built with Next.js, FastAPI, and SQLite. MOSS-Music provides the existing inference adapter; human review works independently of the GPU service.

## Available

- Audio upload and a single-task analysis workflow when MOSS is online.
- Waveform playback and synchronized chord navigation.
- CPU-based chroma evidence for existing recordings.
- Chord label and boundary editing, interval splitting and merging.
- Immutable original predictions, saved revisions, conflict detection, and review status.
- JSON, CSV, and LAB exports for the selected version.

Predictions require review. Successful parsing is not evidence of transcription accuracy. The current inference limit is 30 seconds / 50 MB. Training and full-song transcription are deferred.

See [Workspace guide](docs/USAGE.md), [Development progress](进度.md), and [MOSS deployment](infra/moss/README-MOSS.md). Earlier design documents are retained in Chinese for project history.

Model weights, dataset archives, uploaded audio, caches, and credentials are excluded from the repository. The development API is bound to loopback and is accessed through an SSH tunnel; it is not a public multi-user service.
