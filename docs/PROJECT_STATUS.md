# Product status — 2026-11-09

The current product is an English, single-user music review workspace. The core flow is implemented and tested; the complete final product and research evaluation are not finished.

| Capability | Current state |
| --- | --- |
| One-command local frontend/backend startup | Available |
| Upload, decode and validation | Available; lightweight: 20 minutes / 200 MB |
| Trained lightweight model inference | Available on CPU; root/no-chord and 15 families |
| MOSS backend adapter | Preserved; real GPU service testing remains pending |
| Playback, waveform, chroma and chord timeline | Available |
| Interval/label editing, immutable originals and revisions | Available |
| JSON/CSV/LAB selected-version export | Available |
| Backend engine selection and model provenance | Available |
| Bundled CPU weights and four training checkpoints | Included in Git under model_artifacts; hashes verified |
| VexFlow staff notation | Postponed at user request; not implemented |
| Frontend engine selector and model comparison | Not implemented; uses configured default |
| Full-song lightweight analysis | Available; global features/context, bounded inference batches, continuous merged intervals. MOSS: 30-second clips only |
| Dataset reference import/from-scratch annotation UI | Not implemented |
| Training monitoring/report dashboard | Not implemented; reports are files |
| Independent held-out accuracy evaluation | Pending |
| Full jazz extensions, bass and inversions from lightweight model | Not predicted by the current heads |

Current development focus is data/training quality and controlled comparisons. GPU optimization runs are waiting for a GPU; the server is accessible in CPU-only mode. Existing published labels are reused; MOSS reannotation is not required. See OPTIMIZATION.md for experiments and MODEL_SERVING.md for serving/review behavior.
