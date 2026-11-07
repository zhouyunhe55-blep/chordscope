# CPU dataset preparation

No GPU, model inference or training is required. Run from the application directory using the `chord-api` Conda environment (soundfile is required).

```bash
python evaluation/prepare_data.py --root /root/autodl-tmp/chordscope/datasets --full
python evaluation/plan_clips.py --manifest /root/autodl-tmp/chordscope/datasets/manifests/recordings.jsonl --output /root/autodl-tmp/chordscope/datasets/manifests/clips.jsonl
python -m unittest discover -s evaluation -p 'test_data_pipeline.py' -v
```

Omit `--full` to extract only catalog files, JazzSAMBA preferred mixtures and annotations, and the six RWC-G pilot recordings. Full mode extracts both archives, including stems, alternate takes and all RWC recordings. It still restricts the pilot manifest to 26 jazz preferred recordings and six rock candidates. Other extracted material is reserved for later study, not automatically included in the pilot.

Extraction requires a verified download status, checks available disk space with a 1 GiB reserve, rejects absolute/traversal paths and symlink destinations, reads each selected member fully to validate ZIP CRC, and records SHA-256 hashes. Repeated runs reuse extracted files only when receipt hashes match. Original ZIP files are retained. Use one preparation process at a time.

Outputs under `datasets/`:

- `prepared/`: extracted source files and `extraction.json` hash receipt.
- `prepared/sync/songs/*/preferred/annotations/chords.raw.json`: lossless raw chord symbols and source CSV fields; not a normalized chord vocabulary.
- `manifests/recordings.jsonl`: audio metadata, SHA-256, work and recording identities, source paths, annotation provenance, review state and original split.
- `manifests/summary.json`: counts, official jazz splits and timing review list.
- `manifests/clips.jsonl`: non-overlapping windows of up to 30 seconds; final tails shorter than five seconds are omitted. Plans reference original audio without duplicating it.

JazzSAMBA timing anomalies are recorded, not silently repaired or dropped. Any affected recording has zero declared scored seconds until reviewed; annotation gaps are never inferred as no-chord. The initial six affected songs are Bernie's Tune, Chega de Saudade, Love, Misty, On Green Dolphin Street and Samba de Orfeu. Chart-aligned references should not be described as literal performed-note ground truth.

Keep official jazz train/val/test membership and the work identity for all future derivatives. Alternate recordings of the same work must remain in the same partition. RWC G007–G012 are pilot rock candidates; verify the source genre catalog and create reviewed chord references before formal scoring. They currently have no chord annotation and use `pilot_unassigned`.

All clip plans start with `eligible_for_formal_evaluation=false`. Human annotation review, licensing/provenance completion, chord vocabulary conversion and an independent evaluation protocol are still required. These utilities do not establish recognition accuracy, train a model or produce final paper results. Consult original LICENSE, README and Zenodo metadata before redistributing audio.
