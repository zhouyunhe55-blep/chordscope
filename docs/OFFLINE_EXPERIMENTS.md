# Offline experiments and later GPU inference

The data pipeline, clip preparation and metric tests run without a GPU. A trained lightweight baseline and CPU serving are now available; see TRAINING.md and MODEL_SERVING.md. These utilities do not establish model accuracy.

From the server application directory, use the `chord-api` Conda environment:

```bash
python -m unittest discover -s evaluation -p 'test_*.py' -v
python evaluation/prepare_clips.py \
  --root /root/autodl-tmp/chordscope/datasets \
  --plan /root/autodl-tmp/chordscope/datasets/manifests/clips.jsonl \
  --output /root/autodl-tmp/chordscope/datasets/processed/pilot \
  --ffmpeg /root/miniconda3/envs/moss-music/bin/ffmpeg --limit 30
python evaluation/run_benchmark.py \
  --manifest /root/autodl-tmp/chordscope/datasets/processed/pilot/clips.jsonl \
  --output /root/autodl-tmp/chordscope/reports/offline-plan
```

The last command is a dry run: it records configuration without contacting the model or fabricating predictions. Clip limits select the first N plan entries; this is an engineering smoke test, not balanced rock/jazz sampling. Existing official split and recording identity remain attached to all clips. Keep derivatives of a work in the same partition.

Clip preparation verifies source hashes, produces mono 24 kHz PCM WAV, checks decoded duration and caches outputs by preprocessing version, source hash and time interval. Cache hits require the current output hash to match its receipt. Output manifests are replaced atomically and only contain the current selected subset. Run only one writer for an output directory at a time.

## Once a GPU is available

Start the existing MOSS service separately and verify its deployed weights revision. Use the same-server filesystem: `audio_data` is a server path, not an uploaded audio blob. Then use a new output directory, set `--model-revision` to the verified revision and add `--execute`. The adapter sends one request at a time, preserves raw responses, uses the current production prompt/parser and records runtime and provenance. Existing predictions with the same run identity are skipped. Transport or parse errors stop execution; uncertain GPU requests are never automatically retried. Confirm the model is idle before retrying after a timeout. Do not run this batch tool at the same time as interactive inference: they share one model without a cross-process scheduler.

The retained Chinese native prompt is an internal compatibility choice; all product UI and the new tools' documentation remain English. Evaluate any prompt-language change independently.

## Reviewed-reference scoring

`score_intervals.py` accepts two JSON objects with `label_space: "chordscope-canonical-v1"` and `chords: [{"start": 0, "end": 1, "label": "C:maj"}]`. The reference must additionally set `review_status: "reviewed"`. Timestamps are relative to the clip. Raw JazzSAMBA `chords.raw.json` files are deliberately not accepted directly: vocabulary mapping and timing review must happen first.

```bash
python evaluation/score_intervals.py --reference reviewed.json \
  --prediction prediction.json --duration 30 --output report.json
```

The metric is **duration-weighted exact-symbol agreement**, not mir_eval triads/sevenths. Enharmonic equivalence and root/quality reductions are not inferred. Unknown reference `X` intervals are excluded and reported; gaps in reference coverage are reported as unannotated, never fabricated as `N`. Missing prediction coverage counts against agreement and is reported separately. `N` is an explicit supported label. Empty scored reference returns null rather than a misleading zero. All timing inputs must be finite, in range, ordered and non-overlapping.

Before formal experiments: review six flagged jazz recordings, annotate RWC rock candidates, verify genre and license provenance, implement/test the intended vocabulary mapping and style/dataset stratification, and freeze independent evaluation splits. The training implementation and initial GPU validation are documented in TRAINING.md; formal held-out evaluation remains pending.
