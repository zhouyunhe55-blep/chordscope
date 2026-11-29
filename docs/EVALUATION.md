# Evaluation summary

This page consolidates retained model measurements and current product verification. The Windows application's default ChordFormer ensemble, audio fine-tuning variants, and independent jazz-feature models have distinct identities and evaluation scopes.

## Metrics

Root agreement checks the root/no-chord target. Complete structural matching requires the native triad, bass, and extension fields to agree simultaneously. Extension-type recall evaluates only the relevant explicitly labeled subset. Duration weighting, eligible reference time, label representation, and source split must accompany each score.

These metrics are not interchangeable. A measured result on guitar recordings is not an overall accuracy estimate for arbitrary songs or a claim that every complex chord can be represented.

## Retained model comparisons

| Experiment | Evaluation scope | Retained result |
| --- | --- | --- |
| Larger timbre study | 59 GuitarSet test performances, 112 clips, approximately 33.9 minutes per condition; single-fold baseline | Clean complete structure: 44.22% baseline, 46.05% conditioned variant; soft distortion: 39.76% and 40.53%; three-seed variant means |
| Paired supervision | Held-out Guitar-TECHS player/setup; stable labeled regions, four views; single-fold baseline | Four-view macro-average complete structure: approximately 31.83% baseline and 45.96% supervised-pair variant; three-seed variant mean |
| Complex-chord learning | Representable complex subset of retained GuitarSet test clips, approximately 643.06 seconds; single-fold baseline | Complete structure: 34.59% baseline and 37.89% family-balanced variant; three-seed mean. Same-base-triad simplification: 23.50% and 19.38% |
| Jazz feature study | Twenty held-out JAAH recordings; independent feature model | Predicted-root-conditioned extension recall: seventh 79.50%, ninth 14.45%, eleventh 4.32%, sixth/thirteenth-related 46.20%; each on its explicitly labeled subset |

The retained source records are [larger timbre results](../model_artifacts/large-timbre-v1/), [paired results](../model_artifacts/paired-harmony-v3/), [complex-chord results](../model_artifacts/complex-training-v1/), and [jazz-feature results](../model_artifacts/jazz-adaptation-v1/). They preserve protocols, seed summaries, hashes, and detailed denominators.

The comparisons above use their stated baselines, not a direct replacement test against the website's five-checkpoint ensemble. Historical live-clip comparisons used weak chart-constrained references rather than independent event-by-event human annotations; they do not establish live recognition accuracy. Default application weights remain as identified in the [model card](MODEL_CARD.md).

## Product verification

The product walkthrough exercises real audio upload, separation, per-track listening, lead-sheet generation, view changes, measure seeking, playback controls, chord editing, MIDI download, and grouped history. Automatic analysis and notation are editable predictions.

For reproducible local checks:

```powershell
.\.venv\python.exe scripts/verify-model-artifacts.py
.\.venv\python.exe -m training.chordformer --check
$env:PYTHONPATH = 'backend'
.\.venv\python.exe -m pytest backend/tests -q
.\.venv\python.exe -m unittest discover -s tests -p 'test_serving.py' -v
Push-Location frontend
pnpm exec tsc --noEmit
Pop-Location
```

Checksum verification checks retained CPU artifact integrity. ChordFormer checking validates its local runtime/checkpoints. API, serving, and frontend checks establish software behavior, not transcription accuracy. Full audio/model checks require the installed models and suitable local hardware.
