# Model card

## Active application models

| Task | Model | Configuration |
| --- | --- | --- |
| Original and per-track chords | ChordFormer | Five checkpoints, probability averaging, bounded attention, full-vocabulary HMM |
| Vocal/instrumental separation | Demucs htdemucs | Stereo input, five-second windows, 25% overlap |
| Lead-sheet transcription | SheetSage2 with MERT base | 30-second windows, five-second overlap, two-second lookahead, joint prompts |

The Windows launcher defaults to ChordFormer. Style tags do not select specialized weights. Research checkpoints are not loaded automatically. The optional lightweight CPU model supports root/family analysis through the shell launcher; MOSS remains an explicitly configured external adapter.

## Provenance

ChordFormer source is pinned to `77bec5136503c406e34f223f2c9b013f24c80862`; checkpoint source is pinned to `3da11c078c802b3f5a2ff0f6f8ec184a41537844`. Five checkpoint hashes and the compatibility patch are recorded in the [ChordFormer manifest](../model_artifacts/chordformer/manifest.json).

SheetSage2 is pinned to `b83c3d79a6d98bcffaf8f9ed112c90aa887887bc`; MERT is pinned to `d8ba1c745e733b3908ce6ad16ebeb17ac7600a42`. Setup records file hashes in the local `cache/sheetsage2/manifest.json`; the adapter verifies them before loading. The local environment and window configuration differ from the upstream paper protocol.

## Project-developed models

Model development includes a timbre-conditioning adapter, paired-recording supervision with pitch/boundary auxiliaries, and complex-chord balanced learning. An independent jazz-feature model investigates partial labels and root conditioning. Their structures, training entry points, and retained measurements are documented in the [technical description](TECHNICAL_DESCRIPTION.md), [training guide](TRAINING.md), and [evaluation summary](EVALUATION.md).

These trained research variants are recorded separately from the default five-checkpoint ensemble.

## Outputs and scope

ChordFormer returns contiguous intervals and checkpoint identity. Its structural heads and candidate vocabulary constrain representable labels. SheetSage2 returns model-transcribed melody, rhythm, chords, and measure timing. Fingerings are suggested shapes derived from labels.

A vocal-only recording may not contain enough harmonic evidence for a complete chord. Instrumental separation combines non-vocal sources and does not isolate guitar. There is no single verified accuracy percentage for arbitrary user recordings or live audio; the [evaluation summary](EVALUATION.md) defines the measured scope.

## Assets

Third-party weights remain in ignored `vendor/` and `cache/` directories and are retrieved by pinned setup scripts. The supported CPU artifact and integrity metadata are retained under `model_artifacts/`. SheetSage2 weights are identified as CC BY-NC 4.0 by the local adapter. Each model and dataset retains its upstream terms.
