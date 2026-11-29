# Technical description

ChordScope combines a pretrained harmony backbone, project-developed trainable adaptations, source separation, joint transcription, and an editable score interface. The [model card](MODEL_CARD.md) identifies the active application models.

## Harmony backbone

FFmpeg produces mono analysis audio and a stereo source for separation. ChordFormer extraction uses 22.05 kHz audio and a 288-bin log-amplitude CQT, with 36 bins per octave and a 512-sample hop. Its native network selects 252 bins and pads them to 256 dimensions.

Four Conformer layers combine convolutional and attention operations. Six output distributions represent root/triad, bass, seventh, ninth, eleventh, and sixth/thirteenth-related structure, with native class counts 73, 13, 4, 4, 3, and 3. Root and triad are represented jointly.

The application averages probabilities from five pretrained checkpoints. To bound attention memory, inference uses 1,200-frame central windows and up to 100 context frames on either side. Central outputs are concatenated before full-recording HMM decoding. The decoder combines candidate chord structures and transition penalties into contiguous intervals. This bounded runtime differs from whole-song attention.

Implementation: `training/chordformer.py`; provenance: `model_artifacts/chordformer/manifest.json`.

## Trainable timbre adaptation

The project implements a ToneAdapter conditioned on 16 CQT statistics: seven band means, seven band standard deviations, and the mean/standard deviation of frame energy. A 16-to-32-to-32 MLP with SiLU activations projects to 512 values, split into 256-dimensional scale and shift vectors:

```text
h_adapted = h * (1 + 0.1 * tanh(scale)) + 0.1 * tanh(shift)
```

The adapter has 18,496 parameters. Its modulation projection is zero-initialized, preserving the initial representation. The conditioning variant freezes the first three Conformer layers and trains the adapter, final layer, and output projection. Separate controls isolate final-layer/head training and adapter-only training. The statistics are recording-condition proxies that can also contain musical-content information.

Implementation: `training/robustness/tone.py`, `tone_train.py`.

## Paired recording supervision

Another trainable variant learns from synchronized DI and microphone views of the same performance. It trains the first two Conformer layers and output projection while freezing the last two layers. Added branches produce a normalized 64-dimensional harmony representation, twelve pitch-class logits, and a boundary score derived from adjacent hidden-state differences.

The objective combines chord classification on both views, pitch-class and boundary supervision, optional paired representation consistency, and clean-recording replay. These terms target recording-condition variation while retaining useful clean-audio behavior. Timbre conditioning and paired supervision are separate evaluated variants.

Implementation: `training/robustness/paired_model.py`, `paired_train.py`.

## Complex chord learning

The complex-chord pipeline defines 21 chord families and renders labeled two-chord arrangements. Training combines synthetic examples, multi-instrument recordings, clean guitar, and paired recordings. Balanced sampling selects a family before choosing a file and frame, giving less frequent structures explicit coverage.

An auxiliary objective supervises extension presence alongside native component classification and pitch-class prediction. Ambiguous synthetic pitch sets supervise only fields shared by compatible interpretations. A separate jazz-feature experiment masks unspecified extension labels and evaluates soft conditioning on predicted roots. That experiment uses NNLS chroma features and is distinct from ChordFormer audio fine-tuning.

Implementation: `training/robustness/complex_train.py`, `complex_data.py`, `jazz_model.py`, `jazz_train.py`. See [training](TRAINING.md) and [evaluation](EVALUATION.md).

## Separation and transcription

Demucs `htdemucs` separates stereo audio; vocals are retained and non-vocal sources are summed as instrumental audio. Five-second windows with 25% overlap are reconstructed into complete tracks. Each track also gets a 24 kHz mono file for independent ChordFormer inference.

SheetSage2 separately transcribes the original mix using timestamp, downbeat/meter, structure, key, chord, and melody prompts. The configuration uses 30-second windows, five-second overlap, two-second lookahead, and BF16. Outputs include ABC, MIDI, melody events, and recording-to-measure timing. A separated track's score resolves to its original recording. Timeline and score retain distinct chord predictions.

Implementation: `training/separate.py`, `lead_sheet.py`, `sheetsage2.py`.

## Rendering and playback

The Next.js/React frontend renders ABC to SVG using abcjs. Custom SVG places guitar shapes beside chord labels using open-shape entries and supported movable templates. Unsupported fingerings remain explicit.

Audio time selects chord intervals and measure ranges. SVG measure classes support highlighting and note-to-measure seeking. Wheel, pointer, touch, and keyboard interaction pause automatic following; approximately five seconds without interaction restores it. Programmatic scrolling is distinguished from manual input.

Implementation: `frontend/app/LeadSheet.tsx`, `inlineGuitar.ts`, `arrangements.ts`, `useScoreFollow.ts`.

## Jobs, editing, and persistence

FastAPI creates asynchronous jobs and executes models in subprocesses. A shared busy slot serializes intensive work in the supported single-worker deployment. Original analysis can hand the slot to separation. SQLite retains asset/analysis/separation metadata; filesystem caches store audio and notation.

Chord edits validate labels and complete interval coverage. Rebuilding uses cached melody/beat data, stages new outputs, and publishes successful artifacts. Editing does not train model parameters. ABC, MIDI, and JSON downloads resolve to the saved edited score. History groups tracks through their parent recording ID.
