# User guide

ChordScope provides audio analysis, track listening, lead-sheet generation, correction, and export in one local workspace.

## Upload and analyze

Choose an audio file and select Rock, Jazz, Mixed, or Other. Style tags organize recordings; they do not switch model weights. Default limits are 20 minutes and 200 MB.

Keep **Separate vocal & instrumental tracks** checked to analyze the original recording, separate it, and analyze both tracks. Click **Analyze & separate**. Clear the option when only original analysis is needed.

The current chord and waveform update during playback. Each separated track supports listening, WAV download, and **Review / edit this track**. Five-second separation compute windows are reconstructed into full-duration output.

## Generate and explore a score

Choose **Lead sheet + guitar diagrams**, then **Generate lead sheet**. Transcription is cached. Select vocal melody or combined vocal/instrumental melodies. Instrumental introductions may contain rests in the vocal-only view.

Chord names and suggested guitar shapes appear together. **Guitar chord diagrams** provides a separate diagram view. Missing fingerings are explicit.

Click a selectable note to seek to its measure, use **Go to bar**, or select **First melody**. **Follow playback** keeps the active measure visible. Manual scrolling takes priority; following resumes after approximately five seconds without interaction. Disable following to browse freely.

The timeline uses ChordFormer predictions. The score and its diagrams use SheetSage2's joint transcription, so the outputs can differ. A separated track's lead sheet resolves to the original recording's shared score.

## Edit and export

Click **Edit chords** to change labels and start/end times. Keep intervals ordered and continuous across the recording. The backend checks labels and coverage. Saving rebuilds notation and downloads without rerunning audio transcription.

The single **Export** area provides ABC, MIDI, and JSON. Downloads use the saved edited score when present.

## Recent recordings

Open **Recent recordings** to browse history. Original, Vocal, and Instrumental analyses are grouped by upload. Separate uploads remain distinct even with identical filenames. Select a track to reopen it.
