# Full-recording analysis

The local lightweight model now accepts recordings up to **20 minutes / 200 MB** by default. Upload and decoding preserve the full recording. Files longer than the configured maximum are rejected rather than silently truncated. The original 30-second short-clip workflow remains compatible.

## Inference and review

The existing, verified model and FFT feature implementation are unchanged. Features are computed on the full normalized 24 kHz mono recording. Context spans are taken from the global feature sequence; the worker executes batches of 300 frames (30 seconds) and pads only the outer song edges. The model loads once per job. This avoids artificial acoustic/context resets at batch boundaries. Consecutive equal labels are merged globally and the final interval ends at the exact decoded duration. JSON/CSV/LAB exports and revisions retain the full timeline.

Waveform peaks are read in bounded sections. The chroma overview averages into at most 600 display columns across the entire recording (original frame count is reported). This only reduces visualization detail, not inference features or chord time resolution. The chord timeline remains horizontally scrollable. CPU worker and decode deadlines accommodate longer files; the API still processes one analysis at a time without Redis/RQ.

The frontend reads duration/file limits from health, validates file size before upload and keeps all product copy in English. Its upload proxy is configured for 210 MB request bodies (multipart overhead above the 200 MB file limit) and a 330-second upstream deadline. Analysis jobs continue asynchronously and are polled separately.

MOSS still accepts clips up to 30 seconds. A longer MOSS analysis request returns an explicit error and releases the analysis slot; full-song MOSS segmentation has not been implemented. The Mac default remains the CPU lightweight engine.

## Configuration

Optional ignored `.env.local` values: `MAX_AUDIO_SECONDS` (default 1200, supported up to 7200), `MAX_UPLOAD_MB` (default 200). The API and its worker inherit the same limits. Restart services after changing these. If raising file size above 200 MB, also raise `experimental.proxyClientMaxBodySize` in `frontend/next.config.ts` to cover the multipart request, and consider available memory/disk. Current defaults target a local single-user portfolio.

## Verification

Twenty backend regression tests and four CPU serving tests passed. A 65.35-second fixture verifies upload, bounded chroma overview, final export time, over-limit rejection/cleanup and the MOSS guard. Batched versus unbatched inference produces identical chord intervals, including after 30- and 60-second boundaries. These are engineering checks, not accuracy measurements. See `verification/2026-11-09/long-audio/` for the actual full-stack upload result.

A live Next.js-proxy upload of 180.25 seconds / 69,216,044 bytes (~66 MiB) passed on this Mac. The existing CPU model returned continuous coverage through exactly 180.25 seconds; waveform, 600-column chroma overview and all exports succeeded. This exceeds both the old duration and size limits. Synthetic signal timing is not an accuracy or real-song latency benchmark. Local startup now allows five minutes for a first frontend compile to accommodate cold dependency reads.
