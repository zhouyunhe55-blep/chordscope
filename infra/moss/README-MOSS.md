# Optional MOSS adapter

This directory contains the optional external MOSS-Music service tooling. The current Windows product defaults to ChordFormer, Demucs, and SheetSage2; MOSS is activated only through explicit configuration.

The scripts support pinned upstream model download, runtime preparation, service start/stop, and verification. Their environment is separate from the local application runtime. Runtime reports retain model/environment provenance for this adapter.

Configure a separately running service through `ANALYSIS_ENGINE=moss` and `MOSS_URL`. The API's MOSS path accepts at most thirty seconds of audio. The service must be able to read the supplied audio path; forwarding an API port does not transfer source files.

Use `scripts/runtime-env.sh` to inspect service paths and `scripts/service-control.sh` for the supplied service controls. Installation and model verification entry points are `scripts/setup-moss.sh`, `scripts/download-model.py`, and `scripts/verify-model.py`. These target the optional service environment and are not required by the [Windows application setup](../../docs/WINDOWS_LOCAL.md).

Upstream project: [MOSS-Music](https://github.com/OpenMOSS/MOSS-Music). Downloaded upstream weights retain their own terms and are not included in this directory.
