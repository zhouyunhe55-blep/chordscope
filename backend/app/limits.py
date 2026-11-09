"""Shared limits for uploads and portable CPU inference."""
import math
import os

MAX_AUDIO_SECONDS=float(os.getenv('MAX_AUDIO_SECONDS','1200'))
MAX_UPLOAD_MB=int(os.getenv('MAX_UPLOAD_MB','200'))
if not math.isfinite(MAX_AUDIO_SECONDS) or not 0<MAX_AUDIO_SECONDS<=7200:
    raise ValueError('MAX_AUDIO_SECONDS must be between 0 and 7200')
if not 0<MAX_UPLOAD_MB<=1024:
    raise ValueError('MAX_UPLOAD_MB must be between 1 and 1024')
