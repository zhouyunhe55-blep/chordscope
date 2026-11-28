"""Deterministic, label-preserving effects with explicit timing and provenance."""
import numpy as np
from scipy import signal

CONDITIONS = ('clean', 'overdrive', 'room_noise', 'unseen_hardclip')


def apply(audio, sr, condition, seed=0):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 2 or not len(x) or sr < 8000 or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty [samples, channels] audio')
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition: '+condition)
    rng = np.random.default_rng(seed)
    x = x.copy()
    metadata = dict(condition=condition, seed=int(seed), sample_rate=int(sr),
                    fixed_delay_samples=0, effect_scope='isolated_guitar',
                    tail_truncated=True, samples=len(x))
    rms = max(float(np.sqrt(np.mean(x*x))), 1e-7)
    if condition in ('overdrive', 'unseen_hardclip'):
        drive = 5.0 if condition == 'overdrive' else 12.0
        z = x/rms*0.2*drive
        x = np.tanh(z) if condition == 'overdrive' else np.clip(z, -.6, .6)
        # Causal cabinet-like lowpass, not an inverse distortion or denoiser.
        sos = signal.butter(2, min(4800, sr*.4), fs=sr, output='sos')
        x = signal.sosfilt(sos, x, axis=0)
        metadata.update(drive=drive, cabinet_lowpass_hz=min(4800, sr*.4))
    elif condition == 'room_noise':
        seconds = .55
        t = np.arange(int(sr*seconds))/sr
        ir = rng.standard_normal(len(t))*np.exp(-6.91*t/seconds)*.025
        ir[0] = 1.0
        x = signal.fftconvolve(x, ir[:, None], mode='full', axes=0)[:len(x)]
        noise = rng.standard_normal(x.shape)
        noise *= np.sqrt(np.mean(x*x))/(np.sqrt(np.mean(noise*noise))*10**(10/20))
        x += noise
        metadata.update(synthetic_decay_seconds=seconds, noise_snr_db=10,
                        noise_type='white_noise_proxy_not_real_audience')
    if condition != 'clean':
        x *= rms/max(float(np.sqrt(np.mean(x*x))), 1e-7)
    peak = float(np.max(np.abs(x)))
    if peak > .98:
        x *= .98/peak
    return x.astype(np.float32), metadata
