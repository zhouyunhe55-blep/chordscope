"""Protect signal-phase remix, native initialization and tone pairing semantics."""
import librosa
import numpy as np
import pytest
import torch
from training.robustness.next_models import (native_db,SpectralRemixer,LearnedToneEncoder,
    ToneFrequencyAdapter,contrastive_tone_loss)


def test_complex_remix_keeps_phase_before_magnitude():
    z=torch.zeros(5,3,288,dtype=torch.complex64);z[0]=1
    z[1,:,30]=1j;z[2,:,30]=-1j
    db,_=SpectralRemixer()(z,torch.tensor([1.5,.5,1.,1.]))
    assert db[0,12]==pytest.approx(0,abs=1e-5)
    assert db[0,20]==pytest.approx(-3.0103,abs=1e-4)


def test_initial_remix_matches_librosa_native_reference_and_has_gain_gradient():
    torch.manual_seed(1);z=torch.complex(torch.randn(5,7,288),torch.randn(5,7,288))
    model=SpectralRemixer();db,w=model(z)
    expected=librosa.amplitude_to_db(np.abs(z[0].numpy()),ref=np.max)[:,18:270]
    np.testing.assert_allclose(db.detach().numpy(),expected,atol=2e-5)
    assert torch.equal(w,torch.ones(4))
    db.square().mean().backward()
    assert model.gain[-1].weight.grad.abs().sum()>0


def test_new_frequency_conditioning_starts_as_exact_identity():
    for conditioned in [True,False]:
        model=ToneFrequencyAdapter(conditioned).eval();x=torch.randn(7,252)
        assert torch.equal(model(x,torch.randn(64)),x)


def test_contrastive_requires_different_content_not_identical_recording():
    x=torch.nn.functional.normalize(torch.randn(4,64),dim=-1)
    p=torch.tensor([0,0,1,1]);c=torch.tensor([1,2,1,2])
    assert torch.isfinite(contrastive_tone_loss(x,p,c))
    with pytest.raises(ValueError,match='different-content'):
        contrastive_tone_loss(x,p,torch.ones(4,dtype=torch.long))


def test_tone_encoder_returns_finite_normalized_real_learned_features():
    model=LearnedToneEncoder()
    result=model(torch.randn(2,128,128)*20)
    assert result.shape==(2,64)
    torch.testing.assert_close(result.norm(dim=-1),torch.ones(2))


def test_mp3_timeline_uses_actual_decoded_samples(tmp_path):
    import subprocess
    import imageio_ffmpeg
    import soundfile as sf
    from training.robustness.next_predict import decoded_audio
    original=tmp_path/'original.wav';mp3=tmp_path/'encoded.mp3'
    sample_rate=44100
    sf.write(original,np.sin(2*np.pi*440*np.arange(sample_rate)/sample_rate).astype(np.float32)*.1,sample_rate)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(original),
                    '-codec:a','libmp3lame',str(mp3)],check=True)
    x,sr,duration=decoded_audio(mp3)
    assert duration==pytest.approx(1.,abs=1/sample_rate)
    assert len(x)==sr
