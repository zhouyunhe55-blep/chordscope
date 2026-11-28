"""Signal remix and learned-tone frequency adapters; not official Ti-hFT weights."""
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA='complex-remix-learned-tone-frequency-v1'
STEMS=('bass','drums','other','vocals')


def native_db(spectrum):
    """Native global 288-bin amplitude dB, followed by the native 18:270 crop."""
    magnitude=spectrum.abs().clamp_min(1e-5)
    db=20*torch.log10(magnitude)
    db=db-20*torch.log10(magnitude.amax(dim=(-2,-1),keepdim=True))
    return db.clamp_min(-80)[...,18:270]


class SpectralRemixer(nn.Module):
    """Gain actual COMPLEX stems before magnitude, preserving separator residual."""
    def __init__(self):
        super().__init__()
        self.gain=nn.Sequential(nn.Linear(60,48),nn.SiLU(),nn.Linear(48,4))
        nn.init.zeros_(self.gain[-1].weight);nn.init.zeros_(self.gain[-1].bias)

    def weights(self,z):
        # z: [5,T,288]. The original mixture plus four time-aligned stems.
        if z.ndim!=3 or z.shape[0]!=5 or z.shape[-1]!=288:raise ValueError('Expected five complex 288-bin inputs')
        p=z[1:,:,18:270].abs().clamp_min(1e-5)
        db=20*torch.log10(p);db=(db-db.amax())/80
        bands=db.reshape(4,len(db[0]),7,36)
        stats=torch.cat([bands.mean((1,3)),bands.std((1,3),unbiased=False),
                         p.square().mean((1,2)).sqrt()[:,None]],1).flatten()
        return 1+.5*self.gain(stats).tanh()

    def forward(self,z,weights=None):
        weights=self.weights(z) if weights is None else weights
        remixed=z[0]+((weights-1)[:,None,None]*z[1:]).sum(0)
        return native_db(remixed),weights


class LearnedToneEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,16,5,stride=2,padding=2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1),nn.GroupNorm(8,64),nn.SiLU())
        self.projection=nn.Linear(128,64)

    def forward(self,mel):
        if mel.ndim!=3 or mel.shape[1]!=128:raise ValueError('Expected [batch,128,time] log-mel')
        x=self.features(mel[:,None]/80)
        x=torch.cat([x.mean((2,3)),x.std((2,3),unbiased=False)],-1)
        return F.normalize(self.projection(x),dim=-1)


def contrastive_tone_loss(embeddings,presets,contents,temperature=.15):
    """Same preset / DIFFERENT performance is positive; different preset negative."""
    logits=embeddings@embeddings.T/temperature
    diagonal=torch.eye(len(embeddings),device=embeddings.device,dtype=torch.bool)
    positive=(presets[:,None]==presets[None,:])&(contents[:,None]!=contents[None,:])&~diagonal
    if not positive.any(1).all():raise ValueError('Every tone anchor needs a different-content positive')
    log_probs=logits-logits.masked_fill(diagonal,-torch.inf).logsumexp(1,keepdim=True)
    return -((log_probs.masked_fill(~positive,0)).sum(1)/positive.sum(1)).mean()


class ToneFrequencyAdapter(nn.Module):
    """Learned-tone queries attend to spectral tokens before a frozen recognizer.

    Inspired by Ti-hFT frequency conditioning; outputs chords through ChordFormer,
    NOT a reproduction of its hierarchical onset/frame/offset transcription model.
    """
    def __init__(self,conditioned=True):
        super().__init__();self.conditioned=conditioned
        self.input=nn.Linear(6,32)
        self.position=nn.Parameter(torch.randn(42,32)*.02)
        self.tone=nn.Linear(64,32)
        self.cross=nn.MultiheadAttention(32,4,dropout=0.,batch_first=True)
        self.frequency=nn.TransformerEncoderLayer(32,4,96,dropout=0.,batch_first=True)
        self.output=nn.Linear(32,6)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,cqt,embedding):
        if cqt.ndim!=2 or cqt.shape[-1]!=252:raise ValueError('Expected native [time,252] CQT')
        tokens=self.input(cqt.reshape(len(cqt),42,6)/80)+self.position[None]
        tone=self.tone(embedding) if self.conditioned else self.tone(torch.zeros_like(embedding))
        queries=self.position[None]+tone.reshape(1,1,32)
        queries=queries.expand(len(cqt),-1,-1)
        conditioned,_=self.cross(queries,tokens,tokens,need_weights=False)
        output=self.frequency(tokens+conditioned)
        delta=3*self.output(output).tanh().reshape(-1,252)
        return cqt+delta
