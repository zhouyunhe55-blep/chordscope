from pathlib import Path
from .lightweight import worker,ROOT


async def probe():
    try:
        result=await worker(['--check'],60,module='training.chordformer')
        result['artifact_dir']=str(ROOT/'vendor/ChordFormer')
        return result
    except (OSError,ValueError,RuntimeError,TimeoutError) as e:
        return dict(ready=False,reason=str(e))


async def infer(audio,artifact_dir):
    import soundfile as sf
    return await worker(['--audio',str(audio)],max(300,sf.info(audio).duration*5),module='training.chordformer')
