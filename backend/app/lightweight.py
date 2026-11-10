"""Async bridge to an isolated CPU worker; API environment need not contain Torch."""
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
_cache={}


def settings():
    directory=os.getenv('LIGHTWEIGHT_MODEL_DIR')
    return (Path(directory).resolve() if directory else None,(os.getenv('LIGHTWEIGHT_PYTHON') or sys.executable))


async def worker(arguments,timeout,module="training.predict"):
    _,python=settings()
    env=os.environ.copy();env['OMP_NUM_THREADS']='2'
    process=await asyncio.create_subprocess_exec(python,'-m',module,*arguments,cwd=ROOT,env=env,
                                                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,start_new_session=os.name!='nt')
    try:
        stdout,stderr=await asyncio.wait_for(process.communicate(),timeout)
        if process.returncode:raise RuntimeError('lightweight_worker_failed: '+stderr.decode(errors='replace')[-250:])
        return json.loads(stdout)
    except BaseException:
        if process.returncode is None:
            try:
                if os.name=='nt':process.kill()
                else:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            await process.wait()
        raise


async def probe():
    directory,python=settings()
    if directory is None:return dict(ready=False,reason='not_configured')
    try:
        manifest=directory/'manifest.json'
        key=(str(directory),python,manifest.stat().st_mtime_ns,(ROOT/'training/predict.py').stat().st_mtime_ns)
        cached=_cache.get(key)
        if cached and time.monotonic()-cached[0]<60:return cached[1]
        result=await worker(['--artifact',str(directory),'--check'],30)
        result['artifact_dir']=str(directory)
        _cache.clear();_cache[key]=(time.monotonic(),result)
        return result
    except (OSError,ValueError,RuntimeError,TimeoutError):return dict(ready=False,reason='artifact_or_runtime_unavailable')


async def infer(audio,artifact_dir):
    import soundfile as sf
    duration=sf.info(str(audio)).duration
    return await worker(['--artifact',artifact_dir,'--audio',str(audio)],max(90,min(900,60+duration/2)))
