"""Local service supervisor for Windows, Linux and macOS; requires no GPU."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--package-manager')
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    root = args.root.resolve()
    front = int(os.getenv('FRONTEND_PORT', '3000'))
    back = int(os.getenv('BACKEND_PORT', '18000'))
    if front == back or not all(1 <= port <= 65535 for port in (front, back)):
        parser.error('Frontend and backend need distinct valid ports')
    for port in (front, back):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', port))
            except OSError:
                parser.error(f'Port {port} is in use. Stop the existing service or choose another port.')
    env = os.environ.copy()
    env.setdefault('CHORDSCOPE_DATA', str(root/'data'))
    env.setdefault('ANALYSIS_ENGINE', 'chordformer')
    env.setdefault('CHORDSCOPE_DEVICE', 'cuda' if os.name=='nt' else 'auto')
    env.setdefault('TORCH_HOME', str(root/'cache/torch'))
    env.setdefault('LIGHTWEIGHT_MODEL_DIR', str(root/'model_artifacts/lightweight'))
    if not env.get('FFMPEG_BIN'):
        import imageio_ffmpeg
        env['FFMPEG_BIN'] = imageio_ffmpeg.get_ffmpeg_exe()
    env['API_URL'] = f'http://127.0.0.1:{back}'
    children = []
    logs = root/'logs'
    logs.mkdir(exist_ok=True)
    streams = []
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    def spawn(command, cwd, name):
        stream = (logs/name).open('a', buffering=1)
        streams.append(stream)
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=os.name!='nt')
        children.append(process)
        return process
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def ready(url, process, timeout):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('A service exited during startup; inspect logs/')
            try:
                with client.open(url, timeout=2) as response:
                    if response.status == 200:
                        return
            except OSError:
                pass
            time.sleep(.5)
        raise RuntimeError('Startup timed out; inspect logs/')
    try:
        backend = spawn([sys.executable,'-m','uvicorn','app.main:app','--host','127.0.0.1','--port',str(back),'--workers','1'], root/'backend','backend.log')
        ready(f'http://127.0.0.1:{back}/openapi.json', backend, 45)
        command = [args.package_manager] if args.package_manager else [args.node, str(root/'frontend/node_modules/next/dist/bin/next')]
        if args.package_manager == 'corepack': command.append('pnpm')
        frontend = spawn(command+['dev','--hostname','127.0.0.1','--port',str(front)],root/'frontend','frontend.log')
        ready(f'http://127.0.0.1:{front}', frontend, 300)
        print(f'ChordScope is ready: http://127.0.0.1:{front}\nAPI docs: http://127.0.0.1:{back}/docs\nLogs: {logs}\nInference follows ANALYSIS_ENGINE. Device: {env.get('CHORDSCOPE_DEVICE','auto')}; start MOSS separately when it is selected.\nPress Ctrl+C to stop both services.', flush=True)
        while all(p.poll() is None for p in children): time.sleep(1)
        raise RuntimeError('A service exited; inspect logs/')
    except KeyboardInterrupt:
        print('\nStopping ChordScope...', flush=True)
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        return 1
    finally:
        for process in children:
            try:
                if os.name=='nt':
                    if process.poll() is None: subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                else: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
        deadline = time.monotonic()+8
        for process in children:
            try: process.wait(timeout=max(.1,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    if os.name=='nt': process.kill()
                    else: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                process.wait()
        for stream in streams: stream.close()
    return 0

if __name__ == '__main__': sys.exit(main())
