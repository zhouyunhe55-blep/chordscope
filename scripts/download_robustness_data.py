"""Download the official CC BY 4.0 GuitarSet subset archives with MD5 checks."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

FILES = {'annotation.zip': (39132574, 'b39b78e63d3446f2e54ddb7a54df9b10'),
         'audio_mono-pickup_mix.zip': (683145360, 'aecce79f425a44e2055e46f680e10f6a')}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, default=Path('datasets/robustness/guitarset'))
    parser.add_argument('--proxy')
    parser.add_argument('--include-microphone', action='store_true',
                        help='Also fetch the paired real microphone recording domain')
    args = parser.parse_args()
    if args.include_microphone:
        FILES['audio_mono-mic.zip'] = (656927981, '275966d6610ac34999b58426beb119c3')
    args.output.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(
        {'https': args.proxy} if args.proxy else None))
    for name, (size, expected) in FILES.items():
        path = args.output/name
        if not path.exists() or hashlib.file_digest(path.open('rb'), 'md5').hexdigest() != expected:
            temporary = path.with_suffix('.partial')
            with opener.open('https://zenodo.org/api/records/3371780/files/'+name+'/content', timeout=180) as response, temporary.open('wb') as out:
                downloaded = 0
                while block := response.read(4*1024**2):
                    out.write(block)
                    downloaded += len(block)
                    if downloaded//(32*1024**2) != (downloaded-len(block))//(32*1024**2):
                        print(name, round(downloaded/size*100), '%', flush=True)
            if temporary.stat().st_size != size or hashlib.file_digest(temporary.open('rb'), 'md5').hexdigest() != expected:
                raise ValueError('Download checksum mismatch: '+name)
            temporary.replace(path)
        destination = args.output/'original'
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                target = (destination/item.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Unsafe ZIP member')
                if target.is_symlink():
                    raise ValueError('Symlink ZIP destination')
                if not item.is_dir() and item.filename.endswith(('.jams', '_mix.wav', '_mic.wav')):
                    if not target.exists() or target.stat().st_size != item.file_size:
                        archive.extract(item, destination)
        print('Verified and extracted', name, flush=True)
    (args.output/'provenance.json').write_text(json.dumps({
        'source': 'https://zenodo.org/records/3371780', 'license': 'CC BY 4.0',
        'citation': 'Xi et al., GuitarSet: A Dataset for Guitar Transcription, ISMIR 2018',
        'files': {name: {'bytes': size, 'md5': md5} for name, (size, md5) in FILES.items()}
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
