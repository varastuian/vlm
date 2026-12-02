"""Resume the pinned public checkpoint with validated HTTP ranges when hf stalls."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parents[2]
URL = 'https://huggingface.co/chendelong/RemoteCLIP/resolve/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38/RemoteCLIP-ViT-L-14.pt'
SIZE = 1710613765
CHUNK = 8 * 1024 * 1024
SHA256 = 'fcc2a7e21e171f4ffcb7a9c0206b8b74ac0c9eb83c67b576958b7a4ed6c8cecb'


def main():
    folder = ROOT / 'data/models/remoteclip/ranges_l14'
    target = folder.parent / 'RemoteCLIP-ViT-L-14.pt'
    if target.is_file() and target.stat().st_size == SIZE:
        with target.open('rb') as model:
            if hashlib.file_digest(model, 'sha256').hexdigest() == SHA256:
                print('Verified existing:', target, SHA256, flush=True)
                return
    folder.mkdir(parents=True, exist_ok=True)
    def fetch(start):
        end = min(SIZE, start + CHUNK) - 1
        path = folder / str(start)
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(5):
            try:
                response = requests.get(URL + f'?range_start={start}&attempt={attempt}', headers={'Range': f'bytes={start}-{end}'}, timeout=(15, 90))
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}' or len(response.content) != end - start + 1:
                    raise ValueError('Incorrect HTTP range response')
                path.write_bytes(response.content)
                return path
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)
    starts = list(range(0, SIZE, CHUNK))
    with ThreadPoolExecutor(max_workers=24) as pool:
        for i, future in enumerate(as_completed([pool.submit(fetch, start) for start in starts]), 1):
            future.result()
            if i % 10 == 0 or i == len(starts):
                print(f'{i}/{len(starts)} chunks downloaded', flush=True)
    temp = target.with_suffix('.verified-download')
    h = hashlib.sha256()
    with temp.open('wb') as f:
        for start in starts:
            content = (folder / str(start)).read_bytes()
            h.update(content); f.write(content)
    if h.hexdigest() != SHA256:
        raise ValueError('SHA256 verification failed')
    temp.replace(target)
    print('Verified:', target, SHA256, flush=True)


if __name__ == '__main__':
    main()
