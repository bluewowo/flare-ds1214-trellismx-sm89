"""Download only pinned inputs. No credentials are required by the runner."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TRELLIS = 'local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE'
OFFICIAL = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
WARMIND = 'jcartu/WARMIND-1214-Steering-Sidecar'
REV = '5f0776ccd27039f81789e1ef899389462a1f0000'
SIDE = 'warmind-1214-steering.safetensors'
SIDE_SHA = 'eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f'
BASIS = 'https://raw.githubusercontent.com/karminski/deepseek-v4.1-flash-1214-issue-pov/6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2/results/fix/subspace_L15_1214.pt'
PT_SHA = '7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297'
RAW_SHA = '1e93d5b935237beac4d1f76a0988bea49001c67ddfe8f1435ef245006907d8f8'


def verify(path, digest):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
            raise ValueError(f'SHA-256 mismatch: {path}')


def check_inputs(download, full):
    for label, repo, var in [('manifest', TRELLIS, 'SRC'), ('official', OFFICIAL, 'BASE')]:
        meta = json.loads((ROOT/(label+'.json')).read_text())
        dest = Path(os.environ[var])
        files = meta['siblings']
        if download:
            from huggingface_hub import snapshot_download
            snapshot_download(repo, revision=meta['sha'], local_dir=dest, max_workers=3,
                              allow_patterns=[i['rfilename'] for i in files])
        for item in files:
            p = dest/item['rfilename']
            if p.stat().st_size != item['size']:
                raise ValueError(f'bad file length: {p}')
            if 'lfs' not in item:
                blob = b'blob '+str(item['size']).encode()+b'\0'+p.read_bytes()
                if hashlib.sha1(blob).hexdigest() != item['blobId']:
                    raise ValueError(f'Git blob mismatch: {p}')
            elif full or p.stat().st_size < 32 << 20:
                verify(p, item['lfs']['sha256'])
        print(repo, meta['sha'], len(files), 'inputs OK', flush=True)


def attachments(folder, download):
    folder.mkdir(exist_ok=True)
    if os.environ.get('DS_DUO') == '1':
        dest = folder/SIDE
        if download and os.environ.get('DS_SIDECAR'):
            src = Path(os.environ['DS_SIDECAR']).expanduser().resolve(strict=True)
            verify(src, SIDE_SHA)
            if src != dest.resolve():
                shutil.copyfile(src, dest)
        elif download and not dest.exists():
            from huggingface_hub import hf_hub_download
            try:
                hf_hub_download(WARMIND, SIDE, revision=REV, local_dir=folder)
            except Exception as exc:
                raise SystemExit('Sidecar unavailable. Set DS_SIDECAR to a licensed local file or use DS_DUO=0.') from exc
        verify(dest, SIDE_SHA)
        print('WARMIND SHA-256 OK')
    raw = folder/'l15.f32'
    if download and not raw.exists():
        import torch
        path = folder/'subspace_L15_1214.pt'
        if not path.exists():
            part = path.with_suffix('.part')
            subprocess.run(['curl', '-fsSL', '--retry', '5', BASIS, '-o', str(part)], check=True)
            verify(part, PT_SHA)
            part.replace(path)
        verify(path, PT_SHA)
        data = torch.load(path, weights_only=True, map_location='cpu')
        b = data['basis'].contiguous()
        if (int(data['layer']) != 15 or b.dtype != torch.float32 or b.shape != (2, 20480)
                or not torch.allclose(b @ b.T, torch.eye(2), atol=2e-6, rtol=0)):
            raise ValueError('unexpected layer, shape or basis')
        part = raw.with_suffix('.tmp')
        part.write_bytes(b.numpy().astype('<f4').tobytes())
        verify(part, RAW_SHA)
        part.replace(raw)
    verify(raw, RAW_SHA)
    print('L15 SHA-256 OK')


if __name__ == '__main__':
    action = sys.argv[1]
    attachments(Path(os.environ['ARENA'])/'run27', action in ('download', 'assets'))
    if action in ('download', 'check', 'verify'):
        check_inputs(action == 'download', action == 'verify')
