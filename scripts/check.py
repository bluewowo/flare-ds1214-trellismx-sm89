"""Offline structural checks first, then an isolated GPU capability check."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import torch
from safetensors import safe_open
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from hyperflare_recipes.recipes.deepseek41.engram_spans import load_index

root = Path(os.environ['ARENA'])
clean = root/'clean'
if len(inspect_indexed_checkpoint(clean).tensors) != 3921:
    raise ValueError('invalid carrier')
for n in range(40):
    for r in range(2):
        if not (clean/'trellismx_tp2'/f'layer-{n:03d}-rank-{r}.safetensors').is_file():
            raise ValueError(('missing source', n, r))
planes = load_index(clean, SimpleNamespace(layer_ids=(1, 14), num_embeddings=(384006168, 384016682)))
if len(planes) != 4:
    raise ValueError('missing Engram table')
print('Engram spans', sum(len(p.pieces) for p in planes.values()), 'bytes', sum(p.nbytes for p in planes.values()))
for layer in range(3):
    for rank in range(4):
        with safe_open(root/'dspark10b1'/f'l{layer}r{rank}.safetensors', 'pt') as f:
            if f.metadata() != dict(rank=str(rank), layer=str(layer), bits='1'):
                raise ValueError(('draft metadata', layer, rank))
            for key in ('w1','w2','w3'):
                if f.get_slice(key).get_shape() != [128,46080,2] or f.get_slice(key+'s').get_shape() != [128,46080]:
                    raise ValueError(('draft shape', layer, rank))
for name in ('d1984', 'lookup10', 'sF4-8-8-2.z09', 'groupmma8.z09', 'groupduoq4.z09',
             'grouppair8u4w8.z09', 'group15r16u4.z09', 'group17a21q56.z09',
             'v1982230112a24.z09','v1982k020a24.z09'):
    if not (root/'src'/f'{name}.cubin').stat().st_size:
        raise ValueError(name)
paths = {}
for key in ('hub_cache', 'core_cache', 'kernel_cache', 'export_staging'):
    d = root/'cache'/key
    d.mkdir(exist_ok=True, parents=True)
    paths[key] = str(d)
(root/'prepare.toml').write_text('[memory]\nreserve = "0"\n[paths]\n'+
    ''.join(f'{k} = {json.dumps(v)}\n' for k,v in paths.items())+
    '[server]\nhost = "127.0.0.1"\nport = 8099\n[preparation]\ncompile_workers = 16\n')
if os.environ.get('DS_METADATA_ONLY') == '1':
    raise SystemExit(0)
if torch.cuda.device_count() != 4:
    raise SystemExit('Select four dedicated 48 GB GPUs with CUDA_VISIBLE_DEVICES')
for i in range(4):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, p.total_memory >> 20, 'MiB')
    if (p.major, p.minor) != (8,9) or p.total_memory < 47 << 30:
        raise SystemExit('This profile targets SM89 48 GB')
    for j in range(4):
        if i != j and not torch.cuda.can_device_access_peer(i,j):
            raise SystemExit(f'P2P unavailable from logical GPU {i} to {j}')
import ds_l15
torch.manual_seed(20261228)
torch.backends.cuda.matmul.allow_tf32 = False
b = ds_l15.load(torch.device('cuda:0'))
for rows in (1, 20, 1024):
    x = torch.randn(rows, 4, 5120, dtype=torch.bfloat16, device='cuda:0')
    v = x.float().flatten(1)
    ref = v - (v @ b.T) @ b
    ds_l15.project((x,), b, 'test')
    delta = x.flatten(1).float() - ref.bfloat16().float()
    if not torch.isfinite(delta).all() or (delta != 0).float().mean() >= .001 or delta.abs().max() > .032:
        raise ValueError(f'L15 projection mismatch at {rows} rows')
print('P2P + L15 checks passed')
