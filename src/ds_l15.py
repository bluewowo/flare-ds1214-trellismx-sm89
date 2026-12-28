"""DS 1214 HC projection. Basis from karminski/deepseek-v4.1-flash-1214-issue-pov
6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2, results/fix/subspace_L15_1214.pt.
Per-token post-layer projection across all streams, including BOS. debug-serve only.
"""
from functools import lru_cache
from pathlib import Path
import torch
import triton
import triton.language as tl

@lru_cache(maxsize=None)
def load(device):
    path = Path(__file__).resolve().parent.parent / "run27/l15.f32"
    t = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32).view(2,20480)
    if not torch.allclose(t @ t.T, torch.eye(2), atol=2e-6, rtol=0):
        raise ValueError("invalid L15 basis")
    print("L15_HC_READY", device, tuple(t.shape), flush=True)
    return t.to(device=device)

@triton.jit
def _hc_remove(X, U, BLOCK:tl.constexpr):
    base = tl.program_id(0) * 20480
    lane = tl.arange(0, BLOCK)
    ax = tl.full((BLOCK,), 0., tl.float32)
    bx = tl.full((BLOCK,), 0., tl.float32)
    for j in tl.static_range(0, 20480, BLOCK):
        off = j + lane
        v = tl.load(X+base+off).to(tl.float32)
        ax += v * tl.load(U+off)
        bx += v * tl.load(U+20480+off)
    a = tl.sum(ax, 0)
    b = tl.sum(bx, 0)
    tl.debug_barrier()
    for j in tl.static_range(0, 20480, BLOCK):
        off = j + lane
        v = tl.load(X+base+off).to(tl.float32)
        delta = a * tl.load(U+off) + b * tl.load(U+20480+off)
        tl.store(X+base+off,v-delta)

_seen=set()
def project(parts, basis, mode):
    if len(parts) not in (1,2):
        raise RuntimeError(f"L15 incomplete mHC output: {len(parts)}")
    for h in parts:
        if h.shape[-2:] != (4,5120) or not h.is_contiguous() or h.device!=basis.device or h.dtype not in (torch.bfloat16,torch.float32):
            raise RuntimeError(f"L15 HC layout: {h.shape}, {h.stride()}, {h.dtype}, {h.device}, {basis.device}")
        rows=h.numel()//20480
        key=(mode,rows,len(parts))
        if key not in _seen:
            _seen.add(key)
            print("L15_HC",mode,rows,len(parts),h.dtype,flush=True)
        if rows:
            _hc_remove[(rows,)](h,basis,4096,num_warps=8)
