"""Build an indexed nonexpert carrier; keep Engram as checked external row spans."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile

INDEX = 'model.safetensors.index.json'
EXTRA = 'model-1214-nonexpert.safetensors'
MANIFEST = Path(__file__).with_name('manifest.json')


def header(path):
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        if not 0 < n < 1 << 25:
            raise ValueError(path)
        h = json.loads(f.read(n))
    meta = h.pop('__metadata__', {})
    if 8 + n + max(x['data_offsets'][1] for x in h.values()) != path.stat().st_size:
        raise ValueError(f'truncated or oversized shard {path}')
    return h, 8+n, meta


def blocks(path, offset, count):
    with path.open('rb') as f:
        f.seek(offset)
        while count:
            buf = f.read(min(count, 16 << 20))
            if not buf:
                raise EOFError(path)
            yield buf
            count -= len(buf)


def rebuild(target, items, meta):
    header_dict = {}
    size = 0
    for key, (tensor, _, _) in items.items():
        i, j = tensor['data_offsets']
        header_dict[key] = dict(tensor, data_offsets=[size, size+j-i])
        size += j-i
    if meta:
        header_dict['__metadata__'] = meta
    raw = json.dumps(header_dict, separators=(',', ':')).encode()
    raw += b' ' * ((-len(raw)-8) % 4096)
    with target.open('xb') as out:
        out.write(len(raw).to_bytes(8, 'little') + raw)
        for tensor, path, offset in items.values():
            i, j = tensor['data_offsets']
            for data in blocks(path, offset+i, j-i):
                out.write(data)


def assemble(src, base, out):
    wm = json.loads((src/INDEX).read_text())['weight_map']
    delta = src/'model-qad-engram-norm-delta.safetensors'
    dh, ds, _ = header(delta)
    if len(wm) != 3925 or len(dh) != 9 or not set(dh) <= set(wm):
        raise ValueError('expected pinned TrellisMX index and nine QAD replacements')
    (out/'engram').mkdir()
    for name in ['config.json', 'chat_template.jinja', 'LICENSE', 'tokenizer_config.json',
                 'tokenizer.json', 'inference', 'encoding']:
        (out/name).symlink_to((base/name).resolve(strict=True))
    (out/'trellismx_tp2').symlink_to((src/'trellismx_tp2').resolve(strict=True))
    (out/EXTRA).symlink_to((src/EXTRA).resolve(strict=True))
    shutil.copyfile(MANIFEST, out/'manifest.json')
    planes = {}
    applied = set()
    for n in [1, 2, 43, 44, 45, 46, 47, 48]:
        name = f'model-{n:05d}-of-00048.safetensors'
        p = (base/name).resolve(strict=True)
        h, start, meta = header(p)
        if set(h) != {k for k, v in wm.items() if v == name}:
            raise ValueError(name)
        if n not in (43, 47, 48):
            (out/name).symlink_to(p)
            continue
        dest = name
        if n >= 47:
            dest = f'engram-proj-{n}.safetensors'
            rel = 'engram/'+name
            # Hard links keep the embedding index confined to the carrier at no extra space.
            if p.stat().st_dev != out.stat().st_dev:
                raise ValueError('Place official weights on the work filesystem for hard linking')
            os.link(p, out/rel)
        items = {}
        for k in sorted(h, key=lambda key: h[key]['data_offsets'][0]):
            if '.engram.embed.' in k:
                i, j = h[k]['data_offsets']
                rows, width = h[k]['shape']
                if j-i != rows*width or width not in (8, 256) or n < 47:
                    raise ValueError(k)
                digest = hashlib.sha256()
                print('hashing', k, flush=True)
                for buf in blocks(p, start+i, j-i):
                    digest.update(buf)
                part = dict(row=0, rows=rows, offset=start+i, file=rel, sha256=digest.hexdigest())
                planes[k] = dict(dtype=h[k]['dtype'], shape=[rows, width], parts=[part])
                del wm[k]
                continue
            wm[k] = dest
            if k in dh:
                items[k] = dh[k], delta, ds
                applied.add(k)
            else:
                items[k] = h[k], p, start
        rebuild(out/dest, items, meta)
    if applied != set(dh) or len(planes) != 4 or len(wm) != 3921:
        raise ValueError('incomplete QAD / Engram split')
    (out/'engram.index.json').write_text(json.dumps(dict(format='engram-rows-v1', planes=planes), indent=2))
    total = 0
    for name in sorted(set(wm.values())):
        h, _, _ = header(out/name)
        if set(h) != {k for k, v in wm.items() if v == name}:
            raise ValueError(name)
        total += max(v['data_offsets'][1] for v in h.values())
    (out/INDEX).write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=wm), indent=2))


if __name__ == '__main__':
    root = Path(os.environ['ARENA'])
    if not (root/'clean').exists():
        with tempfile.TemporaryDirectory(dir=root) as d:
            target = Path(d)/'clean'
            target.mkdir()
            assemble(Path(os.environ['SRC']), Path(os.environ['BASE']), target)
            target.rename(root/'clean')
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    info = inspect_indexed_checkpoint(root/'clean')
    if len(info.tensors) != 3921:
        raise ValueError('unexpected carrier tensor count')
    print('READY', len(info.tensors), 'non-embed tensors')
