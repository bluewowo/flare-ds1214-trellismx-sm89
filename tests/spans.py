"""Exercise the patched reader without importing a GPU runtime."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace

module = runpy.run_path(str(Path(os.environ['W'])/'hyperflare-recipes/hyperflare_recipes/recipes/deepseek41/engram_spans.py'))
geometry = SimpleNamespace(layer_ids=[1], num_embeddings=[5])
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    planes = {}
    for kind, w, dtype in [('weight',256,'F8_E4M3'),('scale',8,'F8_E8M0')]:
        parts = []
        for i, n in [(0,2),(2,3)]:
            buf = b''.join(bytes([row])*w for row in range(i,i+n))
            name = f'{kind}-{i}.bin'
            (root/name).write_bytes(b'prefix'+buf)
            parts.append(dict(row=i, rows=n, offset=6, file=name, sha256=hashlib.sha256(buf).hexdigest()))
        planes['layers.1.engram.embed.'+kind] = dict(shape=[5,w], dtype=dtype, parts=parts)
    index = root/'engram.index.json'
    def read():
        index.write_text(json.dumps(dict(format='engram-rows-v1', planes=planes)))
        return module['load_index'](root, geometry, verify=True)
    for plane in read().values():
        pieces = module['segments'](plane, [(1,4),(0,1)], plane.width)
        data = b''.join(Path(i['path']).read_bytes()[i['offset']:i['offset']+i['nbytes']] for i in pieces)
        assert data == b''.join(bytes([r])*plane.width for r in (1,2,3,0))
    part = next(iter(planes.values()))['parts'][1]
    for key, bad in [('row',3), ('row',1), ('file','../escape'), ('offset',7), ('sha256','invalid')]:
        old = part[key]
        part[key] = bad
        try:
            read()
        except ValueError:
            pass
        else:
            raise AssertionError(key)
        part[key] = old
print('Engram row ranges, order, hashes and invalid-index handling passed')
