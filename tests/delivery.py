"""Exercise RAM descriptor sharing and disk open through the actual Python extension."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from flare_heliopause import EmbeddingTables

with TemporaryDirectory() as d:
    tables = []
    for layer in (1, 14):
        planes = []
        for width in (256, 8):
            path = Path(d)/f'plane-{layer}-{width}'
            path.write_bytes(b'header'+bytes([layer])*(width*64))
            segments = [dict(path=str(path), offset=6+i*width, nbytes=32*width) for i in (32,0)]
            planes.append(dict(row_bytes=width, segments=segments))
        tables.append(dict(planes=planes, heads=24, weights=f'w{layer}', scales=f's{layer}',
                           hashes=f'h{layer}', event=f'e{layer}', request=f'r{layer}'))
    catalog = dict(vocabulary=129280, tables=tables)
    os.environ['DS_ENGRAM'] = 'ram'
    ram = EmbeddingTables(catalog)
    assert len(ram.descriptors) == 4
    peer = EmbeddingTables(catalog, descriptors=ram.descriptors)
    assert len(peer.descriptors) == 4
    os.environ['DS_ENGRAM'] = 'disk'
    disk = EmbeddingTables(catalog)
    assert len(disk.descriptors) == 0
print('Native RAM and disk catalog registration passed')
