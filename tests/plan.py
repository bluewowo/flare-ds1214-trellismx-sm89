"""Exercise the real CLI planner on local data without opening GPU contexts."""
import json
import os
import sys
from ignition import planning
from ignition.cli import serve
from hyperflare_recipes.cli import main

if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise SystemExit('plan requires all devices hidden')
serve.Host.discover = classmethod(lambda cls: cls(tuple(
    planning.Gpu(i, 'RTX 4090', f'SIM-{i}', 48510 << 20, 48480 << 20, (8,9))
    for i in range(4)), None))
original = planning.plan


def inspect_plan(*args, **kwargs):
    result = original(*args, **kwargs).to_dict()
    expected = dict(tensor_parallel=4, max_concurrency=8, prefill_chunk=1024,
                    prefix_cache_states=12, speculative_token_capacity=20,
                    image_concurrency=1, tiered_moe_offload=False, stream_overlap=True)
    for key, value in expected.items():
        if result[key] != value:
            raise ValueError((key, value, result[key]))
    spec = result['speculation']
    if not (spec['method']=='dspark' and spec['adaptive'] and spec['draft_tokens']==4 and spec['packed_verification']):
        raise ValueError(spec)
    if bool(result['steering_sidecar']) != (os.environ['DS_DUO']=='1'):
        raise ValueError('wrong steering sidecar mode')
    print('Metadata plan only. Simulated hardware, no CUDA capture.')
    print(json.dumps(dict(expected, speculation=spec), indent=2))
    raise SystemExit(0)


planning.plan = inspect_plan
# A second guard if an upstream change stops calling planning.plan.
def deny(*args, **kwargs):
    raise RuntimeError('Unexpected entry into device setup')
serve.environment.apply = deny
sys.argv[0] = 'ignition'
main()
raise RuntimeError('The planner did not run')
