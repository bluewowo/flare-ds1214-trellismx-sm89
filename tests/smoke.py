"""Query local model metadata. Pass --run to submit generation requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument('--base', default='http://127.0.0.1:8099/v1')
parser.add_argument('--run', action='store_true')
parser.add_argument('--duo', action='store_true', help='require steering, use it on odd-numbered requests')
parser.add_argument('--lanes', type=int, choices=[1,4,8], default=8)
parser.add_argument('--tokens', type=int, default=384)
args = parser.parse_args()


def api(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(args.base.rstrip('/')+path, data=body, headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=600) as response:
        return json.load(response)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


model = next(x for x in api('/models')['data'] if x['id']=='DeepSeek-V4.1-Flash')
flare = model['flare']
require(model['max_model_len']==800000 and flare['max_concurrency']==8, 'wrong KV or concurrency')
require(flare['prefill_chunk_size']==1024 and 'image' in flare['input_modalities'], 'prefill or vision mismatch')
t = flare['sampling_ranges']['temperature']
require(abs(t['min']-.01)<1e-6 and t['max']==1.5, 'sampling range mismatch')
params = {p['name']:p for p in flare.get('core_parameters', [])}
if args.duo:
    param = params.get('steering_scale', {})
    require(param.get('default')==0 and param.get('range')==dict(min=0,max=1), 'steering not available')
print(model['id'], model['max_model_len'], 'C8, vision, temperature OK. DUO available:', 'steering_scale' in params)
if not args.run:
    raise SystemExit(0)


def one(i):
    prompt = f'Write a Python function named merge_{i} to merge sorted lists. Include a test.'
    body = dict(model=model['id'], messages=[dict(role='user', content=prompt)],
                reasoning_effort='high', temperature=.3, max_tokens=args.tokens)
    if args.duo:
        body['core_parameters'] = {'steering_scale': float(i % 2 or args.lanes == 1)}
    x = api('/chat/completions', body)
    choice = x['choices'][0]
    n = x['usage']['completion_tokens']
    require(n > 0 and choice['finish_reason'] in ('length','stop'), f'bad response {i}')
    print('request',i,'tokens',n,'finish',choice['finish_reason'])
    return n


start = time.monotonic()
with ThreadPoolExecutor(args.lanes) as pool:
    count = sum(pool.map(one, range(args.lanes)))
print('total completion tokens / wall second (includes prefill):', round(count/(time.monotonic()-start),2))
