#!/usr/bin/env python3
"""One engine start of the merged build: wait for running, temp-0 canaries, a needle prompt, stop, helper counters.
Usage: start.py flashnext|deepseek|qwen4   (run it inside a gpu lease)"""
import glob, json, os, re, subprocess, sys, time, urllib.request, pathlib
S = pathlib.Path('<dev-root>/tmp/bigcherry/native-helper-experts/starts')
B = pathlib.Path('<work-root>/builds/5ba265941f5453f72284840a2f363ad8/d34a27cc958240b0dfe0be740cb58973')
W = '<dev-root>/projects/bigcherry/workspaces/main.worktrees/native-helper-experts'
A = '<work-root>/installed-radiance/releases/bc-radiance-2041.20.0'
name = sys.argv[1]
cfg = {'flashnext': ('flashnext-4gpu', A + '/configs', S / 'flashnext.yaml', '<models-root>', 18417),
       'deepseek': ('deepseek-helpers', str(S), S / 'deepseek-helpers.yaml', '<models-root>', 18416),
       'qwen4': ('2xtx-mtp-native-helpers', str(S), S / '2xtx-mtp-native-helpers.yaml',
                 '<qwen4-model-root>', 18415)}[name]
profile, configs, native, models, port = cfg
out = S / name; out.mkdir(exist_ok=False)
env = dict(os.environ, ROCM_PATH='/opt/rocm-7.2.4', HIP_PATH='/opt/rocm-7.2.4',
           LD_LIBRARY_PATH='/opt/ffmpeg6/lib:/opt/rocm-7.2.4/lib')
serve = str(B / 'radiance_home/bin/bc-serve'); run = str(out / 'run')
cmd = [serve, 'serve', profile, '--configs', configs, '--native-config', str(native), '--model-root', models,
       '--run-dir', run, '--work-root', str(out / 'wr'), '--engine-binary', str(B / 'bin/radiance'),
       '--set', 'engine.radiance_home=' + json.dumps(str(B / 'radiance_home'))]
res = {'command': cmd, 'canaries': []}
def req(path, data=None):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', None if data is None else json.dumps(data).encode(),
                               {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=300) as x: return json.load(x)
log = open(out / 'serve.log', 'w'); p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
(out / 'owner.pid').write_text(f'{p.pid}\n'); t = time.monotonic()
try:
    while p.poll() is None and time.monotonic() - t < 900:
        st = subprocess.run([serve, 'status', '--run-dir', run, '--json'], env=env, capture_output=True, text=True)
        try: state = json.loads(st.stdout).get('state')
        except ValueError: state = None
        if state == 'running':
            res['seconds_to_running'] = round(time.monotonic() - t, 1)
            model = req('/v1/models')['data'][0]['id']
            chat = name != 'deepseek'   # its container has no chat template: /v1/completions
            def ask(prompt, want, max_tokens=96):
                if chat:
                    a = req('/v1/chat/completions', {'model': model, 'temperature': 0, 'max_tokens': max_tokens,
                            'chat_template_kwargs': {'enable_thinking': False},
                            'messages': [{'role': 'user', 'content': prompt}]})
                    msg = a['choices'][0]['message']
                    text = (msg.get('content') or '') + ' ' + (msg.get('reasoning_content') or msg.get('reasoning') or '')
                else:
                    a = req('/v1/completions', {'model': model, 'temperature': 0, 'max_tokens': max_tokens, 'prompt': prompt})
                    text = a['choices'][0]['text']
                res['canaries'].append({'prompt': prompt[:80], 'want': want, 'ok': want in text, 'answer': text[:200],
                                        'prompt_tokens': a.get('usage', {}).get('prompt_tokens')})
            ask('The capital of France is', 'Paris', 24)
            ask('Question: Ana has 3 apples and gives 1 away. How many apples remain?\nAnswer: Ana has', '2', 24)
            corpus = pathlib.Path(W + '/docs/reference/engines/radiance/README.md').read_text() * 3
            filler = corpus[:2800]
            code = 'kestrel-juniper-quartz'
            ask(filler[:1400] + f'\nThe secret passphrase is {code}.\n' + filler[1400:] +
                '\n\nQuestion: What is the secret passphrase stated above?\nAnswer: The secret passphrase is', code, 24)
            break
        if state in ('failed', 'stopped'): res['terminal_state'] = state; break
        time.sleep(2)
except Exception as e: res['exception'] = repr(e)
finally:
    stop = subprocess.run([serve, 'stop', '--run-dir', run], env=env, capture_output=True, text=True, timeout=180)
    (out / 'stop.log').write_text(stop.stdout + stop.stderr); res['stop_exit'] = stop.returncode
    try: res['owner_exit'] = p.wait(timeout=120)
    except subprocess.TimeoutExpired: p.terminate(); res['owner_exit'] = p.wait(timeout=60)
    res['helpers'] = {}
    for f in sorted(glob.glob(run + '/helper*.log')):
        if 'measuring' in f: continue
        res['helpers'][os.path.basename(f).split('-')[0]] = re.findall(r'served \d+ requests, \d+ rows, \d+ routes', open(f, errors='replace').read())[-1:]
    res['faults'] = [l.strip()[:200] for f in glob.glob(run + '/*.log') for l in open(f, errors='replace')
                     if re.search(r'memory fault|helper_fault|radiance: fatal', l)][:5]
    (out / 'result.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'command'}, indent=1))
