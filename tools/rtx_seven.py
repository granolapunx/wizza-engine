"""Matched 7 website jobs, in-process Wizza and CLI Allbits use the same input IDs."""
from pathlib import Path
import argparse
import os
import sys
import subprocess
import json
import hashlib
from time import perf_counter as clock
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('model', choices=['qwen4', 'flashnext', 'muse', 'nemo'])
p.add_argument('--root', type=Path, default=Path.cwd())
p.add_argument('--model-key', help='Alternate packed Qwen GGUF directory in the model library. Use a separate --out per quant.')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--fixtures', type=Path, required=True)
p.add_argument('--cap', default=512, type=int)
p.add_argument('--allbit', type=Path)
p.add_argument('--bin', type=Path)
p.add_argument('--context', type=int, default=32768)
p.add_argument('--override-request-limit', action='store_true',
               help='Use --cap even when a fixture requests fewer tokens. Report separately.')
p.add_argument('--cases', type=int, choices=range(1, 8), nargs='+', default=list(range(1, 8)))
p.add_argument('--plan-only', action='store_true',help='Capture the Qwen HC launch plan without loading model weights')
p.add_argument('--website', action='store_true',
               help='Use the full 3218 prompt suite, per-model context, request caps and PLE mode.')
a = p.parse_args()
if a.model_key and (a.model not in ('qwen4','flashnext') or Path(a.model_key).name != a.model_key or a.model_key in ('.','..') or '\\' in a.model_key):
    p.error('--model-key requires one Qwen library directory name')
if a.plan_only and a.model not in ("qwen4","flashnext"):
    p.error("--plan-only requires a Qwen model")
if a.website:
    if a.model not in ('qwen4','flashnext') or a.override_request_limit:
        p.error('website requires Qwen4 or Flash Next without an override')
    is_q4 = a.model == 'qwen4'
    a.context = 262144 if is_q4 else 131072
    a.cap = 131072 if is_q4 else 4096
    os.environ['WIZZA_PLE_IO'] = 'ram' if is_q4 else 'direct'
    expected = ([32,90,158,172,128,80,68,15901] if is_q4 else
                [18,80,148,162,118,70,58,15891])
    # Message hashes from the seven original requests, including the full RFC.
    prompt_hashes = ['50017f1fffa3151ee1e2500de0256f528aeccc4eb7118654abfc06fc1ce3969a', 'f7337d5bd2cbbf0c68bcae9acab04ab51892d87d01a368851765cf92afeb6882', 'e3d30133e2fe12545db59628b4fd46b5513c8f4b63230fdb3202b596e4082cde', 'ad7fe67ecdfe8edff60a8cc9fef474496bd161751e1482a34c52a5bfb7c68eeb', '809645e76d9525d27bd097af1ee91d59d82f894eb83c4adf6b34a608eb059e52', 'f0df03ab18095409353327b87b09c02f3e0300010024e775c3ad928d5a23666a', '1e39c027591743e5380f5fb9a0dc70c2d9a587878ce40e215a045cf8d47931b3']
root = a.root.resolve()
dest = a.out.resolve() / a.model
dest.mkdir(parents=True, exist_ok=False)
fixtures = a.fixtures.resolve()
bins = (a.bin or root / 'bin').resolve()
if a.allbit:
    a.allbit = a.allbit.resolve(strict=True)
os.chdir(dest)
sys.path[:0] = [str(root / 'server'), str(root / 'native-v2/qwen4'), str(root / 'native-v2/nemo'), str(root / 'native-v2/muse')]
from wizza_library import library
models = library(root)
if a.allbit and a.model not in ('qwen4', 'flashnext'):
    raise ValueError('No Allbit adapter for this model')
if a.cap < 2:
    raise ValueError('A measured run needs at least two tokens')
os.environ.update(WIZZA_AUTOPACK='0', WIZZA_Q4_LEGACY_CORE='0', WIZZA_Q4_LEARN='0', WIZZA_Q4_PIPELINE='0')

def hashids(ids):
    return hashlib.sha256(str(ids).encode()).hexdigest()

def save(name, d):
    (dest / name).write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding='utf8')

def sample(i):
    if not i and a.website and is_q4:
        return ([{'role':'user','content':'What is one plus one? Give one digit.'}],
                dict(temperature=.6,seed=42,top_p=.95,top_k=20), a.cap)
    if not i:
        return ([{'role': 'user', 'content': 'Say hello in three words.'}], {'temperature': 0.0, 'seed': 42}, 24)
    req = json.loads((fixtures / f'{i}.json').read_bytes())['request']
    if a.website:
        return req['messages'], dict(temperature=0.0 if i==2 else .6,seed=42,top_p=.95,top_k=20), a.cap
    return (req['messages'], {k: req[k] for k in ['temperature', 'seed', 'top_p', 'top_k']}, a.cap if a.override_request_limit else min(a.cap, req['max_tokens']))

def run(encode, gen, decode):
    """Job zero warms the model and is excluded from the seven reported cases."""
    for i in [0, *dict.fromkeys(a.cases)]:
        (msgs, options, cap) = sample(i)
        ids = list(map(int, encode(msgs)))
        message_sha = hashlib.sha256(json.dumps(msgs,ensure_ascii=False).encode()).hexdigest()
        if a.website and (len(ids)!=expected[i] or (i and message_sha!=prompt_hashes[i-1])):
            raise ValueError(f'Website prompt mismatch at job {i} ({len(ids)} IDs)')
        if len(ids) + cap > a.context:
            raise ValueError(len(ids))
        t = clock()
        (out, pm, dm, reuse, ac, off, first, produced) = gen(ids, options, cap)
        wall = clock() - t
        out = list(map(int, out))
        if len(out) < 2 or not 0 < first < wall or pm <= 0 or reuse:
            raise ValueError((len(out), first, wall, pm, reuse))
        record = dict(
            case=i, website=a.website, message_sha=message_sha,
            engine_tokens=produced, engine_decode=1000*produced/dm,
            engine_prefill=1000*len(ids)/pm,
            context=a.context,
            fixture_sha=hashlib.sha256((fixtures / f'{i}.json').read_bytes()).hexdigest() if i else None,
            input=len(ids),
            input_sha=hashids(ids),
            tokens=len(out),
            output_sha=hashids(out),
            wall=wall,
            first=first,
            prompt_ms=pm,
            decode_ms=dm,
            decode=(len(out) - 1) / (wall - first),
            prefill=len(ids) * 1000 / pm,
            accepted=ac,
            offered=off,
            reuse=reuse,
            options=options,
            cap=cap
        )
        save(f'{i}.json', dict(record, answer=decode(out)))
        print(a.model, i, len(ids), len(out), round(record['engine_decode'], 2), round(record['decode'], 2), round(record['prefill'], 2), flush=True)

class Snapshot(Exception):
    pass

def qwen():
    """Obtain the decoder launch plan without loading a second copy of the target."""
    import qwen4_native_decoder as q
    flash = a.model == 'flashnext'
    folder = models / ('flash-sc117-iq2_xs-ef24ae017eff' if flash else 'qwen4-35b-a3b-iq4-xs-atomic')
    if a.model_key:
        folder = models / a.model_key
        if not folder.resolve(strict=True).is_relative_to(models.resolve()):
            p.error('model path outside library')
    (target,) = folder.glob('*00001-of-*.gguf')
    q.NATIVE_REL = bins / 'qwen4-native-v2' / ('qwen4.dll' if os.name == 'nt' else 'qwen4.so')
    (meta, toks, merges, types) = q.load_pack_tokenizer_data(folder / 'pack')
    if a.model_key:
        pack_info = json.loads((folder / 'pack/wizza_pack_meta.json').read_bytes())
        if pack_info.get('arch') != 'qwen4exp' or pack_info.get('n_layers') != (48 if flash else 40):
            p.error('selected Auto Pack does not match the requested family')
    tok = q.Qwen4Tokenizer(toks, merges, types, meta)

    def encode(msgs):
        return tok.encode(q.format_qwen4_chat(msgs, family=a.model, reasoning_effort='off' if flash else 'high', direct_answer=flash))
    config = {}

    def capture(layers, n, argv, env, *tail):
        config.update(args=[x.decode() for x in argv][1:], env=dict((x.decode().split('=', 1) for x in env if x and x.startswith(b'WIZZA_'))))
        raise Snapshot()

    class Probe:
        q4_hc_available = lambda self, n: 1
        q4_hc_open = staticmethod(capture)
    original = q._load_q4_lib
    q._load_q4_lib = lambda : Probe()

    def start():
        return q.Qwen4Decoder(target, max_context=a.context, pack_dir=folder / 'pack', log_dir=dest, enable_draft=True)
    try:
        start()
    except Snapshot:
        pass
    finally:
        q._load_q4_lib = original
    if not config:
        raise RuntimeError('No HC plan')
    safe = {k: v for (k, v) in config['env'].items() if v in ('0', '1', 'auto', 'balanced') or k in ('WIZZA_PREFILL_CPU_SHARE', 'WIZZA_DRAFT_CONF', 'WIZZA_VERIFY_EARLY_CPU', 'WIZZA_RTX_PROFILE')}
    image = a.allbit or bins / 'qwen4-native-v2' / (
        ('qwen4_hc_flashnext' if flash else 'qwen4_hc_q4lite') + ('.dll' if os.name=='nt' else '.so'))
    save('settings.json', dict(args=config['args'], env=safe, image=str(image),
                               sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
    if a.plan_only:
        return
    if a.allbit:
        exe = a.allbit
        with open('engine.log', 'wb') as diagnostics:
            proc = subprocess.Popen([str(exe), *config['args']],
                                    env={**os.environ, **config['env']},
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=diagnostics)

        def read(prefix):
            for line in proc.stdout:
                if line.startswith(prefix):
                    return line.decode().strip()
                if line.startswith(b'ERR'):
                    raise RuntimeError(line[:260])
            raise RuntimeError(Path('engine.log').read_text(errors='replace')[-600:])

        def generate(ids, params, cap):
            payload = f'GEN {cap}{q._format_hc_sampling_keys(params)} ckpt=0 ' + ','.join(map(str, ids)) + '\n'
            seq = []
            t = clock()
            proc.stdin.write(payload.encode())
            proc.stdin.flush()
            while True:
                line = read((b'T ', b'DONE '))
                if line.startswith('DONE'):
                    break
                if not seq:
                    first = clock() - t
                seq.append(int(line[2:]))
            v = line.split()
            if len(seq) != int(v[1]) or len(ids) != int(v[2]):
                raise RuntimeError(line)
            return (seq, float(v[3]), float(v[4]), int(v[8]), int(v[6]), int(v[7]), first, int(v[1]))
        try:
            read(b'READY')
            run(encode, generate, tok.decode)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
    else:
        e = start()
        try:
            if not e._hc_active or not e.has_draft:
                raise RuntimeError('requires DFlash2')

            def generate(ids, params, cap):
                out = []
                t = clock()
                for token in e.tokens(ids, dict(params, no_reuse=True, direct_answer=flash), cap):
                    if not out:
                        first = clock() - t
                    out.append(token)
                d = e._hc_last_done
                if d.state != 1:
                    raise RuntimeError(d.error)
                return (out, d.prompt_ms, d.decode_ms, d.reused, d.draft_accepted, d.draft_offered, first, int(d.produced))
            run(encode, generate, tok.decode)
        finally:
            e.close()
if a.model in ('qwen4', 'flashnext'):
    qwen()
else:
    if a.allbit:
        raise ValueError('Allbit binary required for this model family')
    if a.model == 'muse':
        import muse_native_decoder as m
        folder = models / 'muse-glimmer-1.5-30b'
        e = m.MuseDecoder(next(folder.glob('Muse*.gguf')), a.context, next(folder.glob('dflash-*.gguf')), dll_path=bins / m.NATIVE_REL.relative_to('bin'))

        def encode(msgs):
            return e.tok.encode(m.format_muse_chat(msgs, reasoning_effort='low', direct_answer=True), allow_special=True)
        decode = e.tok.decode
    else:
        import nemo_native_decoder as n
        n.pack.NATIVE = bins / n.pack.NATIVE.relative_to('bin')
        target = next((models / 'mistral5-nano-ud-iq2-xxs').glob('Nemo*.gguf'))
        e = n.Decoder(target, a.context, 'pack', verify_pack=True)
        e.layout_path = dest / 'layout.json'
        encode = e.encode
        decode = e.t.decode
    try:

        def generate(ids, params, cap):
            """Muse and Nemo use wall time through token one for the prompt."""
            out = []
            t = clock()
            args = {'reuse': False} if a.model == 'nemo' else {}
            for token in e.tokens(ids, dict(params, prefix_reuse=False), cap, **args):
                if not out:
                    first = clock() - t
                out.append(token)
            return (out, first * 1000, (clock() - t - first) * 1000, e.reused, e.accepted, e.offered, first, len(out))
        run(encode, generate, decode)
    finally:
        e.close()
