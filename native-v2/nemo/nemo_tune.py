"""Per-installation Nemo measurements. No chat data goes into probes or cache."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from nemo_native_decoder import Decoder, root, pack

PROBES = (
    "Give a short example in Python of a generator that streams chunks from a file.",
    "Explain in everyday language how a refrigerator moves heat from one place to another.",
    "Return the first forty multiples of three as a JSON array.",
)


def profile_path(cfg, context, draft):
    target = Path(cfg['nemo_target']).resolve()
    catalog = []
    pack.target_id(target, catalog=catalog)
    files = [Path(p) for p, _ in catalog]
    files.extend([draft, root/pack.NATIVE, Path(__file__),
                  Path(__file__).with_name('nemo_native_decoder.py')])
    def stamp(p):
        st = p.stat()
        return str(p.resolve()), st.st_size, st.st_mtime_ns
    key = [cfg['nemo_hardware'], context, [stamp(p) for p in files]]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return root/'cache'/'nemo-autotune'/(digest+'.json')


def save(path, result):
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w') as f:
            tmp = Path(f.name)
            json.dump(result, f)
        tmp.replace(path)
    except OSError:
        if tmp:
            try: tmp.unlink(missing_ok=True)
            except OSError: pass


def measure(d, window):
    d.confidence = window == 'confidence'
    d.window = 3 if d.confidence else (window or 2)
    d.adaptive = False
    params = dict(temperature=0, top_k=1, seed=42)
    list(d.tokens(d.encode("Write a list of ten flowers."), params, 12))
    tokens, seconds = [], 0.
    for prompt in PROBES:
        ids = d.encode(prompt)
        start = time.perf_counter()
        tokens.append(list(d.tokens(ids, params, 48)))
        seconds += time.perf_counter() - start - d.ttft
    count = sum(max(0, len(seq)-1) for seq in tokens)
    if count < 48 or seconds <= 0:
        raise ValueError('Calibration sample too short')
    return tokens, round(count / seconds, 3)


def choose(rates):
    winner = max(rates, key=rates.get)
    if rates[winner] <= 1.025 * rates['0']:
        return 0
    return winner if winner == 'confidence' else int(winner)


def select(cfg, context):
    target, draft = cfg['nemo_target'], cfg.get('nemo_draft')
    def direct(reason, rates=None):
        return Decoder(target, context), dict(source=reason, window=0, rates=rates or {})
    def tuned(d, source, window, rates):
        d.confidence = window == 'confidence'
        if d.confidence:
            window = 3
        d.adaptive = True
        d.window = d.current_window = window
        d.prefilled = d.accepted = d.offered = d.hits = d.lookups = 0
        d.windows = [0]*4
        d.prefill_batches = d.verify_batches = 0
        return d, dict(source=source, window=window, rates=rates, confidence=d.confidence)
    if not draft:
        return direct('direct')
    if not cfg.get('nemo_race'):
        return tuned(Decoder(target, context, draft), 'forced', 'confidence', {})
    file = Path(draft)
    if draft == 'pack':
        file = root/pack.COMPACT
        if not file.is_file():
            file = root/pack.BUILTIN
    if not file.is_file() or context < 128:
        return direct('unavailable')
    path = profile_path(cfg, context, file)
    try:
        rates = json.loads(path.read_bytes())['rates']
        if set(rates) != {'0','1','2','3','confidence'} or not all(0 < v < 1e6 for v in rates.values()):
            raise ValueError('Invalid measurements')
        window = choose(rates)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        window = None
    if window == 0:
        return direct('cached', rates)
    d = None
    try:
        if window is None:
            print('[nemo-tune] Timing Direct and DFlash2 at', context, 'context', flush=True)
            d = Decoder(target, context)
            reference, speed = measure(d, 0)
            rates = {'0': speed}
            d.close()
            d = None
        d = Decoder(target, context, draft)
        if d.width < 4:
            raise ValueError('Insufficient batch workspace')
        if window is None:
            for w in (2, 3, 1, 'confidence'):
                outputs, speed = measure(d, w)
                if outputs != reference:
                    raise ValueError('Target token mismatch during verification')
                rates[str(w)] = speed
            window = choose(rates)
            source = 'measured'
            save(path, dict(rates=rates))
        else:
            source = 'cached'
        if window:
            return tuned(d, source, window, rates)
        d.close()
    except (RuntimeError, ValueError, OSError, MemoryError, KeyError) as exc:
        if d:
            d.close()
        print('[nemo-tune] Direct fallback:', exc, flush=True)
        return direct('fallback')
    return direct(source, rates)
