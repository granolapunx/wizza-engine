"""Compare native workers on the resolved plan before serving any user request."""
from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
import math
import os
import sys
import re
import tempfile
import threading
import time

import wizza_autotune as tune
import wizza_decode_tune as decode
import wizza_native_draft as draft
from wizza_phases import PhaseMeter
from wizza_calibration import cache_file
from wizza_router import q4, verified_worker

_SAMPLE = 384
_TASKS = ('code', 'structured', 'reasoning', 'long')
_RAM_FLOOR = 2.0  # GiB still available after loading, including during prefill


@dataclass
class Choice:
    config: dict
    fallback: dict | None = None
    path: Path | None = None

    def restore(self, report, emit):
        self.config, self.fallback = self.fallback, None
        workers = decode._arg(self.config['args'], '--pool-workers')
        if workers:
            report.pool_workers = int(workers)
        if self.path:
            try:
                decode._write(self.path, dict(key=self.path.stem, failed=True))
            except OSError:
                pass
        report.ple_io = decode._arg(self.config['args'], '--ple-io')
        msg = "Allbits startup failed. Retrying the verified Direct worker."
        report.warnings.append(msg)
        emit(msg)
        return self.config


def _pair(cfg, raw, report, root):
    env, args = cfg.get('env', {}), cfg.get('args', [])
    mode = os.getenv('WIZZA_RTX_MODE', env.get('WIZZA_RTX_MODE', 'auto')).lower()
    if (not report.enabled or report.multi_gpu_indices or cfg.get('_auto_remote')
            or not raw.get('_auto_ada') or mode not in ('auto', 'trial')
            or decode._arg(args, '--draft') != 'dflash2'
            or '--deterministic' in args or not decode._arg(args, '--native')
            or any(os.getenv(k, env.get(k)) == '0' for k in
                   ('WIZZA_CALIBRATION', 'WIZZA_ADAPTIVE_DECODE', 'WIZZA_WORKER_TUNE'))
            or any(k in os.environ or k in raw.get('env', {}) for k in
                   ('WIZZA_DETERMINISTIC', 'WIZZA_RTX_EXPERT_TUNE', 'WIZZA_EXP_MODE',
                    'WIZZA_OLD_IQ_MMVQ', 'WIZZA_EXPERT_NIBBLE'))):
        return
    gpu = report.hardware.device(report.primary_gpu_index)
    if not gpu or gpu.is_uma or gpu.cc < 75:
        return
    source = root / decode._arg(args, '--native')
    flash = Path(cfg['exe']).stem.startswith('wizza-flashnext')
    if not q4.rtx_visible(report.hardware, flash=flash):
        return
    workers = [verified_worker(root, source, flash, allbits=x) for x in (False, True)]
    if not all(workers) or (root / cfg['exe']).resolve() not in [(root / w).resolve() for w in workers]:
        return
    if all((root / w).exists() for w in workers) and (root / workers[0]).samefile(root / workers[1]):
        return
    return tuple(dict(cfg, exe=w) for w in workers)


def _headroom(cfg, root):
    # The native allocator can pin the expert arena before reclaiming pages.
    # Do not repeat this allocation just for calibration on a busy host.
    pack = root / decode._arg(cfg['args'], '--pack')
    size = (cfg.get('_flash_layout') or {}).get('expert_bytes') or tune._qwen4_expert_bytes(pack)
    return max(8, size / 2**30 + 6) + cfg.get('_ple_reserve_gib', 0)


def _length(args):
    ctx = int(decode._arg(args, '--max-context') or 0)
    resident = int(decode._arg(args, '--kv-resident') or 0)
    # Probe a KV spill when practical. Cap the synthetic prompt at the
    # previous long-probe size. This never changes the serving context.
    return min(ctx - _SAMPLE - 8, max(16384, min(102897, resident + 4096)))


def _path(pair, report, root, length):
    hw = report.hardware
    gpu = hw.device(report.primary_gpu_index)
    cfg, other = pair[:2]
    # Include both executables, all shards, final CPU and draft plan, driver and device.
    ident = [draft._key(cfg, report, root, {}), cache_file(other, hw, gpu, root).stem,
             hw.l3_cores, int(hw.ram_avail_gib // 8), length, [(x['args'],x['env']) for x in pair[2:]],
             hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    digest = hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:24]
    return root / 'cache' / 'autotune' / ('worker-' + digest + '.json')


_CHECKS = (
    ('An LRU cache has capacity two. Insert A, insert B, read A, insert C. '
     'Which key was evicted? Output only its letter.', 'B'),
    ('Read the records below. Return only the number assigned to rack 57.\n' +
     '\n'.join(f'rack {i} = {(i*43+127)%997}' for i in range(100)), '584'),
    ('Compute 17 times 6 minus 29. Reply with just the integer.', '73'),
    ('Given a=[2,5,8,11], what does Python print for print(sum(a[1::2]))? '
     'Reply only with the integer.', '16'),
    ('Sort 31, 2, 14, 9 ascending. Output only a compact JSON array of integers.', '[2,9,14,31]'),
)


def _quality(engine, tok, *, answer_field=True):
    # Check completed answers against known results. Never run model-generated code.
    passed = []
    for question, expected in _CHECKS:
        ids = tok.render_chat_prompt([dict(role='user', content=question)],
                                     enable_thinking=False, reasoning_effort='off')[1]
        # Flash Next already opens the answer in its chat template. Adding
        # another label can cause an immediate EOS, even on a valid model.
        options = {}
        if answer_field:
            if expected.startswith('['):
                # A prefixed prose field changes a raw JSON request. Use the
                # native chat template and grade the complete response below.
                options = dict(meter=PhaseMeter(False, tok.think_end_id, tok.eos_ids),
                               prompt_tail_text=question)
            else:
                ids = ids + tok.encode('Answer: ')
        tokens = list(engine.generate(ids, 384, dict(temperature=0, seed=42),
                                      thinking_on=False, **options))
        info = engine.last_done
        if info.get('reused') or info.get('prompt_tokens') != len(ids):
            raise ValueError('invalid quality probe')
        text = tok.decode(tokens).strip()
        if expected.startswith('['):
            try:
                text = json.dumps(json.loads(text), separators=(',', ':'))
            except ValueError:
                text = ''
        elif text:
            # Score the complete first field. Do not search explanations for a match.
            text = text.splitlines()[0].strip()
            text = re.sub(r'^(\*\*|`)([A-Z]|[0-9]+)\1$', r'\2', text)
        passed.append(info.get('finish') == 'stop' and text == expected)
    return passed


def _prompts(tok, length, thinking):
    def chat(text, think=thinking):
        return tok.render_chat_prompt([dict(role='user', content=text)],
                                      reasoning_effort='high' if think else 'off', enable_thinking=think)[1]
    short = chat('Implement a thread-safe Python job queue with deadlines, retries, cancellation, '
                 'priority ordering and statistics. Include a complete unit test suite and explain the design.')
    structured = chat('Generate a JSON array of 80 records. Each record must have index, sensor_id, '
                      'temperature, humidity, timestamp, and region. Use realistic values. No markdown.', False)
    prefix = 'Read the following log.\n'
    suffix = '\nWrite a Python parser for this log and include a complete set of unit tests.'
    sample = chat(prefix + suffix)
    anchor = tok.encode('Read the following log')
    offset = next(i + len(anchor) for i in range(len(sample)) if sample[i:i+len(anchor)] == anchor)
    data = tok.encode(''.join(f'\nSensor {k} value {(157*k)%8191}.' for k in range(length//4+1)))
    long = sample[:offset] + data[:length-len(sample)] + sample[offset:]
    if len(long) != length:
        raise ValueError('invalid long sample')
    reasoning = chat('Compare three designs for crash recovery in a distributed indexing service. '
                     'Explain the invariants, failure scenarios and cost of each design. Include '
                     'a worked example, test plan and deployment checklist in about 900 words.')
    return [(chat('Explain how a stack works in detail.'), thinking), (short, thinking),
            (structured, False), (reasoning, thinking), (long, thinking)]


def _timing(text):
    graphs = re.findall(r'captured the \d+-token window .*? in ([\d.]+) ms', text)
    stage = re.findall(r'\+ stage ([\d.]+)', text)
    if not stage:
        raise ValueError('missing native stage timing')
    return dict(graph_ms=sum(map(float, graphs)), stage_ms=float(stage[-1]))


def _timed_row(engine, ids, thinking, log, task, tok=None):
    # Only synthetic probes reach this method. EOS is a valid answer, not
    # evidence that a worker failed. Never pad output or time a partial sample.
    for attempt in range(3):
        mark = log.stat().st_size
        sample = dict(temperature=0 if task == 'structured' else .6,
                      seed=42 + attempt, top_p=.95, top_k=20)
        # The API supplies the end of reasoning and the user text. Without
        # them the probe silently disables phase tracking and code rows.
        options = {}
        if tok is not None:
            options['meter'] = PhaseMeter(thinking, tok.think_end_id, tok.eos_ids)
            options['prompt_tail_text'] = tok.decode(ids[-8192:])
        tokens = list(engine.generate(ids, _SAMPLE, sample, thinking_on=thinking, **options))
        info = engine.last_done
        if info.get('reused') or info.get('prompt_tokens') != len(ids):
            raise ValueError(f'{task}: reused or mismatched input')
        if info.get('finish') == 'stop' and len(tokens) < _SAMPLE:
            continue
        if (info.get('finish') != 'length' or len(set(tokens)) < 12
                or len(tokens) != _SAMPLE or info.get('produced') != _SAMPLE):
            raise ValueError(f'{task}: incomplete native sample')
        with log.open('rb') as f:
            f.seek(mark)
            timing = _timing(f.read().decode('utf8', errors='replace'))
        return dict(n=len(ids), output=len(tokens), task=task, retries=attempt,
                    digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                    prefill_ms=float(info['prompt_ms']), decode_ms=float(info['decode_ms']), **timing)
    raise ValueError(f'{task}: early EOS on all timing attempts')


def _measure(cfg, tok, prompts, log, deadline):
    from wizza_engine import WizzaEngineBridge
    # Flash Next does not enable timing in the serving process by default.
    engine = WizzaEngineBridge(dict(cfg, env=dict(cfg['env'], WIZZA_DECODE_TIMING='1')), log)
    engine.bind_code_rows(tok)
    done = threading.Event()
    free = [tune._probe_ram()[1]]
    if free[0] < _headroom(cfg, Path(__file__).resolve().parents[1]):
        raise RuntimeError('host RAM changed before worker load')
    def watch():
        while not done.wait(.25):
            free.append(tune._probe_ram()[1])
            if time.monotonic() >= deadline or free[-1] < _RAM_FLOOR:
                proc = engine.proc
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    return

    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        remaining = deadline - time.monotonic()
        if remaining < 5:
            raise TimeoutError('worker probe deadline')
        try:
            engine.start(ready_timeout_s=remaining)
        except Exception:
            if min(free) < _RAM_FLOOR:
                raise RuntimeError('RAM pressure during worker load') from None
            raise
        ids, thinking = prompts[0]
        list(engine.generate(ids, 24, dict(temperature=0, seed=42, top_p=.95, top_k=20),
                             thinking_on=thinking))
        checks = _quality(engine, tok, answer_field=thinking)
        rows = [_timed_row(engine, ids, think, log, task, tok if thinking else None)
                for task, (ids, think) in zip(_TASKS, prompts[1:], strict=True)]
        text = log.read_text('utf8', errors='replace')
        if cfg.get('_ple_reserve_gib') and 'PLE table locked in RAM' not in text:
            raise RuntimeError('PLE lock unavailable')
        native = decode.kernel_status(text)
        return dict(rows=rows, checks=checks, slots=native['slots'], free=min(free))
    finally:
        done.set()
        monitor.join()
        engine.stop()


def _reject(base, alt, length):
    # Per-pass safety guards. Small timing differences are evaluated across orders.
    for run in (base, alt):
        if (not math.isfinite(run['free']) or run['free'] < _RAM_FLOOR
                or type(run['slots']) is not int or run['slots'] <= 0
                or len(run['rows']) != len(_TASKS) or run['rows'][-1]['n'] != length
                or len(run['checks']) != len(_CHECKS) or any(type(v) is not bool for v in run['checks'])):
            return 'incomplete measurements'
    if sum(alt['checks']) < len(_CHECKS)-1:
        return 'multiple failed reference checks'
    for task, a, b in zip(_TASKS, base['rows'], alt['rows']):
        if a.get('task') != task or b.get('task') != task:
            return 'different tasks'
        if not 0 < a['n'] <= length or a['n'] != b['n']:
            return 'different inputs'
        for row in (a,b):
            if (not re.fullmatch('[a-f0-9]{64}', row['digest']) or row['output'] != _SAMPLE
                    or any(not math.isfinite(row[k]) or row[k] < 0
                           for k in ('decode_ms','prefill_ms','graph_ms','stage_ms'))
                    or min(row['decode_ms'],row['prefill_ms']) <= 0):
                return 'invalid timing or output'
        if (b['graph_ms'] > max(20, a['graph_ms'] * 1.25)
                or b['stage_ms'] > max(.5, a['stage_ms'] * 1.25)):
            return 'graph or staging regression'
        if (b['decode_ms'] > 1.20*a['decode_ms']
                or (b['prefill_ms'] > 1.20*a['prefill_ms'] + 20
                    and (task == 'long' or b['prefill_ms'] + b['decode_ms']
                         > 1.08*(a['prefill_ms'] + a['decode_ms'])))):
            return 'large single-task regression'
    return ''


def _decision(trials, length):
    if not isinstance(trials, list) or not 1 <= len(trials) <= 2:
        return False, 'no complete comparison'
    for base, alt in trials:
        reason = _reject(base, alt, length)
        if reason:
            return False, reason
    if len(trials) != 2:
        return False, 'missing reverse pass'

    def total(worker, keys, task=None, passes=trials):
        return sum(row[key] for pair in passes for i,row in enumerate(pair[worker]['rows'])
                   if task is None or task == i for key in keys)
    decode = ('decode_ms',)
    elapsed = ('decode_ms', 'prefill_ms')
    gain = 100 * (total(0,decode) / total(1,decode) - 1)
    detail = f'Allbits pooled decode {gain:+.1f}%'
    # A one-off miss can occur on either side of an A/B then B/A run.
    # Preserve the pass count for *each* question, not just the total score.
    counts = [[sum(pair[w]['checks'][i] for pair in trials)
               for i in range(len(_CHECKS))] for w in (0, 1)]
    if any(b < a for a,b in zip(*counts)):
        return False, f'lower reference accuracy · {detail}'
    for i, label in enumerate(_TASKS):
        if (total(1,decode,i) > 1.06*total(0,decode,i)
                or total(1,elapsed,i) > 1.08*total(0,elapsed,i)):
            return False, f'{label} regression · {detail}'
    if total(1,elapsed) > total(0,elapsed):
        return False, f'longer total time · {detail}'
    # Background work can perturb one pass. Require a majority of matched
    # decode wins if launch order reverses a result, and cap the worse pass.
    worst = max(total(1,decode,passes=[pair]) / total(0,decode,passes=[pair])
                for pair in trials)
    wins = sum(y['decode_ms'] < x['decode_ms'] for a,b in trials
               for x,y in zip(a['rows'],b['rows']))
    if worst > 1.05 or (worst > 1.02 and wins <= len(_TASKS)):
        return False, f'inconsistent passes · {detail}'
    if gain < 2:
        # A repeatable quality win can break a tie, never buy slower decode.
        if gain >= 0 and all(x == len(trials) for x in counts[1]) and 0 in counts[0]:
            return True, f'repeated reference advantage · {detail}'
        return False, f'insufficient gain · {detail}'
    return True, detail


def _lineup(pair, raw, report):
    # The Qwen4 host participates in the expert pool. Test room for that
    # thread on the same L3 domain. Keep Flash's independent Turbo schedule.
    alt = pair[1]
    args, hw = alt['args'], report.hardware
    if (not Path(alt['exe']).stem.startswith('wizza-engine')
            or hw.l3_cores < 3 or hw.is_hybrid_intel
            or decode._arg(args, '--pool-workers') != str(hw.l3_cores)
            or decode._arg(args, '--host-core') != 'last'
            or set(args).intersection(('--pool-affinity','--pool-cores','--no-host-worker','--pool-tasks'))
            or set(raw.get('args', ())).intersection(('--pool-workers','--host-core','--pool-affinity'))
            or any(k in os.environ or k in alt.get('env', {}) or k in raw.get('env', {}) for k in
                   ('WIZZA_POOL_WORKERS','WIZZA_POOL_CORES','WIZZA_HOST_CORE','WIZZA_ADA_SCHEDULE'))):
        return pair
    local = decode.variant(alt, 'locality')
    # Only vary the proposal cutoff when using the native default. The
    # target still verifies every draft and the sampler is unchanged.
    if (decode._arg(args,'--draft-conf') == '0.32' and decode._arg(raw.get('args', ()), '--draft-conf') in (None, '0.32')
            and '--draft-costs' not in args and '--draft-cap' in args):
        tune._set_arg(local['args'], '--draft-conf', '0.20')
    return (*pair, local)


def _can_lock(size):
    if os.name == 'nt':
        return True
    if sys.platform.startswith('linux'):
        try:
            import resource
            hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
            return hard == resource.RLIM_INFINITY or hard >= size
        except (ImportError, AttributeError, OSError, ValueError):
            return False
    return False


def _try_ram(candidate, raw, root, available):
    args = candidate['args']
    shard = decode._arg(args, '--ple-gguf')
    if (not shard or decode._arg(args, '--ple-io') not in ('mmap','direct')
            or (decode._arg(raw.get('args', ()), '--ple-io') not in (None, 'mmap')
                and not raw.get('_auto_ada'))
            or any(k in env for env in (os.environ, raw.get('env', {}), candidate['env'])
                   for k in ('WIZZA_PLE_IO', 'WIZZA_PLE_AUTO_RAM'))):
        return False
    path = root / shard
    try:
        if not path.is_file() or path.samefile(root / decode._arg(args, '--native')):
            return False
        size = path.stat().st_size
    except (OSError, TypeError):
        return False
    reserve = size / 2**30 + 2
    if not size or available < _headroom(candidate, root) + reserve or not _can_lock(size):
        return False
    candidate['_ple_reserve_gib'] = reserve
    tune._set_arg(args, '--ple-io', 'ram')
    return True


def _profiles(pair, raw, report, root, available):
    # A Linux VM may expose no L3 domains. PLE residency is independent of
    # topology. Never invent a CPU schedule when topology is unavailable.
    if not raw.get('_auto_ada') or len(pair) not in (2, 3):
        return pair
    local = pair[-1]
    args = local['args']
    if decode._arg(args, '--ple-io') not in ('mmap','direct'):
        return pair
    candidate = copy.deepcopy(local)
    if (len(pair) == 3 and decode._arg(args, '--ple-io') == 'mmap' and getattr(report, 'preset_kind', '') == 'focus'
            and decode._arg(args, '--draft-conf') == '0.20'
            and decode._arg(args, '--spec') == '8' and decode._arg(args, '--draft-cap') == '8'
            and 'IQ4_XS' in Path(decode._arg(args, '--native')).name.upper()
            and local.get('_df2_quant', 'Q4') == 'Q4'):
        gpu = report.hardware.device(report.primary_gpu_index)
        tune._stable_qwen4_schedule(candidate, gpu, root, [])
        if ('WIZZA_SPEC_FIXED_TABLE' in candidate['env']
                and 'WIZZA_SPEC_FIXED_TABLE' not in local['env']):
            _try_ram(candidate, raw, root, available)
            return (*pair, candidate)
    candidate = copy.deepcopy(local)
    if _try_ram(candidate, raw, root, available):
        candidate['_worker_label'] = 'Allbits-ram'
        return (*pair, candidate)
    return pair


_NAMES = ('Direct','Allbits','Allbits-host-local','Allbits-stable')


def _fastest(trials, length, count, names=_NAMES):
    if not isinstance(trials, list) or not trials or any(len(t) != count for t in trials):
        return 0, 'worker count mismatch'
    winners, reasons = [], []
    for i in range(1, count):
        matched = [[t[0], t[i]] for t in trials]
        win, why = _decision(matched, length)
        reasons.append(names[i] + ' ' + why.replace('Allbits pooled decode', 'pooled decode'))
        if win:
            winners.append((sum(row['decode_ms'] for t in trials for row in t[i]['rows']), i))
    # An optional schedule must preserve the reference checks passed by
    # the winning ordinary worker as well as Direct.
    # A topology-free RAM trial can be the third profile.
    if count == 3 and {i for _, i in winners} == {1, 2}:
        if any(sum(t[2]['checks'][j] for t in trials) < sum(t[1]['checks'][j] for t in trials)
               for j in range(len(_CHECKS))):
            winners = [entry for entry in winners if entry[1] != 2]
    ordinary = [entry for entry in winners if entry[1] < 3]
    if ordinary and any(i == 3 for _, i in winners):
        ref = min(ordinary)[1]
        if any(sum(t[3]['checks'][j] for t in trials) < sum(t[ref]['checks'][j] for t in trials)
               for j in range(len(_CHECKS))):
            reasons.append('stable schedule failed incumbent check')
            winners = ordinary
    idx = min(winners)[1] if winners else 0
    return idx, ' | '.join(reasons)


def _compare(pair, root, length, emit):
    from wizza_tokenizer import WizzaTokenizer
    tok = WizzaTokenizer(root / pair[0]['tokenizer'])
    thinking = not Path(pair[0]['exe']).stem.startswith('wizza-flashnext')
    prompts = _prompts(tok, length, thinking)
    # Slow mounted GGUF files can take minutes per load on WSL. Budget
    # for both orders, without changing a single serving or probe token.
    deadline = time.monotonic() + (max(720, 2 * len(pair) * 360)
                                   if sys.platform.startswith('linux') else 720)
    trials = []
    with tempfile.TemporaryDirectory(prefix='wizza-worker-') as tmp:
        for reverse in (False, True):
            order = range(len(pair))
            runs = [None] * len(pair)
            for i in (reversed(order) if reverse else order):
                cfg = pair[i]
                name = cfg.get('_worker_label', _NAMES[i])
                emit(f'AutoTune {name} · code / JSON / reasoning / {length:,} tokens · pass {len(trials)+1}')
                log = Path(tmp)/f'{len(trials)}-{name}.log'
                try:
                    runs[i] = _measure(cfg, tok, prompts, log, deadline)
                except (RuntimeError, OSError, ValueError) as exc:
                    # A failed optional memory placement must not discard
                    # successful Direct and Allbits measurements.
                    if (i != 3 and not cfg.get('_ple_reserve_gib')) or time.monotonic() >= deadline:
                        raise
                    emit(f'AutoTune skipped {name} ({exc})')
                    runs.pop()
                    for previous in trials:
                        previous.pop()
                    pair = pair[:i]
                    continue
                emit(f"{name} · " + ' / '.join(
                    f"{_SAMPLE*1000/r['decode_ms']:.1f} tok/s" for r in runs[i]['rows'])
                    + f" · EOS retries {sum(r.get('retries', 0) for r in runs[i]['rows'])}"
                    + f" · checks {sum(runs[i]['checks'])}/{len(_CHECKS)} · min RAM {runs[i]['free']:.1f} GiB · {runs[i]['slots']} slots")
            trials.append(runs)
            if all(_reject(runs[0], contender, length) for contender in runs[1:]):
                break
    return trials


def select(cfg, raw, report, root, emit):
    choice = Choice(cfg)
    try:
        pair = _pair(cfg, raw, report, root)
        if not pair:
            return choice
        base, alt = pair
        choice = Choice(base)
        args, hw = base['args'], report.hardware
        length = _length(args)
        ple = decode._arg(args, '--ple-io')
        gpu = hw.device(report.primary_gpu_index)
        available = min(hw.ram_avail_gib, tune._probe_ram()[1])
        required = _headroom(base, root)
        if (length < 4096 or available < required or gpu.vram_free_mib < 3072
                or '--resident-experts' in args or ple not in ('direct','ram','mmap')
                or base['env'].get('WIZZA_DECODE_TIMING') == '0'):
            emit(f'AutoTune Direct · constrained plan · PLE {ple} · RAM {available:.1f} GiB · probe needs {required:.1f} GiB')
            return choice
        pair = _profiles(_lineup(pair, raw, report), raw, report, root, available)
        path = _path(pair, report, root, length)
        record = None
        # WSL reads host timestamps on mounted Windows drives. Small clock
        # differences must not invalidate a new decision or its retry cooldown.
        age = time.time() - path.stat().st_mtime if path.is_file() else None
        if age is not None and -5 <= age < 7*86400:
            if path.stat().st_size > 32768:
                raise ValueError('invalid worker cache size')
            record = json.loads(path.read_bytes())
            if record.get('key') != path.stem:
                raise ValueError('invalid worker cache key')
        if record and record.get('failed') and age < 300:
            msg = 'AutoTune Direct · recent calibration failure · retry after cooldown'
            report.changes.append(msg)
            emit(msg)
            return choice
        if record and not record.get('failed'):
            trials = record.get('trials', [])
            source = 'cached'
        else:
            try:
                trials = _compare(pair, root, length, emit)
            except Exception as exc:
                report.warnings.append(f'Worker measurement failed: {exc}')
                emit(f'AutoTune Direct · probe incomplete ({exc})')
                decode._write(path, dict(key=path.stem, failed=True))
                return choice
            if (len(pair) > 2 and trials and all(len(t) == len(pair) - 1 for t in trials)
                    and (len(pair) == 4 or pair[-1].get('_ple_reserve_gib'))):
                pair = pair[:-1]  # Partial lineup is valid only for this boot.
            elif len(trials) == 2 or (len(trials) == 1 and len(trials[0]) == len(pair) and all(
                    _reject(trials[0][0], candidate, length) for candidate in trials[0][1:])):
                decode._write(path, dict(key=path.stem, trials=trials))
            source = 'measured'
        names = tuple(plan.get('_worker_label', _NAMES[i]) for i, plan in enumerate(pair))
        idx, reason = _fastest(trials, length, len(pair), names)
        name = 'Allbits' if idx else 'Direct'
        if idx >= 2:
            if tune._probe_ram()[1] < _headroom(pair[idx], root):
                emit('AutoTune Direct · RAM changed since calibration')
                return choice
            ple = decode._arg(pair[idx]['args'], '--ple-io')
            label = pair[idx].get('_worker_label', _NAMES[idx])
            reason = f'selected {label} · ' + reason
        msg = f'AutoTune {name} · {source} · PLE {ple} · code / JSON / reasoning / {length:,} tokens · {reason}'
        report.changes.append(msg)
        emit(msg)
        if idx:
            if idx >= 2:
                report.ple_io = ple
                workers = decode._arg(pair[idx]['args'], '--pool-workers')
                if workers:
                    report.pool_workers = int(workers)
            return Choice(pair[idx], base, path)
    except Exception as exc:
        report.warnings.append(f'Native worker calibration skipped: {exc}')
        emit(f"AutoTune retaining {Path(choice.config['exe']).name} · {exc}")
    return choice
