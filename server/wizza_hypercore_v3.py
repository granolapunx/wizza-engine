"""HyperCore v3. Keep the selected worker unless a matched, exact trial wins."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import wizza_worker_tune as w

arg = w.decode._arg


def _worker(base, root, cc=None):
    # Installed sidecar, or a source build which already contains both paths.
    current = Path(base['exe'])
    side = current.with_name(current.stem + '-v3' + current.suffix)
    local=current.parent/'v3'/f'sm{cc}'/side.name
    for path in (local, side, current):
        if not (root/path).is_file():
            continue
        caps=w.q4.pack_features(root/path)
        if 'hypercore-v3' not in caps:
            continue
        # Avoid using a narrower worker on mixed-quant packs.
        if path != current and not w.q4.pack_features(root/current).issubset(caps):
            continue
        return str(path)
    return None


def plans(base, worker, raw, available, root):
    args = base['args']
    controlled = set(os.environ) | set(base.get('env', {})) | set(raw.get('env', {}))
    if controlled.intersection(('WIZZA_V3_UNION','WIZZA_V3_PREFETCH','WIZZA_V3_KV')):
        return []
    def arm(name, flags):
        p = copy.deepcopy(base)
        p['exe'] = worker
        p['_worker_label'] = name
        p['env'].update(WIZZA_V3_UNION='1', **flags)
        return p
    result = [arm('Union', {})]
    if (not controlled.intersection(('WIZZA_PF_HISTORY','WIZZA_PF','WIZZA_L3_PF','WIZZA_POOL_STATIC','WIZZA_L3_PF_TOP'))
            and '--no-pool' not in args and int(arg(args, '--pool-workers') or 0) > 1):
        result.append(arm('Union+Prefetch', dict(WIZZA_V3_PREFETCH='1', WIZZA_L3_PF='1',
                        WIZZA_L3_PF_TOP='2', WIZZA_PF_HISTORY='1', WIZZA_PF='1')))
    ctx = int(arg(args,'--max-context') or 0)
    # A fully resident long prefix can still be faster. Include the real
    # spill region in both arms; never shorten serving context or change KV dtype.
    resident = int(arg(args, '--kv-resident') or 0)
    size = resident or 24576
    reserve = 0 if resident else 2 + ctx * 16384 / 2**30
    if (ctx >= size+8192 and size<=98304 and '--kv-resident' not in raw.get('args',())
            and 'WIZZA_KV_GROW' not in controlled and 'WIZZA_KV_EARLY_PF' not in os.environ
            and base['env'].get('WIZZA_KV_EARLY_PF','1') == '1'
            and available >= w._headroom(base, root)+reserve
            and Path(base['exe']).stem.startswith('wizza-engine')):
        p = arm('Union+KV', dict(WIZZA_V3_KV='1',WIZZA_KV_EARLY_PF='1'))
        if not resident:
            if '--kv-grow' in p['args']:
                p['args'].remove('--kv-grow')
            w.tune._set_arg(p['args'],'--kv-resident',str(size))
        p['_v3_reserve'] = reserve
        result.append(p)
        if len(result)==3:
            both=copy.deepcopy(p)
            both['_worker_label']='Union+Prefetch+KV'
            both['env'].update(result[1]['env'])
            result.append(both)
    return result


def _matched(a,b):
    return (len(a['checks'])==len(w._CHECKS) and a['checks']==b['checks'] and all(a['checks'])
            and len(a['rows'])==len(b['rows'])==len(w._TASKS)
            and all(x['digest']==y['digest'] and x['retries']==y['retries']
                    for x,y in zip(a['rows'],b['rows'])))


def choose(pairs, length):
    # In addition to v2's safety and consistency tests, compare every generated
    # token in every matched sample. A different EOS retry is not a fair pair.
    if len(pairs)!=2 or any(len(pair)!=2 for pair in pairs):
        return False, 'missing comparison'
    for a,b in pairs:
        if a['checks']!=b['checks'] or not all(a['checks']):
            return False, 'reference mismatch'
        if any(x['digest']!=y['digest'] or x['retries']!=y['retries']
               for x,y in zip(a['rows'],b['rows'])):
            return False, 'token mismatch'
    ok, reason=w._decision(pairs,length)
    return ok,reason.replace('Allbits pooled','pooled')


def _compare(base, candidates, root, length, emit):
    from wizza_tokenizer import WizzaTokenizer
    tok = WizzaTokenizer(root/base['tokenizer'])
    prompts = w._prompts(tok,length,not Path(base['exe']).stem.startswith('wizza-flashnext'))
    results={}
    reference=[]
    deadline=time.monotonic() + (1800 if sys.platform.startswith('linux') else 720)
    with tempfile.TemporaryDirectory(prefix='wizza-v3-') as folder:
        def measure(p, i):
            label=p.get('_worker_label','baseline') if p is not base else 'baseline'
            emit(f'HyperCore v3 {label} · pass {i} · {length:,} input')
            log=Path(folder)/f'{label}-{i}.log'
            if w.tune._probe_ram()[1] < w._headroom(p,root)+p.get('_v3_reserve',0):
                raise RuntimeError('RAM headroom changed')
            r=w._measure(p,tok,prompts,log,deadline)
            text=log.read_text('utf8',errors='replace')
            if p['env'].get('WIZZA_V3_PREFETCH') and 'cross-layer expert hints enabled' not in text:
                raise RuntimeError('expert pool not eligible')
            if p['env'].get('WIZZA_V3_KV') and ('early KV prefetch on' not in text or 'OVERFLOW' in text):
                raise RuntimeError('streaming inactive or overflow')
            if 'OVERFLOW' in text:
                raise RuntimeError('KV overflow')
            r['transition_stats']=[line for line in text.splitlines() if 'wizza v3: transition hits ' in line][-2:]
            r['stream_stats']=[line[:200] for line in text.splitlines() if 'serve: KV streaming:' in line][-1:]
            emit(f"HyperCore v3 {label} · {sum(x['output'] for x in r['rows'])*1000/sum(x['decode_ms'] for x in r['rows']):.2f} tok/s · checks {sum(r['checks'])}/{len(r['checks'])}")
            return r

        reference.append(measure(base,1))
        for p in candidates:
            label=p['_worker_label']
            try:
                first=measure(p,1)
                results[label]=[first]
                # A reverse pass cannot repair even a single mismatched token.
                if not _matched(reference[0],first):
                    emit(f'HyperCore v3 {label} · first pass failed token or reference check')

            except (OSError,RuntimeError,ValueError) as exc:
                emit(f'HyperCore v3 {label} skipped ({exc})')
        for p in reversed(candidates):
            label=p['_worker_label']
            if label not in results or not _matched(reference[0],results[label][0]):
                continue
            try:
                results[label].append(measure(p,2))
            except (OSError,RuntimeError,ValueError) as exc:
                emit(f'HyperCore v3 {label} skipped ({exc})')
                del results[label]
        if any(len(r)==2 for r in results.values()):
            reference.append(measure(base,2))
    return dict(reference=reference,results=results)


class Trial(w.Choice):
    def __init__(self, p, prior, path):
        super().__init__(p, prior.config, path)
        self.prior=prior

    def restore(self, report, emit):
        try:
            w.decode._write(self.path,dict(failed=True))
        except OSError:
            pass
        if self.config is self.prior.config:
            return self.prior.restore(report,emit)
        self.config=self.prior.config
        self.fallback=self.prior.fallback
        self.path=self.prior.path
        emit('HyperCore v3 start failed · restored original worker')
        return self.config


def select(prior, raw, report, root, emit):
    base=prior.config
    try:
        env=base.get('env',{})
        args=base.get('args',())
        if (not report.enabled or report.multi_gpu_indices or not raw.get('_auto_ada')
                or base.get('_auto_remote') or arg(args,'--draft')!='dflash2'
                or 'WIZZA_DETERMINISTIC' in os.environ or 'WIZZA_DETERMINISTIC' in env
                or '--deterministic' in args or '--resident-experts' in args
                or not Path(base.get('exe','')).stem.startswith(('wizza-engine','wizza-flashnext'))
                or os.getenv('WIZZA_RTX_MODE',env.get('WIZZA_RTX_MODE','auto')) not in ('auto','trial')
                or any(os.getenv(k,env.get(k))=='0' for k in ('WIZZA_HYPERCORE_V3',
                       'WIZZA_CALIBRATION','WIZZA_WORKER_TUNE','WIZZA_ADAPTIVE_DECODE'))):
            return prior
        gpu=report.hardware.device(report.primary_gpu_index)
        if not gpu or gpu.is_uma or gpu.cc<75 or gpu.vram_free_mib<3072:
            return prior
        worker=_worker(base,root,gpu.cc)
        if not worker:
            return prior
        available=min(report.hardware.ram_avail_gib,w.tune._probe_ram()[1])
        if available<w._headroom(base,root) or w._length(args)<4096:
            return prior
        candidates=plans(base,worker,raw,available,root)
        if not candidates:
            return prior
        length=max(w._length(p['args']) for p in candidates)
        ident=[w.draft._key(base,report,root,{}),w.draft.fingerprint(root/worker),
               w.draft.fingerprint(Path(__file__)),w.draft.fingerprint(Path(w.__file__)),
               [(p['_worker_label'],p['args'],p['env']) for p in candidates],length]
        key=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:24]
        path=root/'cache'/'autotune'/f'v3-{key}.json'
        data=None
        if path.is_file() and path.stat().st_size<65536:
            age=time.time()-path.stat().st_mtime
            if -5<=age<7*86400:
                data=json.loads(path.read_bytes())
                if data.get('failed') and age<300:
                    return prior
                if data.get('key')!=key:
                    data=None
        source='cached' if data else 'measured'
        if data is None:
            data=_compare(base,candidates,root,length,emit)
            w.decode._write(path,dict(data,key=key) if data['results'] else dict(failed=True))
        best=None
        for p in candidates:
            name=p['_worker_label']
            rows=data['results'].get(name,[])
            if len(rows)==1:
                emit(f'HyperCore v3 {name} · rejected on first pass')
                continue
            pairs=list(zip(data['reference'],rows,strict=True)) if rows else []
            ok,why=choose(pairs,length)
            emit(f'HyperCore v3 {name} · {why}')
            if ok:
                ms=sum(row['decode_ms'] for run in rows for row in run['rows'])
                if best is None or ms<best[0]:
                    best=(ms,p)
        if best and w.tune._probe_ram()[1] >= w._headroom(best[1],root)+best[1].get('_v3_reserve',0):
            p=best[1]
            msg=f"HyperCore v3 · {source} · {p['_worker_label']} · KV resident {arg(p['args'],'--kv-resident') or 'default'}"
            report.changes.append(msg)
            emit(msg)
            return Trial(p,prior,path)
        emit('HyperCore v3 · retained baseline')
    except Exception as exc:
        emit(f'HyperCore v3 · retained baseline ({exc})')
    return prior
