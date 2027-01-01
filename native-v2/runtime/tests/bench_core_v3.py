"""Core v3 reproducible local bench. One cold server per independent task.

Example:
 python native-v2/runtime/tests/bench_core_v3.py --prompts prompts.json \
     --model qwen4 262144 path/to/first.gguf --output result_dir --tasks json64
Use fresh directories. No changes to installed binaries or the running server.
A model argument can be given for each of qwen4, flashnext, muse and nemo.
The optional native mode tests a staging tree supplied by --native-root.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import time
from urllib import request, error

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("qwen4", "flashnext", "muse", "nemo")
TASKS = {"json64": "Structured JSON", "coding": "Coding", "math": "Math",
         "writing": "Writing", "reasoning": "Reasoning", "explanation": "Explanation",
         "long": "Long prompt", "prefill4k": "Prefill 4K", "turns": "Multi-turn"}
BUDGET = 131072


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def file_id(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate keys")
    return dict(pairs)


def score(answer):
    try:
        data = json.loads(answer, object_pairs_hook=unique)
    except (ValueError, TypeError):
        return 0
    if type(data) is not list or len(data) != 64:
        return 0
    ok = 0
    for i, got in enumerate(data, 1):
        j = (i-1) % 4
        want = dict(id=i, node=f"gpu-{i:02}", region=("us-east","eu-west","ap-south","us-west")[j],
                    vram_gb=(12,16,24,32)[j], active=i%2 == 1, latency_ms=i*3)
        ok += json.dumps(got) == json.dumps(want)
    return ok


def fixtures(path):
    tasks = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique):
        key = row["task"]
        if key in tasks:
            raise ValueError("duplicate task " + key)
        sha = digest(json.dumps(row["messages"], ensure_ascii=False))
        if row["messages_sha256"] != sha:
            raise ValueError("prompt identity changed " + key)
        tasks[key] = row
    return tasks


def write(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


def call(url, body=None, timeout=10):
    req = request.Request(url, data=json.dumps(body).encode() if body else None,
                          headers={"Content-Type": "application/json"})
    with request.build_opener(request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def host(model, context, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable,"-B","-u","-X","utf8","server/wizza_server.py",
               "--model",str(model),"--host","127.0.0.1","--port",str(port),
               "--context-cap",str(context),"--owner-fd","0"]
    with log.open("xb") as stream:
        start = time.monotonic()
        env = dict(os.environ, PYTHONUTF8="1", WIZZA_COLOR="0", WIZZA_RUNTIME_HOST="1")
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=stream, stderr=stream, env=env)
        try:
            while proc.poll() is None and time.monotonic() - start < 360:
                try:
                    identity = call(url+"/v1/models", timeout=2)["data"][0]["id"]
                    break
                except (error.URLError, TimeoutError, IndexError, KeyError):
                    time.sleep(.3)
            else:
                raise RuntimeError(f"host failed to boot, see {log}")
            yield url, identity, time.monotonic() - start
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=15)


def cuda_headroom():
    """Query the current thread's CUDA context. Never select a device."""
    import ctypes as ct
    try:
        drv = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        dev = ct.c_int()
        free, total = ct.c_size_t(), ct.c_size_t()
        rc = drv.cuCtxGetDevice(ct.byref(dev))
        if rc:
            return {"error": f"cuCtxGetDevice returned {rc}"}
        rc = drv.cuMemGetInfo_v2(ct.byref(free), ct.byref(total))
        if rc or not total.value or free.value > total.value:
            return {"error": f"invalid cuMemGetInfo_v2 sample (status {rc})"}
        return {"device": dev.value, "free_bytes": free.value, "total_bytes": total.value}
    except (AttributeError, OSError) as exc:
        return {"error": str(exc)}


def check_headroom(folder, samples, phase, minimum, snapshot):
    """Record samples outside the timed region, even for failed preflights."""
    samples[phase] = snapshot
    issue = snapshot.get("error")
    if not issue and minimum:
        if snapshot["free_bytes"] < minimum * (1 << 20):
            issue = f"free {snapshot['free_bytes'] >> 20} MiB below {minimum} MiB"
        elif snapshot["device"] != samples["loaded"]["device"]:
            issue = "CUDA device changed during the run"
    eligible = not (minimum and issue)
    write(folder / "headroom.json", dict(minimum_mib=minimum, samples=samples,
          eligible=eligible, reason=issue))
    if not eligible:
        print(f"Benchmark excluded at {phase}. {issue}", flush=True)
    return eligible


def native_layout(path, flags):
    """Boot choices can drift between launches even with identical flags."""
    text = path.read_text(encoding="utf8",errors="replace") if path.is_file() else ""
    def match(pattern):
        m = re.search(pattern,text)
        return m.group(1) if m else None
    ram = match(r"RAM experts=([^\r\n]+)")
    if not ram and flags.get("WIZZA_Q4_RAM","").startswith("0"):
        ram = "manual mmap (no expert prefetch)"
    return dict(ram=ram, kv=match(r"Target KV ([^\r\n]+)"),
                slots=match(r"expert_slots=(\d+/\d+ fixed=\d+ elastic=\d+)"),
                workers=match(r"Expert workers: ([^\r\n]+)"),
                qsa=match(r"AutoTune QSA (\w+)"),
                hc=match(r"HC (\w+) active"))


def match_layout(actual, reference, family):
    path = reference / "environment.json"
    flags = json.loads(path.read_text(encoding="utf8"))["flags"]
    old = native_layout(reference/family/actual["task"]/(family+".log"),flags)
    layout = actual["layout"]
    required = ("ram","kv","slots","workers")
    missing = [k for k in required if not old[k] or not layout[k]]
    changed = [k for k in old if old[k]!=layout[k]]
    if missing or changed:
        raise ValueError(f"Unmatched native layout. Missing {missing}, changed {changed}. "
                         f"Reference {old}, observed {layout}")


def read_prefill_profile(path):
    # A wide prompt may contain several chunks. These are overlapping
    # intervals: do not sum GPU work with DMA or host waits.
    totals = {}
    for line in path.read_text(encoding="utf8",errors="replace").splitlines():
        if "[wizza] prefill profile:" not in line:
            continue
        for field, ms in re.findall(r"([a-z_]+)=([0-9.]+)ms",line):
            totals[field] = round(totals.get(field,0.)+float(ms),4)
    return totals or None


@contextmanager
def capture_stderr(path):
    # The benchmark is a single-model CLI process. Restore fd2 even on
    # cancellation so a Python exception remains visible to the caller.
    with path.open("xb") as f:
        sys.stderr.flush()
        saved=os.dup(2)
        try:
            os.dup2(f.fileno(),2)
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved,2)
            os.close(saved)


def task_messages(name, prompts):
    if name == "turns":
        return [{"role":"user","content":"Remember the code tangerine-713. Reply only OK."}], 0.
    if name == "prefill4k" and TASKS[name] not in prompts:
        # Input lengths vary with the model tokenizer. Always report actual counts.
        text = "Record 17. The server is online.\n" * 450
        return [{"role":"user","content":text+"The final code is 4317. Return only the final code."}], 0.
    row = prompts[TASKS[name]]
    return row["messages"], row["temperature"]


def run_host(family, ctx, model, name, prompts, out):
    rows = []
    messages, temp = task_messages(name, prompts)
    with host(model,ctx,out.with_suffix(".log")) as (url, identity, boot):
        for turn in range(2 if name == "turns" else 1):
            body = dict(model=identity, messages=messages, reasoning_effort="high", stream=False,
                        top_k=20, top_p=.95, seed=42, temperature=temp, max_tokens=BUDGET)
            before = time.perf_counter()
            reply = call(url+"/v1/chat/completions", body, timeout=None)
            elapsed = time.perf_counter()-before
            choice = reply["choices"][0]
            answer = choice["message"]["content"] or ""
            h = call(url+"/api/wizza/telemetry")["hypercore"]
            last = h["recent_requests"][-1]
            row = dict(family=family, model=identity, requested_context=ctx,
                       actual_context=h.get("host_plan",{}).get("allocated_context"),
                       task=name, turn=turn+1, boot_s=boot, wall_s=elapsed,
                       prompt_sha256=digest(json.dumps(messages,ensure_ascii=False)),
                       settings={k:v for k,v in body.items() if k!="messages"},
                       answer_sha256=digest(answer), answer=answer, finish=choice["finish_reason"],
                       usage=reply.get("usage"), request=last, draft=h.get("draft_enabled"),
                       execution=h.get("host_performance",{}).get("execution"))
            if name=="json64":
                row["score"] = score(answer)
            elif name=="turns":
                row["recall_ok"] = answer.strip()==("OK" if turn==0 else "tangerine-713")
            elif name=="prefill4k" and TASKS[name] not in prompts:
                row["recall_ok"] = answer.strip()=="4317"
            row["complete"] = (row["finish"]=="stop" and bool(answer.strip()) and
                               (turn>0 or last["reused"]==0) and row.get("score",64)==64 and
                               row.get("recall_ok",True) and row["actual_context"]==ctx)
            rows.append(row)
            write(out, rows)
            print(family, name, turn+1, last["prompt_read"], last["decode_tok_s"], row["complete"], flush=True)
            messages = messages + [{"role":"assistant","content":answer},
                                   {"role":"user","content":"Return only the code I asked you to remember."}]
    wide=read_prefill_profile(out.with_suffix(".log"))
    if wide:
        write(out.with_suffix(".prefill.json"),wide)
    return all(row["complete"] for row in rows)

def run_native(args, family, ctx, model, name, prompts, out):
    """Load the staged binaries by absolute path. Keep diagnostics in this run's folder."""
    if family not in ("qwen4","flashnext") or name == "turns":
        raise ValueError("use the host for multi-turn and for Muse or Nemo")
    import threading
    sys.path[:0] = [str(ROOT/p) for p in ("native-v2/qwen4","native-v2/runtime/python","server","tools")]
    import qwen4_native_decoder as q
    from wizza_execution import Execution
    ext = ".dll" if os.name == "nt" else ".so"
    lib = args.native_root / "bin/qwen4-native-v2" / ("qwen4-pipeline"+ext)
    core = args.native_root / "bin/wizza-runtime-v2" / ("wizza_runtime"+ext)
    q.NATIVE_REL = lib
    assets = {}
    baseline = None
    if args.assets:
        baseline = json.loads(args.assets.read_text(encoding="utf-8-sig"))[family]
        if model.parent.name != baseline["folder"] or ctx!=baseline["context"]:
            raise ValueError("model folder or context differs from the fixture")
        for key in baseline["assets"]:
            part=Path(key)
            path=(model.parent.parent/part).resolve()
            if not path.is_relative_to(model.parent.parent) or part.name in assets:
                raise ValueError("unexpected asset path")
            assets[part.name]=path
    paths = [assets.get(n) for n in ("expert-profile.bin","dflash2-q4.pack","draft_vocab.bin")]
    if not all(p and p.is_file() for p in paths):
        raise ValueError("provide --assets baselines.json with the profile, draft pack and vocab")
    pack = model.parent/"pack"
    if not (pack/"dense.bin").is_file():
        raise FileNotFoundError(pack/"dense.bin")
    settings = {"temperature":task_messages(name,prompts)[1], "top_k":20, "top_p":.95, "seed":42}
    row = dict(task=name, family=family, context=ctx, model=str(model), settings=settings,
               max_tokens=BUDGET, library_sha256=file_id(lib), core_sha256=file_id(core),
               asset_sha256={p.name:file_id(p) for p in paths + [pack/"index.txt"]},
               prompt_sha256=digest(json.dumps(task_messages(name,prompts)[0],ensure_ascii=False)))
    locks = {Path(key).name:value for key,value in baseline["assets"].items()}
    for key, value in baseline.get("pack",{}).get("index_sha256",{}).items():
        if Path(key).name!=key:
            raise ValueError("invalid pack file")
        locks[key]=value
        if key not in row["asset_sha256"]:
            row["asset_sha256"][key]=file_id(pack/key)
    if any(row["asset_sha256"].get(key)!=value for key,value in locks.items()):
        raise ValueError("draft assets or pack index changed")
    if args.learn_from:
        import shutil
        import qwen4_routes
        if os.getenv("WIZZA_Q4_LEARN")!="1":
            raise ValueError("enable WIZZA_Q4_LEARN to test a recorded route profile")
        source=qwen4_routes.cache_name(args.learn_from,model,pack)
        counts=qwen4_routes.load(source,baseline["pack"]["n_layers"],baseline["pack"]["n_expert"])
        cache=out.parent/"expert-profiles"
        cache.mkdir()
        shutil.copyfile(source,cache/source.name)
        row["warm_routes"]=dict(sha256=file_id(source),observations=sum(counts))
    start = time.perf_counter()
    decoder = q.Qwen4Decoder(model,ctx,pack_dir=pack,expert_profile=paths[0],draft_pack=paths[1],
                            draft_vocab=paths[2],log_dir=out.parent)
    engine = None
    try:
        engine = Execution(decoder,3 if family=="qwen4" else 4,args.native_root)
        decoder.tune_verify = not args.fixed
        row["boot_s"] = time.perf_counter()-start
        row["layout"] = native_layout(out.parent/(family+".log"),os.environ)
        samples = {}
        if not check_headroom(out.parent, samples, "loaded", args.min_free_mib, cuda_headroom()):
            return False
        if args.match_layout:
            match_layout(row,args.match_layout,family)
        text = q.format_qwen4_chat(task_messages(name,prompts)[0],reasoning_effort="high",
                                   direct_answer=False,family=family)
        ids = decoder.tok.encode(text)
        if name == "prefill4k" and TASKS[name] not in prompts:
            # Target exactly 4096 formatted IDs. Do not truncate user messages.
            # The fill is valid user content, with a recall code at the end.
            def format_fill(n):
                msg = [{"role":"user","content":" data"*n+" End. Return only the final code 4317."}]
                return msg, decoder.tok.encode(q.format_qwen4_chat(msg,reasoning_effort="high",
                                               direct_answer=False,family=family))
            fill=4096-len(format_fill(0)[1])
            for _ in range(8):
                msg, ids = format_fill(fill)
                if len(ids)==4096:
                    break
                fill+=4096-len(ids)
            if len(ids)!=4096:
                raise ValueError("cannot create exact 4096 input on this tokenizer")
            row["prompt_sha256"]=digest(json.dumps(msg,ensure_ascii=False))
        if name != "prefill4k":
            exact = dict(length=len(ids), ids_sha256=digest(str(ids)))
            if exact not in baseline["prompts"]:
                raise ValueError("prompt token ids differ from the reference")
        engine.begin()
        start = time.perf_counter()
        gen = decoder.tokens(ids, settings, max_tokens=BUDGET, cancel_ev=threading.Event())
        try:
            tokens = list(gen)
        finally:
            gen.close()
        elapsed = time.perf_counter()-start
        stats = engine.end()
        row["eligible"] = check_headroom(out.parent, samples, "finished",
                                         args.min_free_mib, cuda_headroom())
        answer = decoder.tok.decode(tokens).rsplit("</think>",1)[-1].strip()
        result = score(answer) if name == "json64" else None
        dec_time = elapsed-decoder.ttft
        row.update(input=len(ids), output=len(tokens), ttft=decoder.ttft, elapsed=elapsed,
                   decode=(len(tokens)-1)/dec_time if dec_time>0 else 0., stats=stats,
                   sequence_sha=digest(str(tokens)), answer_sha256=digest(answer), answer=answer,
                   verify=decoder.verify_batches, accepted=decoder.accepted, score=result,
                   finish=decoder.finish, reused=decoder.reused,
                   native_sampled=getattr(decoder,"sampled_windows_v2",0))
        if name=="prefill4k" and TASKS[name] not in prompts:
            row["recall_ok"]=answer.strip()=="4317"
        row["complete"] = (bool(answer) and row.get("recall_ok",True) and decoder.finish=="stop" and not decoder.reused and
                           not stats["failures"] and not stats["violations"] and
                           (name!="json64" or result==64))
        write(out,row)
        print(family,name,row["decode"],row["score"],row["finish"],row["native_sampled"],flush=True)
        return row["complete"] and row["eligible"]
    finally:
        if engine is not None:
            engine.close()
        decoder.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", required=True, type=Path)
    p.add_argument("--model", action="append", nargs=3, required=True, metavar=("FAMILY","CTX","GGUF"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=["json64"])
    p.add_argument("--native-root", type=lambda x:Path(x).resolve())
    p.add_argument("--assets", type=Path)
    p.add_argument("--match-layout",type=Path,help="fail before decoding if the native placement differs from this prior output directory")
    p.add_argument("--learn-from", type=Path, help="native only, copy a prior expert-profiles directory by model identity")
    p.add_argument("--fixed", action="store_true", help="disable native verify tuning in controlled A/B only")
    p.add_argument("--min-free-mib", type=int, default=0,
                   help="native CUDA headroom floor after load and at completion (0 records only)")
    args = p.parse_args()
    if args.min_free_mib < 0:
        p.error("--min-free-mib must be nonnegative")
    if (args.fixed or args.learn_from or args.match_layout or args.min_free_mib) and not args.native_root:
        p.error("--fixed, --learn-from, --match-layout and --min-free-mib are native-only controls")
    prompts = fixtures(args.prompts)
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.free",
                                       "--format=csv"],text=True,timeout=10)
    except (OSError,subprocess.SubprocessError):
        gpu = None
    write(args.output/"environment.json",dict(os=platform.platform(),cpu=platform.processor(),
          gpu=gpu,python=sys.version,fixed=args.fixed,min_free_mib=args.min_free_mib,fixture_sha256=file_id(args.prompts),
          flags={k:v for k,v in os.environ.items() if k.startswith(("WIZZA_Q4_","WIZZA_CPU_"))}))
    complete = True
    for family, ctx, target in args.model:
        model = Path(target).resolve(strict=True)
        if family not in FAMILIES or model.suffix.lower()!=".gguf" or int(ctx)<1:
            p.error("expected family, context and GGUF")
        for name in args.tasks:
            folder = args.output/family/name
            folder.mkdir(parents=True,exist_ok=False)
            params = family,int(ctx),model,name,prompts,folder/"data.json"
            if args.native_root:
                if os.getenv("WIZZA_Q4_PREFILL_PROFILE")=="1":
                    log = folder/"stages.log"
                    with capture_stderr(log):
                        complete &= run_native(args,*params)
                    wide = read_prefill_profile(log)
                    if wide:
                        write(folder/"prefill.json",wide)
                else:
                    complete &= run_native(args,*params)
            else:
                complete &= run_host(*params)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
