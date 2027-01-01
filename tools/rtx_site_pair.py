"""Run two complete Wizza profiles and a local Allbits comparison sequentially."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures",required=True,type=Path)
    p.add_argument("--cards",required=True,type=Path,help="Saved benchmarks.json from port 3218")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--allbit-qwen4",required=True,type=Path)
    p.add_argument("--allbit-flashnext",required=True,type=Path)
    p.add_argument("--bin",type=Path,help="Staged Wizza bin directory")
    p.add_argument("--models",nargs="+",default=["qwen4","flashnext"],choices=["qwen4","flashnext"])
    p.add_argument("--qwen-reserve",type=int,default=512)
    p.add_argument("--flash-reserve",type=int,default=704)
    p.add_argument("--flash-extra",action="store_true",help="Also test 512 MiB reserve and regular Flash proposal selection")
    p.add_argument("--qwen-extra",action="store_true",help="Also test micro with Qwen4 draft confidence 0.30")
    args = p.parse_args()
    tools=Path(__file__).resolve().parent
    base=tools.parent
    if min(args.qwen_reserve,args.flash_reserve)<1:
        p.error("positive VRAM reserve required")
    out=args.out.resolve()
    cards=args.cards.read_bytes()
    data=json.loads(cards)
    if not {"qwen4","flash"} <= {d["id"] for d in data if len(d["runs"])==7}:
        p.error("incomplete website cards")
    exes={"flashnext":args.allbit_flashnext,"qwen4":args.allbit_qwen4}
    models=list(dict.fromkeys(args.models))
    fixtures=args.fixtures.resolve(strict=True)
    for i in range(1,8):
        (fixtures/f"{i}.json").resolve(strict=True)
    for m in models:
        exes[m]=exes[m].resolve(strict=True)
    out.mkdir(parents=True,exist_ok=False)
    (out/"benchmarks.json").write_bytes(cards)
    bins=(args.bin or base/"bin").resolve(strict=True)
    for m in models:
        labels = ["reference","full","cold"]
        if args.flash_extra and m=="flashnext":
            labels.append("fixed")
        if args.qwen_extra and m=="qwen4":
            labels.append("matched")
        for label in labels:
            # Isolate per-run tuning. Keep paths, OS and CUDA selection from
            # the caller, and never write back to the caller's environment.
            env={k:v for k,v in os.environ.items() if not k.startswith("WIZZA_")}
            env.update(WIZZA_RTX_PROFILE="micro" if label in ("cold","fixed","matched") else "balanced",
                       WIZZA_VERIFY_EARLY_CPU="2",WIZZA_VERIFY_ROW_BITS="1",
                       WIZZA_FUSE_HITS="1",PYTHONDONTWRITEBYTECODE="1",
                       WIZZA_VRAM_RESERVE_MIB=str(args.qwen_reserve if m=="qwen4" else args.flash_reserve))
            if label=="matched":
                env["WIZZA_DRAFT_CONF"]="0.30"
            if label=="fixed":
                env.update(WIZZA_V3_VERIFY_WINDOW="0",WIZZA_VRAM_RESERVE_MIB="512")
            cmd=[sys.executable,"-B","-X","utf8","-u",str(tools/"rtx_seven.py"),m,
                 "--root",str(base),"--fixtures",str(fixtures),"--out",str(out/label),
                 "--website","--bin",str(bins)]
            if label=="reference":
                cmd.extend(["--allbit",str(exes[m])])
            log=out/f"{label}-{m}.log"
            print("Running",label,m,log,flush=True)
            with log.open("xb") as target:
                subprocess.run(cmd,cwd=base,env=env,stdout=target,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,"-B",str(tools/"report_rtx_site.py"),str(out),
                    "--out",str(out/"report"),"--models",*models,*(["--flash-extra"] if args.flash_extra else []),
                    *(["--qwen-extra"] if args.qwen_extra else [])],check=True)


if __name__=="__main__":
    main()
