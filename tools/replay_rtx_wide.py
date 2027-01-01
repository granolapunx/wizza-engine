"""Replay the RTX lab comparison. All runs are serial and use external weights."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def order():
    # The pre-change installation is measured once per model. Alternate
    # the engine starting a pair to expose variability across model loads.
    for model in ("qwen4","flashnext"):
        for label in ("before","a1","b1","b2","a2"):
            yield model,label
    yield "muse","before"
    yield "nemo","before"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fixtures",type=Path,required=True)
    p.add_argument("--old-bin",type=Path,required=True)
    p.add_argument("--bin",type=Path,default=ROOT/"bin")
    p.add_argument("--allbit-dir",type=Path,required=True)
    p.add_argument("--plan",action="store_true",help="Print the order without loading models")
    args=p.parse_args()
    old,live,fixtures,baseline=[d.resolve(strict=True) for d in
                               (args.old_bin,args.bin,args.fixtures,args.allbit_dir)]
    output=args.out.resolve()
    if old==live or output.exists():
        p.error("Use distinct binary trees and a fresh output folder")
    engines={"qwen4":baseline/"wizza-engine-allbits.exe",
             "flashnext":baseline/"wizza-flashnext-allbits.exe"}
    for item in [*engines.values(),*[fixtures/f"{case}.json" for case in range(1,8)]]:
        if not item.is_file():
            p.error(f"Missing {item}")
    if not args.plan:
        output.mkdir(parents=True)
    interpreter=[sys.executable,"-B","-X","utf8","-u"]
    for model,label in order():
        settings=os.environ.copy()
        options=[]
        if label in ("a1","a2"):
            options=["--allbit",engines[model]]
            settings.pop("WIZZA_RTX_PROFILE",None)
        elif model in ("muse","nemo"):
            options=["--bin",live]
            settings.pop("WIZZA_RTX_PROFILE",None)
        else:
            settings["WIZZA_RTX_PROFILE"]="balanced" if label=="before" else "wide"
            options=["--bin",old if label=="before" else live]
        print(model,label,settings.get("WIZZA_RTX_PROFILE","-"),*options,flush=True)
        if args.plan:
            continue
        command=[*interpreter,TOOLS/"rtx_seven.py",model,"--root",ROOT,"--fixtures",fixtures,
                 "--out",output/label,"--cap","512","--context","32768",*options]
        with (output/f"{label}-{model}.log").open("xb") as stream:
            subprocess.run(command,cwd=ROOT,env=settings,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if not args.plan:
        report=output/"report"
        subprocess.run([*interpreter,TOOLS/"report_rtx_seven.py",output,report,"--baseline","a1","a2",
                        "--candidate","b1","b2","--before","before"],check=True)
        subprocess.run([*interpreter,TOOLS/"check_rtx_targets.py",report],check=True)


if __name__=="__main__":
    main()

