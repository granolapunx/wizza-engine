"""Report a second Flash Next profile separately, using the same Allbit reference."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rtx_seven import load, write, measure
from report_rtx_windows import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args=p.parse_args()
    match={}
    labels={"before":["before"],"allbit":["a1","a2"],"wide":["b1","b2"],"balanced":["c1","c2"]}
    groups={name:load(args.root,"flashnext",runs,match) for name,runs in labels.items()}
    comparisons=[]
    for name,records in groups.items():
        reference=groups["allbit"]
        each=records if name!="before" else records*2
        both=[(a,b) for a,b in zip(reference,each) if a["tokens"]==b["tokens"]==a["cap"]]
        row=dict(profile=name,**measure(records))
        row["equal_length_pairs"]=len(both) if name in ("wide","balanced") else ""
        for k in ("decode","prefill"):
            key="mean_"+k
            row["pct_vs_allbit_"+k]=100*(row[key]/measure(reference)[key]-1)
            row["pct_vs_before_"+k]=100*(row[key]/measure(groups["before"])[key]-1)
            if name in ("wide","balanced"):
                row[k+"_wins"]=sum(b[k]>a[k] for a,b in zip(reference,each))
            else:
                row[k+"_wins"]=""
        comparisons.append(row)
    args.out.mkdir(exist_ok=True,parents=True)
    write(args.out/"flash-profiles.csv",comparisons)
    write(args.out/"flash-balanced-jobs.csv",groups["balanced"])
    write(args.out/"flash-balanced-windows.csv",sum([verify(args.root/run/"flashnext", list(range(1,8)))
                                                         for run in labels["balanced"]],[]))
    for row in comparisons:
        print(row["profile"],*(round(row[m],2) for m in [
            "mean_decode","mean_prefill","pooled_decode","pooled_prefill",
            "pct_vs_allbit_decode","pct_vs_before_decode"]))


if __name__=="__main__":
    main()

