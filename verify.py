"""Recompute full-graph diagnostics and all held-out scores/intervals for one dataset.
Does not modify archived_results. Requires the pinned dependencies."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from evaluate import final_eval, run_variant, sanity_checks

ROOT = Path(__file__).resolve().parent

def read_hep(edge_file, date_file):
    e = pd.read_csv(edge_file, sep="\t", comment="#", header=None)
    ids = np.unique(e)
    ix = {k: i for i, k in enumerate(ids)}
    c = e[0].map(ix).to_numpy()
    d = e[1].map(ix).to_numpy()
    yy = ids // 100000
    y = np.where(yy >= 90, 1900 + yy, 2000 + yy)
    dates = pd.read_csv(date_file, sep="\t", comment="#", header=None, dtype=str)
    dates["id"] = dates[0].map(lambda s: int(s[2:]) if s.startswith("11") else int(s))
    dt = dates.drop_duplicates("id").set_index("id")[1].str[:4].astype(int).reindex(ids)
    known = dt.notna().to_numpy()
    print("Recorded-date agreement:", sum(y[known] == dt[known]), sum(known))
    full = (np.where(known, dt, y).astype(int), np.repeat("hep", len(y)), c, d)
    ix = np.full(len(y), -1)
    ix[known] = np.arange(sum(known))
    mask = known[c] & known[d]
    sub = (dt[known].to_numpy(int), np.repeat("hep", sum(known)), ix[c[mask]], ix[d[mask]])
    return full, sub

def compare(frame, file):
    expected = pd.read_csv(ROOT / "archived_results" / file)
    assert tuple(frame.columns) == tuple(expected.columns)
    assert frame.select_dtypes(exclude="number").equals(expected.select_dtypes(exclude="number"))
    a = frame.select_dtypes("number").to_numpy()
    b = expected.select_dtypes("number").to_numpy()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)
    print(file, "PASS; max absolute numeric difference:", np.nanmax(np.abs(a-b)))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["Business", "HepPh", "sem"])
    p.add_argument("--edges", type=Path)
    p.add_argument("--dates", type=Path)
    p.add_argument("--save-graph", action="store_true", help="Save the reconstructed full HEP-PH graph for the comparator scripts.")
    args = p.parse_args()
    if args.dataset == "HepPh" and args.edges and args.dates:
        full, graph = read_hep(args.edges, args.dates)
        if args.save_graph:
            np.savez_compressed(ROOT / "HepPh.npz", **dict(zip(("years","venues","ci","di"), full)))
    else:
        with np.load(ROOT / (args.dataset + ".npz"), allow_pickle=False) as z:
            full = graph = tuple(z[k] for k in ("years", "venues", "ci", "di"))
        if args.dataset == "HepPh":
            print("Full-graph diagnoses require the separate recorded-date source files; skipping.")
    if args.dataset == "Business" or (args.dataset == "HepPh" and args.edges and args.dates):
        sanity_checks(graph[0], graph[2], graph[3], args.dataset)
        counts = np.bincount(graph[3], minlength=len(graph[0]))
        for decay, a, b in [("exp", .4, .9), ("log", .4, .9), ("exp", .25, .7), ("log", .25, .7)]:
            r = run_variant(*graph, decay, a, b)
            print(decay,a,b,r["iterations"],r["final_delta"], kendalltau(r["P"], counts).statistic,spearmanr(r["P"],counts).statistic)
    if args.dataset == "Business":
        for rev in [False, True]:
            y,v,c,d = graph
            count=0
            for a in [.1,.15,.2,.25,.3,.35,.4]:
                vals=[]
                for b in [.5,.6,.7,.8,.9]:
                    r=run_variant(y,v,d if rev else c,c if rev else d,"log",a,b)
                    vals.append(str(r["iterations"])+("" if r["converged"] else "*"))
                    count+=r["converged"]
                print("grid",rev,a," ".join(vals))
            print("grid converged", rev, count)
    scores, intervals = final_eval(*full, test_cuts=[1997,1996,1995] if args.dataset=="HepPh" else None)
    for frame, suffix in [(scores,"scores"),(intervals,"intervals")]:
        file=args.dataset+"_"+suffix+".csv"
        compare(frame,file)
        out=ROOT/"regenerated"
        out.mkdir(exist_ok=True)
        frame.to_csv(out/file,index=False)

if __name__ == "__main__":
    main()
