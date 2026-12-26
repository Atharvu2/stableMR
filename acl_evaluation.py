"""Reproduce Table 5 using the ACL records obtained by the audit notebook."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import pandas as pd
from evaluate import snapshot, run_variant, auc, auc_any, cohort_pct, base_score

def read_acl(path):
    records = pd.read_csv(path, sep="\t", header=None, names=["id", "refs", "year"], keep_default_na=False)
    keep = records.id.str.fullmatch(r"[PNEJC][0-9]{2}-[0-9]{4}") & (records.year <= 2019)
    papers = records[keep].drop_duplicates("id").reset_index(drop=True)
    ids = dict(zip(papers.id, papers.index))
    edges = set()
    for i, refs in enumerate(papers.refs):
        for ref in refs.split():
            cited = ids.get(ref.split(",")[0])
            if cited is not None and cited != i:
                edges.add((i, cited))
    citing, cited = np.array(sorted(edges)).T
    return papers.year.to_numpy(), papers.id.str[0].to_numpy(), citing, cited

def scores(graph, year):
    val = snapshot(*graph, year-3, year)
    test = snapshot(*graph, year, year+3)
    def original(s):
        result = run_variant(s["years"], s["venues"], s["ci"], s["di"], "exp", .4, .9)
        if not result["converged"]:
            raise ValueError(f"Fit failed at {s['T']}")
        return result["P"]
    options = product([1,2,3,5],[0,.25,.5,1,2],[1.5,3])
    knobs = max(options, key=lambda p: auc_any(np.log1p(base_score(val,*p)),val))
    val_base = np.log1p(base_score(val,*knobs))
    val_pct = cohort_pct(original(val), val["years"])-.5
    w = max([0,.01,.03,.1,.3,1,3],key=lambda k:auc_any(val_base+k*val_pct,val))
    raw = original(test)
    base = np.log1p(base_score(test,*knobs))
    hybrid = base + w*(cohort_pct(raw,test["years"])-.5)
    y = (test["fut"]>0).astype(int)
    rng = np.random.default_rng(year)
    draws = []
    for _ in range(500):
        i = rng.integers(0,len(y),len(y))
        draws.append(auc(hybrid[i],y[i])-auc(base[i],y[i]))
    return [year,w,auc(raw,y),auc(base,y),auc(hybrid,y),*np.percentile(draws,[2.5,97.5])]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records",type=Path)
    graph = read_acl(parser.parse_args().records)
    for year in [2009,2013,2016]:
        print(*scores(graph,year))
