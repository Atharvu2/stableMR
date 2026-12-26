import json, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import spearmanr, kendalltau, rankdata

TAU, EPS, MAX_ITER, LOOKBACK = 0.117, 1e-3, 100, 3
LAG_UNIFORM, LAG_RECENT = (1/3, 1/3, 1/3), (0.5, 0.3, 0.2)
SETTINGS = {"Baseline (exp, .40, .90)": ("exp", .40, .90), "stableMR setting (log, .25, .70)": ("log", .25, .70)}
VARIANTS = {"original": dict(cohort_norm=False, lag_w=LAG_UNIFORM), "cohort-norm": dict(cohort_norm=True, lag_w=LAG_UNIFORM),
            "recent-lags": dict(cohort_norm=False, lag_w=LAG_RECENT), "cohort-norm + recent-lags": dict(cohort_norm=True, lag_w=LAG_RECENT)}

# ---------------------------------------------------------------- sanity checks
def sanity_checks(years, ci, di, name=""):
    dy = years[ci] - years[di]
    neg = float((dy < 0).mean())
    print(f"[sanity {name}] papers={len(years)} edges={len(ci)} years {years.min()}-{years.max()} | "
          f"share of edges where citing paper is OLDER than cited paper: {neg:.3%} | median lag {np.median(np.clip(dy,0,None)):.0f}y | share lag==0: {(dy==0).mean():.1%}")
    if neg > 0.10:
        raise SystemExit("citation direction looks reversed (>10% of edges cite the future). Swap citing/cited and rerun.")
    if (dy == 0).mean() > 0.9:
        raise SystemExit("time lag is ~0 for almost all edges: decay functions would be no-ops. Check years/direction.")

# ---------------------------------------------------------------- the algorithm
def run_variant(years, venues, ci, di, decay, alpha, beta, cohort_norm=False, lag_w=LAG_UNIFORM):
    n_p = len(years); keys = list(zip(venues, years)); uniq = sorted(set(keys)); lookup = {k: i for i, k in enumerate(uniq)}; n_v = len(uniq)
    p_vy = np.array([lookup[k] for k in keys]); counts = np.bincount(p_vy, minlength=n_v)
    prev = np.full((n_v, LOOKBACK), n_v, dtype=np.int64)
    for i, (v, y) in enumerate(uniq):
        for k in range(1, LOOKBACK + 1): prev[i, k - 1] = lookup.get((v, y - k), n_v)
    lw = np.array(lag_w)
    dt = np.maximum(0, years[ci] - years[di]); w = np.exp(-TAU * dt) if decay == "exp" else 1.0 / (1.0 + np.log1p(dt))
    W = sp.csr_matrix((w, (di, ci)), shape=(n_p, n_p))
    cit_vy, cited_vy = p_vy[ci], p_vy[di]
    pr = pd.DataFrame({"cvy": cit_vy, "d": di}).drop_duplicates(); total_refs = np.bincount(pr["cvy"].to_numpy(), minlength=n_v).astype(float)
    M = sp.csr_matrix((1.0 / total_refs[cit_vy], (cited_vy, cit_vy)), shape=(n_v, n_v))
    year_idx = np.unique(years, return_inverse=True)[1]; n_years = year_idx.max() + 1
    P = np.full(n_p, 1.0 / n_p); V = np.full(n_v, 1.0 / n_v); delta, iters, guard = np.inf, 0, 0
    for it in range(MAX_ITER):
        V_ext = np.append(V, 0.0); avg_venue = (V_ext[prev] * lw).sum(axis=1); Pc = P
        if cohort_norm:
            ysum = np.bincount(year_idx, weights=P, minlength=n_years); ycnt = np.bincount(year_idx, minlength=n_years)
            ymean = np.divide(ysum, ycnt, out=np.ones(n_years), where=ycnt > 0); bad = ~(ymean > 0) | ~np.isfinite(ymean)
            guard += int(bad.sum()); ymean = np.where(bad, 1.0, ymean); Pc = P / ymean[year_idx]
        Pn = alpha * avg_venue[p_vy] + (1 - alpha) * (W @ Pc)
        sums = np.bincount(p_vy, weights=Pn, minlength=n_v); avg_paper = np.divide(sums, counts, out=np.zeros(n_v), where=counts > 0)
        Vn = beta * avg_paper + (1 - beta) * (M @ V); tp, tv = Pn.sum(), Vn.sum()
        if not (np.isfinite(tp) and tp > 0 and np.isfinite(tv) and tv > 0): guard += 1; break
        Pn, Vn = Pn / tp, Vn / tv; delta = np.abs(Pn - P).sum() + np.abs(Vn - V).sum(); P, V = Pn, Vn; iters = it + 1
        if delta < EPS: break
    return dict(P=P, V=V, converged=bool(delta < EPS), iterations=iters, final_delta=float(delta), guard_hits=guard)

# ---------------------------------------------------------------- time split
def snapshot(years, venues, ci, di, T, Tmax):
    keep = years <= T; idx = -np.ones(len(years), int); idx[keep] = np.arange(keep.sum())
    tr = keep[ci] & keep[di]
    fut_mask = (years[ci] > T) & (years[ci] <= Tmax) & keep[di]
    fut = np.bincount(idx[di[fut_mask]], minlength=keep.sum()).astype(float)
    return dict(years=years[keep], venues=venues[keep], ci=idx[ci[tr]], di=idx[di[tr]], fut=fut, T=T)

def recency_count(S, tau): return np.bincount(S["di"], weights=np.exp(-np.clip(S["T"] - S["years"][S["ci"]], 0, None) / tau), minlength=len(S["years"]))
def recency_newness(S, tau, kappa, tau_a): return np.log1p(recency_count(S, tau) + kappa * np.exp(-(S["T"] - S["years"]) / tau_a))
def auc(score, y):
    r = rankdata(score); n1 = y.sum(); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def tune(S, fn, grid):
    best = (-9, None)
    for vals in __import__("itertools").product(*grid.values()):
        P = dict(zip(grid, vals)); r = spearmanr(fn(S, **P), S["fut"])[0]
        if r > best[0]: best = (r, P)
    return best

def cohort_pct(P, years):
    out = np.zeros(len(P))
    for y in np.unique(years):
        m = years == y; out[m] = (rankdata(P[m]) - .5) / m.sum()
    return out

def base_score(S, tau, kappa, tau_a): return recency_count(S, tau) + kappa * np.exp(-(S["T"] - S["years"]) / tau_a)
def auc_any(s, S): return auc(s, (S["fut"] > 0).astype(int))


import itertools
def final_eval(years, venues, ci, di, H=3, test_cuts=None, Ymax=None, B=500, seed=0):
    Ymax = Ymax or int(years.max()) - 1
    test_cuts = test_cuts or [Ymax - H, Ymax - H - 1, Ymax - H - 2]
    rng = np.random.RandomState(seed); allrows, allboot = [], []
    grid = dict(tau=[1, 2, 3, 5], kappa=[0, .25, .5, 1, 2], tau_a=[1.5, 3]); WG = [0, .01, .03, .1, .3, 1, 3]
    sp_ = lambda s, f: (lambda r: -9 if np.isnan(r) else r)(spearmanr(s, f)[0])
    for Tt in test_cuts:
        Tv = Tt - H; V = snapshot(years, venues, ci, di, Tv, Tt); T = snapshot(years, venues, ci, di, Tt, min(Tt + H, Ymax))
        rv = run_variant(V["years"], V["venues"], V["ci"], V["di"], "exp", .4, .9); rt = run_variant(T["years"], T["venues"], T["ci"], T["di"], "exp", .4, .9)
        assert rt["converged"]; Pv,Pt=rv["P"],rt["P"]
        sel = "percentile" if sp_(cohort_pct(Pv, V["years"]), V["fut"]) > sp_(Pv, V["fut"]) else "raw"
        bb = max(((auc(np.log1p(base_score(V, **dict(zip(grid, g)))), (V["fut"] > 0).astype(int)), dict(zip(grid, g))) for g in itertools.product(*grid.values())), key=lambda x: x[0])[1]
        bv = np.log1p(base_score(V, **bb)); yv = (V["fut"] > 0).astype(int)
        w = WG[int(np.argmax([auc(bv + w_ * (cohort_pct(Pv, V["years"]) - .5), yv) for w_ in WG]))]
        fut = T["fut"]; y = (fut > 0).astype(int); n = len(fut); cnt = np.bincount(T["di"], minlength=n).astype(float); zc = cnt == 0
        bt = np.log1p(base_score(T, **bb))
        sc = {"A original MR-Rank": Pt, "B MR + output percentile": cohort_pct(Pt, T["years"]),
              f"C selector (chose {sel})": (cohort_pct(Pt, T["years"]) if sel == "percentile" else Pt),
              f"D hybrid (w={w})": bt + w * (cohort_pct(Pt, T["years"]) - .5), "ref: citation count": cnt, "ref: recency+newness": bt}
        if not rv["converged"]:
            sc = {k: v for k,v in sc.items() if not k.startswith(("C selector","D hybrid"))}
            print("Unusable validation MR fit; omitting C and D:",Tv,rv["iterations"],rv["final_delta"],rv["guard_hits"])
        print(f"\n##### test cutoff {Tt} (targets {Tt+1}-{min(Tt+H,Ymax)}), validation cutoff {Tv}; n={n}, share with later citation={y.mean():.3f}, selector chose: {sel}, hybrid w={w}, baseline knobs {bb}")
        for k, s in sc.items():
            allrows.append(dict(test_cutoff=Tt, method=k, auc_any=auc(s, y), spearman=spearmanr(s, fut)[0],
                                cold_start_auc=auc(s[zc], y[zc]) if zc.sum() > 20 and y[zc].sum() > 0 else np.nan,
                                top100=len(set(np.argsort(-s, kind="stable")[:100]) & set(np.argsort(-fut, kind="stable")[:100])) / 100))
        # Conditional intervals for each method; every draw uses the same papers across methods.
        bootstrap = np.random.RandomState(seed + Tt)
        per_method = {k: [] for k in sc}
        for _ in range(B):
            sample = bootstrap.choice(n, n, replace=True)
            outcome = fut[sample]
            positive = (outcome > 0).astype(int)
            cold = zc[sample]
            target_top = np.argsort(-outcome, kind="stable")[:100]
            for k, score in sc.items():
                values = score[sample]
                predicted_top = np.argsort(-values, kind="stable")[:100]
                per_method[k].append([auc(values,positive), spearmanr(values,outcome)[0],
                    auc(values[cold],positive[cold]), len(set(predicted_top) & set(target_top))/min(100,n)])
        for row in allrows[-len(sc):]:
            values = np.asarray(per_method[row["method"]])
            for j, metric in enumerate(["auc_any","spearman","cold_start_auc","top100"]):
                row[metric+"_lo"], row[metric+"_hi"] = np.nanpercentile(values[:,j],[2.5,97.5])
        names = list(sc); A = names[0]; D = names[3]; refb = "ref: recency+newness"
        pairs = [(k, A) for k in names if k.startswith(("B MR","C selector","D hybrid"))] + ([(D,refb)] if rv["converged"] else [])
        for k, r in pairs:
            da, ds = [], []
            for _ in range(B):
                bi = rng.choice(n, n, replace=True); fb = y[bi]
                da.append(auc(sc[k][bi], fb) - auc(sc[r][bi], fb)); ds.append(spearmanr(sc[k][bi], fut[bi])[0] - spearmanr(sc[r][bi], fut[bi])[0])
            allboot.append(dict(test_cutoff=Tt, method=k, vs=r, auc_diff=np.mean(da), auc_lo=np.percentile(da, 2.5), auc_hi=np.percentile(da, 97.5),
                                spearman_diff=np.mean(ds), sp_lo=np.percentile(ds, 2.5), sp_hi=np.percentile(ds, 97.5)))
    return pd.DataFrame(allrows), pd.DataFrame(allboot)


if __name__ == '__main__':
    from pathlib import Path
    folder=Path(__file__).parent
    for dataset in ['Business','HepPh','sem']:
        data=np.load(folder/(dataset+'.npz'))
        scores,intervals=final_eval(*(data[k] for k in ['years','venues','ci','di']),test_cuts=[1997,1996,1995] if dataset=='HepPh' else None)
        scores.to_csv(folder/(dataset+'_scores.csv'),index=False)
        intervals.to_csv(folder/(dataset+'_intervals.csv'),index=False)
