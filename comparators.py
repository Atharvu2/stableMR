from pathlib import Path
from evaluate import np,pd,sp,snapshot,run_variant,cohort_pct,auc,spearmanr
folder=Path(__file__).parent
rows=[]
for name,cuts in [('HepPh',[1995,1996,1997]),('Business',[2011,2012,2013]),('sem',[2010,2011,2012])]:
    data=np.load(folder/(name+'.npz'))
    for t in cuts:
        s=snapshot(*(data[k] for k in ['years','venues','ci','di']),t,t+3)
        years=s['years']; c=s['ci']; d=s['di']; n=len(years); f=s['fut']; pos=(f>0).astype(int)
        degrees=np.bincount(c,minlength=n)
        W=sp.csr_matrix((1/degrees[c],(d,c)),shape=(n,n))
        raw=run_variant(years,s['venues'],c,d,'exp',.4,.9)
        assert raw['converged']
        pct=cohort_pct(raw['P'],years)
        for label in ['PageRank','CiteRank']:
            prior=np.ones(n)/n if label=='PageRank' else np.exp(-(t-years)/2.6)
            prior=prior/prior.sum();score=prior.copy()
            for _ in range(300):
                new=(.15*prior+.85*(W@score+score[degrees==0].sum()*prior)) if label=='PageRank' else prior+.5*(W@score)
                diff=np.abs(new-score).sum();score=new
                if diff<1e-12:break
            rng=np.random.default_rng(t); out=[]
            for _ in range(500):
                i=rng.integers(n,size=n)
                out.append([auc(pct[i],pos[i])-auc(score[i],pos[i]),spearmanr(pct[i],f[i]).statistic-spearmanr(score[i],f[i]).statistic])
            lo,hi=np.percentile(out,[2.5,97.5],axis=0)
            rows.append([name,t,label,auc(score,pos),spearmanr(score,f).statistic,auc(pct,pos)-auc(score,pos),*([lo[0],hi[0]]),spearmanr(pct,f).statistic-spearmanr(score,f).statistic,lo[1],hi[1]])
pd.DataFrame(rows,columns=['dataset','cutoff','reference','auc','rho','B_minus_ref_auc','auc_lo','auc_hi','B_minus_ref_rho','rho_lo','rho_hi']).to_csv(folder/'comparators.csv',index=False)
