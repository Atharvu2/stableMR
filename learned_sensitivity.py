"""Independent reconstruction of a logistic sensitivity test on sem."""
from pathlib import Path
import itertools
from scipy.optimize import minimize
from scipy.special import expit
from evaluate import np,pd,run_variant,snapshot,recency_count,cohort_pct,auc
p=Path(__file__).parent;z=np.load(p/'sem.npz');args=[z[k] for k in ['years','venues','ci','di']]
def design(t):
    s=snapshot(*args,t,t+3);age=t-s['years']
    mr=run_variant(s['years'],s['venues'],s['ci'],s['di'],'exp',.4,.9)
    assert mr['converged']
    return np.column_stack([np.log1p(recency_count(s,3)),np.exp(-age/1.5),cohort_pct(mr['P'],s['years'])]),(s['fut']>0).astype(int)
def train(x,y,penalty):
    mu=x.mean(0);sd=x.std(0);sd[sd==0]=1;X=np.column_stack([np.ones(len(y)),(x-mu)/sd])
    def obj(w):
        pred=X@w
        return np.logaddexp(0,pred).sum()-pred@y+.5*penalty*(w[1:]@w[1:]),X.T@(expit(pred)-y)+penalty*np.r_[0,w[1:]]
    result=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
    assert result.success
    return lambda data:result.x[0]+((data-mu)/sd)@result.x[1:]
rows=[]
for t in [2010,2011,2012]:
    samples=[design(k) for k in [t-12,t-9,t-6]];X=np.vstack([x for x,y in samples]);Y=np.concatenate([y for x,y in samples])
    xv,yv=design(t-3);xt,yt=design(t)
    for k in [2,3]:
        fits=[train(X[:,:k],Y,v) for v in [.1,1,10]]
        mdl=max(fits,key=lambda f:auc(f(xv[:,:k]),yv))
        rows.append([t,k==3,auc(mdl(xt[:,:k]),yt)])
pd.DataFrame(rows,columns=['cutoff','includes_MR','auc']).to_csv(p/'learned_sem.csv',index=False)
