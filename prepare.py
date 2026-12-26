import numpy as np,pandas as pd
from pathlib import Path
from urllib.request import urlretrieve
import zipfile, itertools, json, glob
folder=Path(__file__).parent
DATA=folder/'inputs'
DATA.mkdir(exist_ok=True)
sources = {
 'business.zip':'https://ndownloader.figshare.com/files/10320822',
 'network.zip':'https://ndownloader.figshare.com/files/10320828',
 'sus.zip':'https://zenodo.org/records/3693939/files/SUSdblp.zip?download=1',
 'hep.gz':'https://snap.stanford.edu/data/cit-HepPh.txt.gz',
 'dates.gz':'https://snap.stanford.edu/data/cit-HepPh-dates.txt.gz',
}
for name,url in sources.items():
    local = DATA / name
    if not local.exists():
        temporary = local.with_suffix('.partial')
        urlretrieve(url,temporary)
        temporary.replace(local)
with zipfile.ZipFile(DATA / 'sus.zip') as archive:
    for group in ['sem','sur','uni']:
        archive.extract(group + '_stemmed.json', DATA)
def readzip(f,k):
 z=zipfile.ZipFile(f);return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('/'+k))),encoding='latin1')

def save_graph(name,years,venues,ci,di):
    np.savez_compressed(folder/(name+'.npz'),years=years,venues=np.asarray(venues,dtype=str),ci=ci,di=di)
p=readzip(DATA/'business.zip','paper.csv').dropna(subset=['publication year','source']).reset_index(drop=True);e=readzip(DATA/'network.zip','paper citation network.csv'); print('sid exact', (e.groupby('sid').size()==e.groupby('sid').sid_be_cited_times.first()).mean())
idx=dict(zip(p.ID,p.index));e=e.drop_duplicates(['sid','tid']);c=e.tid.map(idx).to_numpy();d=e.sid.map(idx).to_numpy();y=p['publication year'].to_numpy(int);v=p.source.to_numpy(str)

save_graph('Business',y,v,c,d)
e=pd.read_csv(DATA/'hep.gz',sep='\t',comment='#',header=None);ids=np.unique(e);idx={k:i for i,k in enumerate(ids)};c=e[0].map(idx).to_numpy();d=e[1].map(idx).to_numpy();yy=ids//100000;y=np.where(yy>=90,1900+yy,2000+yy);m=(ids//1000)%100;print('idyear',min(y),max(y),min(m),max(m))
dates=pd.read_csv(DATA/'dates.gz',sep='\t',comment='#',header=None,dtype=str)
dates['id']=dates[0].map(lambda s:int(s[2:]) if s.startswith('11') else int(s));dt=dates.drop_duplicates('id').set_index('id')[1].str[:4].astype(int).reindex(ids);known=dt.notna();print('observed agreement',sum(y[known]==dt[known]),sum(known))
save_graph('HepPh',np.where(known,dt,y).astype(int),np.repeat('hep',len(y)),c,d)
def load_sem(path="/content/sus/sem_stemmed.json"):
    with open(path, encoding="utf-8") as f: data = json.load(f)
    recs = [r for r in data[list(data.keys())[0]] if "key" in r and "year" in r]
    key_to_idx = {r["key"]: i for i, r in enumerate(recs)}
    years = np.array([int(r["year"]) for r in recs]); venues = np.array([r["key"].split("/")[1] for r in recs]); src, dst = [], []
    for i, r in enumerate(recs):
        for c in r.get("ref", []):
            j = key_to_idx.get(c.get("key"))
            if j is not None and j != i: src.append(i); dst.append(j)       # i cites j
        for c in r.get("cit", []):
            j = key_to_idx.get(c.get("key"))
            if j is not None and j != i: src.append(j); dst.append(i)       # j cites i
    e = pd.DataFrame({"citing": src, "cited": dst}).drop_duplicates()
    return years, venues, e["citing"].to_numpy(), e["cited"].to_numpy()

# ---------------------------------------------------------------- run

save_graph('sem',*load_sem(DATA/'sem_stemmed.json'))
