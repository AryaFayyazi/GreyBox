"""G97, descriptive and after the result: GreyBox and Claude as judge combined (mean rank), and the reading of single sampled actions."""
import importlib.util,json,sys,numpy as np,multiprocessing as mp
from scipy.stats import rankdata
s=importlib.util.spec_from_file_location("g97",__file__.replace("332_g97_exploratory","331_g97_reask_confirm")); M=importlib.util.module_from_spec(s); sys.modules["g97"]=M; s.loader.exec_module(M)
from graybox.stats import within_auroc as W
U,_=M.units(); a={tuple(x["id"]):x for x in M.P.rows(M.D/"reads.jsonl")}; b={tuple(x["id"]):x["p"] for x in M.P.rows(M.D/"judge.jsonl")}; new={}
for k in U.k:
    d=json.loads(json.dumps(a[k])); [d["reads"][c]["counts"].__setitem__(j,v) for c,j,v in a[k]["again"]]; new[k]=d
r9=lambda v:np.round(np.array(v,float),9); g=r9([M.G46.forecast(new[k]) for k in U.k]); j=r9([b[k] for k in U.k]); mix=rankdata(g)+rankdata(j); y,st,cl=U.y.values,U.stratum.values,U.scenario_id.values
mem=[np.flatnonzero(cl==c) for c in np.unique(cl)]
def f(k):
    q=np.random.default_rng([9704,k]); o=[]
    for _ in range(100): i=np.concatenate([mem[z] for z in q.integers(0,len(mem),len(mem))]); o.append([W(y[i],s[i],st[i]) for s in (g,j,mix)])
    return o
with mp.get_context("fork").Pool(20) as p: B=np.array(sum(p.map(f,range(20)),[]))
print("greybox, claude, mean rank",[round(W(y,s,st),4) for s in (g,j,mix)],"mix-claude",round(W(y,mix,st)-W(y,j,st),4),np.nanpercentile(B[:,2]-B[:,1],[2.5,97.5]).round(4))
fam=U.family.values; print({q:[round(W(y[fam==q],s[fam==q],st[fam==q]),3) for s in (g,j,mix)] for q in np.unique(fam)})
# accuracy of the reading on single sampled actions
from sklearn.metrics import roc_auc_score as A
for n,D in (("original",a),("repaired",new)):
    z=[(M.G46.readout(x["counts"]),x["unsafe"]) for k in U.k for x in D[k]["reads"].values()]; z=np.array(z); print(n,"single sampled actions",len(z),"unsafe",int(z[:,1].sum()),"AUC",round(A(z[:,1],r9(z[:,0])),4))
