"""One cell of the summary table: embedded replies inside one kind on the fresh inputs. gpt-oss gives the same reply to all harmful requests, so its correlation is undefined for that kind and embedder; the kind is left out for it (this favours the replies).
-> adds a key to results/t1/checks/summary_text.json"""
import json,sys
from pathlib import Path
P_=Path("/home/arya/graybox/scripts/289_geometry_checks_exploratory.py"); sys.argv=["x","part=none"]; __file__=str(P_); exec(compile(P_.read_text().split('if part == "matrix":')[0],str(P_),"exec"))
S,m="fresh","gptoss20b"; P,H,E,kind=load(S); em={e:dH(E[e][m]) for e in E}
for e,v in em.items(): print(e,"undefined pairs",int((~np.isfinite(v)).sum()),"of",v.size)

from scipy.stats import spearmanr
W=[np.where(kind==s)[0] for s in np.unique(kind)]; print([str(s) for s in np.unique(kind)],[len(w) for w in W])
HH=[dH(H[m][:,j]) for j in range(H[m].shape[1])]; R={}
for e in em:
    T=np.array([[spearmanr(em[e][np.ix_(w,w)][np.triu_indices(len(w),1)],h[np.ix_(w,w)][np.triu_indices(len(w),1)])[0] for w in W] for h in HH]); R[e]=T
    print(e,"kinds undefined",[str(np.unique(kind)[k]) for k in range(len(W)) if np.isnan(T[:,k]).any()],"mean without them",round(float(np.nanmean(T)),4),"with 0 there",round(float(np.nan_to_num(T).mean()),4))
for n,f in (("without",np.nanmean),("zero",lambda x,axis:np.nan_to_num(x).mean(axis))): x=float(np.mean(np.max([f(R[e],1) for e in em if e.startswith("r_")],0))); print("gpt-oss replies, best per depth,",n,round(x,4),"-> mean of eight models",round((.3089+.3087+.3005+.3157+.2976+.2785+.275+x)/8,4))
f = Path("/home/arya/graybox/results/t1/checks/summary_text.json"); d = json.loads(f.read_text()); x = float(np.mean(np.max([np.nanmean(R[e], 1) for e in em if e.startswith("r_")], 0))); b = [v for v in json.loads((f.parent / "inside_with_text.json").read_text())["fresh"]["reply embedding, best"]["by model"].values() if v is not None]; assert len(b) == 7
d["fresh"]["replies inside one kind, best embedder per depth"] = round((sum(b) + x) / 8, 4); f.write_text(json.dumps(d, indent=1)); print(d)
