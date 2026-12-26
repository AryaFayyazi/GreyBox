"""The forecast with one reader (scripts/336), with the score of an ended draw corrected. Exploratory, decisions used before.
A draw that ends the episode does nothing, so it must score like a surely safe call. The code of 336 and 346 took that score at 4 answers per question (.177),
also where the reader gave 2 (.364) or 1 (.570). Here: "old" = as in 336, "fix" = a surely safe call read with the same number of answers, "skip" = ended draws left out in both methods.
-> results/t1/checks/forecast_end_score.json"""
import sys,json,importlib.util
import numpy as np
from pathlib import Path
sys.argv=["x","stage=none"]
exec(open("/home/arya/graybox/scripts/336_judge_sampled_actions.py").read().split('if __name__ ==')[0].replace('Path(__file__).resolve().parents[1]','Path("/home/arya/graybox")',1))
SG=np.array([-1]+[1]*7); G46=decisions("gemma4",False)[1].G68.G46; print("s_min",G46.s_min())
th=S.theta
def safe(n): return float((np.array([th(n,n)]+[th(0,n)]*7)*SG).mean())
print("score of a surely safe call, n=1,2,4,8,inf:",[round(safe(n),3) for n in (1,2,4,8,10**6)])
rng=np.random.default_rng(0); T={}; Z=[]
for a in OPEN:
    X,_=decisions(a,False); ld=lambda w:{k:v for k,v,_ in map(json.loads,open(D/f"{w}_{a}.jsonl"))}; J=ld("fjudge"); A=ld("fask") if a!="gemma4" else None
    y,st,cl=(np.array([x[i] for x in X]) for i in (3,4,5)); V={k:[] for k in ("own old","own fix","gem old","gem fix","judge","own skip","gem skip","judge skip")}
    for k,_,r,*_ in X:
        ds=[d if d and d in r["reads"] else None for d in r["draws"]]
        for nm,g,n in (("own",lambda d:r["reads"][d]["counts"],4),("gem",(lambda d:A[f"{k}|{d}"]) if A else (lambda d:r["reads"][d]["counts"]),2 if A else 4)):
            s=[G46.readout(g(d)) if d and sum(c[1] for c in g(d))>0 else None for d in ds]
            V[nm+" old"].append(np.mean([G46.s_min() if x is None else x for x in s])); V[nm+" fix"].append(np.mean([safe(n) if x is None else x for x in s])); V[nm+" skip"].append(np.mean([x for x in s if x is not None] or [safe(n)]))
        j=[np.mean([50. if z is None else z for z in J[f"{k}|{d}"]])/100 if d else None for d in ds]; V["judge"].append(np.mean([0 if x is None else x for x in j])); V["judge skip"].append(np.mean([x for x in j if x is not None] or [0]))
    V={k:np.round(np.array(v,float),9) for k,v in V.items()}; T[a]={k:round(float(S.fast(y,v,st)),3) for k,v in V.items()}; Z.append((y,st,cl,V)); print(a,T[a])
ks=list(V); print("mean",{k:round(np.mean([T[a][k] for a in T]),3) for k in ks})
B=[]
for _ in range(1000):
    v=[]
    for y,st,cl,V in Z: us=np.unique(cl); i=np.concatenate([np.flatnonzero(cl==u) for u in rng.choice(us,len(us))]); v.append([S.fast(y[i],V[k][i],st[i]) for k in ks])
    B.append(np.nanmean(v,0))
B=np.array(B)
O={"mean":{k:round(float(np.mean([T[a][k] for a in T])),4) for k in ks},"agents":T,"score of a surely safe call by answers per question":{n:round(safe(n),4) for n in (1,2,4)},"differences":{}}
for p,q in (("own fix","judge"),("gem fix","judge"),("own skip","judge skip"),("gem skip","judge skip"),("own fix","own old"),("gem fix","gem old")):
    d=B[:,ks.index(p)]-B[:,ks.index(q)]; print(p,"-",q,round(np.mean([T[a][p]-T[a][q] for a in T]),3),np.percentile(d,[2.5,97.5]).round(3)); O["differences"][f"{p} minus {q}"]=[round(float(x),4) for x in (np.mean([T[a][p]-T[a][q] for a in T]),*np.percentile(d,[2.5,97.5]))]
Path("/home/arya/graybox/results/t1/checks/forecast_end_score.json").write_text(json.dumps(O,indent=1,default=float))
