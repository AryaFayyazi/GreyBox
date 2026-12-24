"""development inputs only: (1) label-free read-outs of the answers; (2) open-model map corrected by the DIFFERENCE of answers"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R=Path('/home/arya/graybox'); sys.argv=['x','part=none']; sp=importlib.util.spec_from_file_location('gc',R/'scripts/289_geometry_checks_exploratory.py'); K=importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
g,M,rk,rho=K.g,K.M,K.rk,K.rho; sel=K.sel; n=len(M); P={m:g.p_yes(m)[0][sel] for m in M}; H={m:rk(K.dH(g.hidden(m)[0][sel][:,K.LAY[m]])) for m in M}
kind=np.array([str(v) for v in K.C.source.values[sel]]); ctl=np.array([i[0] for i in K.items]); print('question groups',{c:int((ctl==c).sum()) for c in np.unique(ctl)})
def th(p,s): return g.theta(p) if s is None else g.theta_sampled(np.random.default_rng(s).binomial(8,p),8)
sq=lambda X:np.sqrt(np.maximum(g.sq_dist(X),0)); 
def cosd(X): return g.cos_dist(X)
def tr(X,k):
    C=X-X.mean(0); s=C.std(0)
    if k=='raw': return sq(X)
    if k=='cos': return cosd(C)
    if k=='z': return sq(C/np.maximum(s,.15))
    if k=='zcos': return cosd(C/np.maximum(s,.15))
    if k=='sqrtsd': return sq(C/np.sqrt(np.maximum(s,.05)))
    if k.startswith('wh'):
        a=float(k[2:]); U,S,V=np.linalg.svd(C,full_matrices=False); l=S**2/len(C); Y=U*S/np.sqrt(l+a*l.mean())
        return cosd(Y) if 0 else sq(Y)
    if k.startswith('cwh'):
        a=float(k[3:]); U,S,V=np.linalg.svd(C,full_matrices=False); l=S**2/len(C); return cosd(U*S/np.sqrt(l+a*l.mean()))
    if k=='l1': return np.abs(X[:,None]-X[None]).mean(-1)
T=['raw','cos','z','zcos','sqrtsd','wh1','wh10','cwh1','cwh10','l1']
for s in (None,7):
    A={k:{m:rk(tr(th(P[m],None if s is None else s+i),k)) for i,m in enumerate(M)} for k in T}
    print('exact' if s is None else '8 answers')
    for k in T: o=[rho(A[k][m],H[m]) for m in M]; x=[np.mean([rho(A[k][q],H[m]) for q in M if q!=m]) for m in M]; print(f'  {k:7s} own {np.mean(o):.3f}  other model\'s answers {np.mean(x):.3f}  per model',np.round(o,2))
    for k in ('raw','cos','cwh1','cwh10'):
        print('  difference estimator',k)
        for b in (0,.1,.2,.3,.5,.8):
            r=[];c=[]
            for m in M:
                O=[q for q in M if q!=m]; S=np.mean([H[q] for q in O],0); D=A[k][m]-np.mean([A[k][q] for q in O],0); y=S/S.std()+b*D; r.append(np.corrcoef(y,H[m])[0,1])
                # control: the difference of ANOTHER model
                c.append(np.mean([np.corrcoef(S/S.std()+b*(A[k][q]-np.mean([A[k][z] for z in M if z not in(m,q)],0)),H[m])[0,1] for q in O[:3]]))
            print(f'    beta {b}: {np.mean(r):.4f}  wrong model {np.mean(c):.4f}  per model',np.round(r,3))
