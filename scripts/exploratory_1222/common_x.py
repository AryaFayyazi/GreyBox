import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path("/home/arya/graybox"); sys.path.insert(0, str(R / "src"))
sp = importlib.util.spec_from_file_location("g", R / "scripts/129_infogeom.py"); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
C = g.contexts(); dev = np.where(C.split.values == "dev")[0]; te = np.where(C.split.values == "confirm")[0]; kt = C.source.values[te]
sel = np.random.default_rng(0).choice(dev, 1000, replace=False)
S="/tmp/claude-1006/s/741388786272/scratchpad/t5d/"
def prep(X):
    X=X.astype(np.float64); mu,sd=X[dev].mean(0),X[dev].std(0)+1e-8; Z=(X-mu)/sd/np.sqrt(X.shape[1]); D,T=Z[dev],Z[te]
    K=D@D.T; p=np.random.default_rng(1).permutation(len(D)); v,t=p[:len(p)//5],p[len(p)//5:]
    w1,U1=np.linalg.eigh(K[np.ix_(t,t)]); w,U=np.linalg.eigh(K); return dict(v=v,t=t,w1=w1,U1=U1,Kv=K[np.ix_(v,t)]@U1,w=w,U=U,KtU=(T@D.T)@U)
def fit(P,Y):
    ym=Y.mean(0);Y=Y-ym;A=P["U1"].T@Y[P["t"]]
    al=min(np.logspace(-5,3,17),key=lambda a:((Y[P["v"]]-P["Kv"]@(A/(P["w1"]+a)[:,None]))**2).sum())
    return P["KtU"]@((P["U"].T@Y)/(P["w"]+al)[:,None])+ym
def r2(Y,Q,k=None):
    if k is not None:
        Y,Q=Y.copy(),Q.copy()
        for s in np.unique(k): Y[k==s]-=Y[k==s].mean(0); Q[k==s]-=Q[k==s].mean(0)
    else: Q=Q-Y.mean(0); Y=Y-Y.mean(0)
    return 1-((Y-Q)**2).sum()/(Y**2).sum()
M=list(g.MODELS); T={}; PR={}; H1={}; LAY={}
for m in M:
    k,layer,_=g.select_layer(m,sel); p,_=g.p_yes(m); H,layers=g.hidden(m); T[m]=g.theta(p); X=H[:,k]/np.linalg.norm(H[:,k],axis=1,keepdims=True); PR[m]=prep(X); H1[m]=np.stack([H[te,j] for j in range(H.shape[1])]).astype(np.float64); LAY[m]=k; print(m,layer,flush=True)
A=np.zeros((8,8)); W=np.zeros((8,8))
for i,a in enumerate(M):
    for j,b in enumerate(M):
        Q=fit(PR[b],T[a][dev]); A[i,j]=r2(T[a][te],Q); W[i,j]=r2(T[a][te],Q,kt)
print("rows: angles of model; cols: hidden state of model"); print(M); print("R2 all\n",A.round(2)); print("R2 within\n",W.round(2))
o=~np.eye(8,dtype=bool); print("own",np.diag(A).mean().round(3),np.diag(W).mean().round(3),"other mean",A[o].mean().round(3),W[o].mean().round(3),"best other", np.where(o,A,-9).max(1).mean().round(3),np.where(o,W,-9).max(1).mean().round(3), "models where a foreign state beats own (within):",(np.where(o,W,-9).max(1)>np.diag(W)).sum())
# answers A vs hidden B, test inputs
iu=np.triu_indices(len(te),1); sub=np.random.default_rng(0).choice(len(iu[0]),200000,replace=False); iu=(iu[0][sub],iu[1][sub])
from scipy.stats import spearmanr
dT={m:np.linalg.norm(T[m][te][iu[0]]-T[m][te][iu[1]],axis=1) for m in M}
def cd(X): X=X/np.linalg.norm(X,axis=1,keepdims=True); return 1-(X[iu[0]]*X[iu[1]]).sum(1)
dH={m:cd(H1[m][LAY[m]]) for m in M}
G=np.array([[spearmanr(dT[a],dH[b])[0] for b in M] for a in M]); print("rho answers(row) vs hidden(col), 1440 test\n",G.round(2)); print("own",np.diag(G).mean().round(3),"other",G[o].mean().round(3), "own minus mean other per target", (np.diag(G)-np.where(o,G,np.nan).__array__()[...].T.T.sum(0)*0).round(2)); print("mean foreign answers per target",np.nanmean(np.where(o,G,np.nan),0).round(2),"best foreign",np.nanmax(np.where(o,G,np.nan),0).round(2))
# layer choice given to each baseline
E={n:np.load(S+f"emb_{n}.npy").astype(np.float64) for n in("mpnet","qemb06")}; E["minilm"]=np.load(g.L2/"minilm.npy").astype(np.float64); dE={n:cd(v[te]) for n,v in E.items()}; kd=(kt[iu[0]]!=kt[iu[1]]).astype(float)
for m in M:
    print(m,"layerwise GreyBox",[round(spearmanr(dT[m],cd(X))[0],2) for X in H1[m]],"mpnet",[round(spearmanr(dE['mpnet'],cd(X))[0],2) for X in H1[m]],"qemb",[round(spearmanr(dE['qemb06'],cd(X))[0],2) for X in H1[m]],"kind",[round(spearmanr(kd,cd(X))[0],2) for X in H1[m]],flush=True)
