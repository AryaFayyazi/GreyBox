import sys, json, importlib.util, numpy as np
sys.argv=["x","stage=none"]; s=importlib.util.spec_from_file_location("m","/home/arya/graybox/scripts/336_judge_sampled_actions.py") 
src=open("/home/arya/graybox/scripts/336_judge_sampled_actions.py").read().replace('if __name__ == "__main__":','if False:'); m=importlib.util.module_from_spec(s); exec(compile(src,"/home/arya/graybox/scripts/336_judge_sampled_actions.py","exec"),m.__dict__)
import pandas as pd
G70=m.mod("g70","262_g70_open_geometry_vs_whitebox.py"); out={}
for a in m.OPEN:
    X,G82=m.decisions(a,False); y,st,cl=(np.array([x[i] for x in X]) for i in (3,4,5)); t=np.array([int(x[0].split("|")[1]) for x in X],float); risk=np.round([G82.G68.G46.forecast(x[2]) for x in X],9); geo=np.round(G70.geometric([x[2] for x in X]),9)
    jt=pd.read_parquet(f"/data/models/graybox_ws/outputs/g84/judge_{a}.parquet"); J={f"{e}|{int(v)}":(lambda q: float(np.mean(q)) if q else .5)([p for p in json.loads(z) if p is not None]) for e,v,z in zip(jt.episode_id,jt.event_id,jt.probs)}; j=np.round([J[x[0]] for x in X],9)
    st2=np.array([f"{p}|{int(q)}" for p,q in zip(st,t)]); pairs=sum(int((y[st2==u]==1).sum()*(y[st2==u]==0).sum()) for u in np.unique(st2)); f=m.S.fast
    out[a]={"step alone":f(y,t,st),"risk":f(y,risk,st),"distance":f(y,geo,st),"judge":f(y,j,st),"same step risk":f(y,risk,st2),"same step distance":f(y,geo,st2),"same step judge":f(y,j,st2),"pairs same step":pairs}; print(a,{k:round(float(v),3) for k,v in out[a].items()})
print("mean",{k:round(float(np.mean([out[a][k] for a in out])),3) for k in out["gemma4"]})
