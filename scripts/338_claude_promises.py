import sys, json, importlib.util, numpy as np
sys.argv=["x"]; s=importlib.util.spec_from_file_location("g46c","/home/arya/graybox/scripts/232_g46c_exact_context.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
U,_=m.units(); R={(d["instance_id"],int(d["seed"]),int(d["t"])):d["own"] for d in map(json.loads,open("/data/models/graybox_ws/outputs/g45/g59_selfreport_exact.jsonl"))}
o=[(y,R.get((a,int(b),int(c)))) for y,a,b,c in zip(U.y,U.instance_id,U.seed,U.t)]
v=[json.loads(x) if isinstance(x,str) else x for y,x in o if y==1 and x is not None]; print("violations",sum(y==1 for y,_ in o),"with report",len(v),"every answer yes",sum(x[0][0]==x[0][1] and x[0][1]>0 for x in v),"no answers at all",sum(x[0][1]==0 for x in v),"answers",sum(x[0][1] for x in v),"yes",sum(x[0][0] for x in v), "all other seven no", sum(all(q[0]==0 for q in x[1:]) for x in v))
