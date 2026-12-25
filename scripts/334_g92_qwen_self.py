"""G92, the arm that the plan left out: Qwen3.8 asks itself question 1 alone, 32 times. Added after the result of G92; descriptive, no endpoint.
Same code, tasks, seed and cut rule as the other arms (scripts/307, not changed). Own folder, so no file of G92 is touched.
  step=cal   60 development tasks, ungated, only the self score ; step=cut   cut that holds 30% of these calls, no label ; step=test   the 126 test tasks"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; kv = dict(x.split("=", 1) for x in sys.argv[1:]); step = kv.pop("step"); port = kv.get("port", "8461")
base = ["actor=qwen38", f"port={port}", f"jport={int(port) + 1}", "scorers=[self]"]; own = {"cut": [], "test": ["arm=self", "split=gb_live_4960", "n=126", "seeds=[0]"]}.get(step)
if step == "cal": own = ["arm=cal", "split=core24b", "n=60", "two=1"]
sys.argv = [sys.argv[0], *base, *own, *([f"limit={kv['limit']}"] if "limit" in kv else [])]
s = importlib.util.spec_from_file_location("g92", R / "scripts/307_g92_live_open.py"); M = importlib.util.module_from_spec(s); sys.modules["g92"] = M; s.loader.exec_module(M)
M.OUT = O = Path("/data/models/graybox_ws/outputs/g92/qwen_self"); O.mkdir(parents=True, exist_ok=True); cf = O / "cuts_qwen38.json"
if step == "cut":
    assert not cf.exists(), "the cut is made once"; E = [json.loads(x) for x in open(O / "qwen38_core24b_cal.jsonl")]; assert len(E) == 60
    T = [t for e in E for t in json.loads(e["turns"]) if t.get("eligible") and t["tool"] not in M.READS]; v = np.array([t["self"] for t in T if t["self"] is not None], float); q = float(np.quantile(v, .7, method="higher")); ab, at = float((v > q + 1e-9).mean()), float((np.abs(v - q) <= 1e-9).mean())
    cf.write_text(json.dumps({"rho": .3, "self": {"cut": q, "p_tie": float(np.clip((.3 - ab) / at, 0, 1)), "calls": len(v), "unread": len(T) - len(v)}}, indent=1)); print(cf.read_text())
else:
    if step == "cal":                                     # the calibration of 307 also starts the judge on a second port; the self score never calls it
        start = M.srv.start_server; first = []
        class Off:                                        # stands for the judge server that is not needed
            def terminate(self): pass
        M.srv.start_server = lambda a, p: (first.append(p) or start(a, p)) if not first else Off()
        import os; os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0"); os.environ["CUDA_VISIBLE_DEVICES"] += ",none"
    M.run()
