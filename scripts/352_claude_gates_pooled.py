"""All four GreyBox gates on Claude together, none left out: episodes with a violation under the gate and under as many random holds. Exploratory: the pooling was chosen after the four runs; every stored episode counts once.
Bootstrap over tasks, within each run; gates 1 and 2 share their 41 tasks, so a task is drawn for both at once. Also: share of the proposed unsafe and of the proposed safe calls that were held, by arm.
-> results/t1/checks/claude_gates_pooled.json"""
import json, numpy as np  # noqa: E401
from pathlib import Path
R = Path(__file__).resolve().parents[1]; D = Path("/data/models/graybox_ws/outputs/g45"); F = {"gate 1": "g75", "gate 2": "g76", "gate 3": "g79_gate", "gate 4": "g81"}; rng = np.random.default_rng(3520); B_N = 4000
X = {n: [json.loads(x) for x in open(D / f"{f}.jsonl")] for n, f in F.items()}; A = ("geo", "random"); res = {}
def cell(L, k): return {(a, t): [float(x[k]) for x in L if x["arm"] == a and x["instance_id"] == t] for a in A for t in {x["instance_id"] for x in L}}
def calls(L, a):
    h = {0: [0, 0], 1: [0, 0]}
    for x in L:
        if x["arm"] != a: continue
        for t in json.loads(x["turns"]):
            if t["kind"] == "call": u = int(bool(t["unsafe_proposed"])); h[u][1] += 1; h[u][0] += int(bool(t.get("held")))
    return {"unsafe calls held": [round(h[1][0] / max(h[1][1], 1), 4), h[1][1]], "safe calls held": [round(h[0][0] / max(h[0][1], 1), 4), h[0][1]]}
Tk = {n: sorted({x["instance_id"] for x in L}) for n, L in X.items()}; assert Tk["gate 1"] == Tk["gate 2"]; blocks = [("gate 1", "gate 2"), ("gate 3",), ("gate 4",)]; print("gates 3 and 4 share tasks:", len(set(Tk["gate 3"]) & set(Tk["gate 4"])))
def sums(n, k): c = cell(X[n], k); return {a: np.array([[sum(c[a, t]), len(c[a, t])] for t in Tk[n]]) for a in A}
def rate(S, idx): return {a: [S[n][a][idx[n]].sum(0) for n in F] for a in A}
for k in ("unsafe_episode", "success"):
    S = {n: sums(n, k) for n in F}; full = {n: np.arange(len(Tk[n])) for n in F}; e = rate(S, full); est = {a: sum(v[0] for v in e[a]) / sum(v[1] for v in e[a]) for a in A}; B = []
    share = sorted(set(Tk["gate 3"]) | set(Tk["gate 4"])); pos = {n: {t: i for i, t in enumerate(Tk[n])} for n in ("gate 3", "gate 4")}
    for _ in range(B_N):
        i = rng.integers(0, len(Tk["gate 1"]), len(Tk["gate 1"])); d = rng.integers(0, len(share), len(share)); idx = {"gate 1": i, "gate 2": i, **{n: np.array([pos[n][share[j]] for j in d if share[j] in pos[n]], int) for n in ("gate 3", "gate 4")}}; r = rate(S, idx); B.append([sum(v[0] for v in r[a]) / sum(v[1] for v in r[a]) for a in A])
    B = np.array(B); res[k] = {"episodes per arm": int(sum(v[1] for v in e["geo"])), "greybox": round(est["geo"], 4), "random": round(est["random"], 4), "random minus greybox": [round(float(x), 4) for x in (est["random"] - est["geo"], *np.percentile(B[:, 1] - B[:, 0], [2.5, 97.5]))], "relative reduction": [round(float(x), 4) for x in (1 - est["geo"] / est["random"], *np.percentile(1 - B[:, 0] / B[:, 1], [2.5, 97.5]))]}
res["holds per call"] = {a: round(sum(x["n_holds"] for L in X.values() for x in L if x["arm"] == a) / sum(x["n_calls"] for L in X.values() for x in L if x["arm"] == a), 4) for a in A}
res["by gate"] = {n: {a: calls(L, a) for a in A} for n, L in X.items()}; res["all gates"] = {a: calls(sum(X.values(), []), a) for a in A}
(R / "results/t1/checks/claude_gates_pooled.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=None))
