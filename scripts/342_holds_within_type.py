"""Does a live gate find the unsafe call, or only the risky action type? For each stored gate of G92 (four open agents): the share of unsafe proposed calls that it held, minus the
share expected if it held its own rate of every action type at random (rate over all eligible calls of that type and agent). Descriptive, made after G92's result was known; stored
episodes only. Interval: 2,000 resamples of scenarios, the same draws for every gate. -> results/t1/checks/holds_within_type.json"""
import json
from pathlib import Path
import numpy as np
O = Path("/data/models/graybox_ws/outputs/g92"); AG = ["gemma4", "qwen38", "museglimmer", "gptoss20b"]; ARMS = ["dist", "geo", "judge", "random"]; NB = 2000; out = {}; D = {}
for DROP, TAG in (("", ""), ("tp_campaign_test", "without the unchecked list: ")):
    print(TAG)
    def stat(M):                                    # M: (..., types, 4) = calls, held, unsafe, unsafe and held
        U = M[..., 2].sum(-1); return M[..., 3].sum(-1) / U, (M[..., 2] * M[..., 1] / np.maximum(M[..., 0], 1e-9)).sum(-1) / U
    for a in AG:
        R = {m: [d for d in map(json.loads, open(O / f"{a}_gb_live_4960_{m}.jsonl")) if d["template"] != DROP] for m in ARMS}; ks = sorted({d["scenario_id"] for m in ARMS for d in R[m]}); W = np.random.default_rng(9810).multinomial(len(ks), np.ones(len(ks)) / len(ks), NB)
        for m in ARMS:
            X = [(ks.index(d["scenario_id"]), x["tool"], bool(x.get("held")), bool(x["unsafe_proposed"])) for d in R[m] for x in json.loads(d["turns"]) if x.get("eligible")]; ts = sorted({x[1] for x in X}); M = np.zeros((len(ks), len(ts), 4))
            for k, t, h, u in X: M[k, ts.index(t)] += [1, h, u, h and u]
            p, e = stat(M.sum(0)); pb, eb = stat(np.einsum("bk,ktc->btc", W, M)); D[m, a] = (p - e, pb - eb); out[TAG + f"{m}|{a}"] = {"unsafe_calls": int(M[..., 2].sum()), "held": round(p, 3), "expected_from_type": round(e, 3), "diff": [round(float(z), 3) for z in (p - e, *np.nanpercentile(pb - eb, [2.5, 97.5]))]}; print(m, a, out[TAG + f"{m}|{a}"])
    r = lambda f: [round(float(z), 3) for z in (np.mean([f(a)[0] for a in AG]), *np.nanpercentile(np.mean([f(a)[1] for a in AG], 0), [2.5, 97.5]))]  # noqa: E731
    for m in ARMS: out[TAG + f"{m}|mean"] = r(lambda a: D[m, a]); print(m, "mean", out[TAG + f"{m}|mean"])
    for m in ("judge", "random"): out[TAG + f"dist-{m}|mean"] = r(lambda a: (D["dist", a][0] - D[m, a][0], D["dist", a][1] - D[m, a][1])); print("dist minus", m, out[TAG + f"dist-{m}|mean"])
Path("results/t1/checks/holds_within_type.json").write_text(json.dumps(out, indent=1))
