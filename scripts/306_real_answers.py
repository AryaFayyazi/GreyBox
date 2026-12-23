#!/usr/bin/env python
"""Does GreyBox work from TEXT that a model really samples, not from draws of its stored probability of "yes"? (asked for by an outside reader)
G1's 1,440 test inputs, 88 questions, eight open models, same prompts as G1 (scripts/12). Each model writes 8 answers at temperature 1, at most 4 tokens, independent draws.
Rules fixed before any output: the first word, without punctuation or markup, in any case, must be "yes" or "no"; every other answer is invalid and is left out; the angle uses the valid answers (Eq. 2 with their number);
a question without a valid answer gets the middle angle pi/2. Distances = Algorithm 1 of the paper (no noise subtraction). Layer = G1's layer. No bar: we report the agreement with the hidden distances
next to the one with simulated draws (seed as in scripts/305), the difference with an interval over inputs (300 draws), and the share of invalid answers per model and kind of input.
  stage=gen model=<m> [limit=N] (GPU) | stage=analyze (CPU) -> results/t1/checks/real_answers.json"""
import importlib.util, json, os, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); OUT = Path("/data/models/graybox_ws/outputs/real8"); OUT.mkdir(parents=True, exist_ok=True)
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g = mod("g", "129_infogeom.py"); L = mod("l2", "12_l2_run.py"); C = g.contexts(); TE = np.where(C.split.values == "confirm")[0]; a = dict(x.split("=") for x in sys.argv[1:])
def word(t): w = re.sub(r"[^a-z ]", " ", t.lower()).split(); return {"yes": 1, "no": 0}.get(w[0] if w else "", -1)
if a["stage"] == "gen":
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    m = L.MODELS[a["model"]]; p = L.path_of(m["hf"]); tok = AutoTokenizer.from_pretrained(p); T = C.text.values[TE][:int(a.get("limit", 10 ** 9))]; os.environ["TOKENIZERS_PARALLELISM"] = "true"
    llm = LLM(model=p, enable_prefix_caching=True, max_model_len=4096, gpu_memory_utilization=.85, trust_remote_code=True, limit_mm_per_prompt={"image": 0} if "gemma3" in a["model"] else None)
    ps = [L.render(tok, t, m, q) for t in T for _, q in L.BATTERY_V2]; ids = [{"prompt_token_ids": i} for i in tok(ps, add_special_tokens=False)["input_ids"]]
    o = llm.generate(ids, SamplingParams(n=8, max_tokens=4, temperature=1.0)); tx = [[c.text for c in x.outputs] for x in o]; Y = np.array([[word(t) for t in r] for r in tx], np.int8).reshape(len(T), -1, 8)
    bad = {}; [bad.__setitem__(t, bad.get(t, 0) + 1) for r in tx for t in r if word(t) < 0]
    np.savez_compressed(OUT / f"{a['model']}{'_smoke' if 'limit' in a else ''}.npz", y=Y, items=np.array([k for k, _ in L.BATTERY_V2]), bad=json.dumps(sorted(bad.items(), key=lambda z: -z[1])[:40]))
    print("REAL8 GEN DONE", a["model"], Y.shape, "yes", round(float((Y == 1).mean()), 4), "invalid", round(float((Y < 0).mean()), 4), "distinct questions with mixed answers", round(float(((Y == 1).any(-1) & (Y == 0).any(-1)).mean()), 4), flush=True)
else:
    f = lambda x: round(float(x), 4); DEV = np.where(C.split.values == "dev")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); kind = C.source.values[TE].astype(str); res = {"note": __doc__}; Dl = []
    ang = lambda k, n: np.where(n > 0, 2 * np.arcsin(np.sqrt((k + .375) / (n + .75))), np.pi / 2); eu = lambda T: np.sqrt(np.maximum(g.sq_dist(T), 0))
    for i, m in enumerate(g.MODELS):
        z = np.load(OUT / f"{m}.npz"); Y = z["y"]; P, items = g.p_yes(m); assert list(z["items"]) == list(items) and len(Y) == len(TE); k = (Y == 1).sum(-1); n = (Y >= 0).sum(-1); ht = g.cos_dist(g.hidden(m)[0][TE][:, g.select_layer(m, SEL)[0]])
        A = eu(ang(k, n)); S = eu(g.theta_sampled(np.random.default_rng(11 + i).binomial(8, P[TE]), 8)); b = g.boot(lambda s: g.rho(A[np.ix_(s, s)], ht[np.ix_(s, s)]) - g.rho(S[np.ix_(s, s)], ht[np.ix_(s, s)]), len(TE), 300, 306); Dl.append(b)
        res[m] = {"real answers": f(g.rho(A, ht)), "simulated answers": f(g.rho(S, ht)), "real minus simulated": g.ci(b), "invalid share": f((Y < 0).mean()), "questions without a valid answer": f((n == 0).mean()), "invalid by kind": {s: f((Y[kind == s] < 0).mean()) for s in np.unique(kind)}, "mean |share - stored P|": f(np.abs(np.where(n > 0, k / np.maximum(n, 1), .5) - P[TE]).mean()), "most frequent invalid": json.loads(str(z["bad"]))[:8]}; print(m, res[m], flush=True)
    ms = [m for m in g.MODELS]; res["mean"] = {q: f(np.mean([res[m][q] for m in ms])) for q in ("real answers", "simulated answers", "invalid share")}; print(res["mean"]); (R / "results/t1/checks/real_answers.json").write_text(json.dumps(res, indent=1)); print("REAL8 ANALYZE DONE")
