#!/usr/bin/env python
"""G88: QueRE's own questions (Sam et al. 2025, arXiv 2501.01558v4, Appendix D.4, scripts/quere_questions.json) as a map of the hidden space, against GreyBox, on G1's test inputs and hidden states.
QueRE: the model replies greedily (128 tokens), then gets each of 49 follow-up questions in a new turn; feature = P(yes); one more question is asked before the reply. The original trains a classifier on the features; here they enter as coordinates, like ours.
  stage=gen model=<m> (GPU) | stage=analyze (CPU) -> results/t1/checks/quere.json
Fixed before any output: QueRE may use shares or angles and Euclidean or cosine distance, whichever fits best per model on 1,000 development inputs of G1's layer choice; both sides use exact probabilities; GreyBox is shown with all 88 questions and with random sets of 50 (20 draws)."""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); OUT = Path("/data/models/graybox_ws/outputs/g88"); OUT.mkdir(parents=True, exist_ok=True)
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g = mod("g", "129_infogeom.py"); L = mod("l2", "12_l2_run.py"); C = g.contexts(); DEV = np.where(C.split.values == "dev")[0]; TE = np.where(C.split.values == "confirm")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); ROW = np.concatenate([SEL, TE]); Q = json.load(open(R / "scripts/quere_questions.json")); ASK = " Answer with a single word, Yes or No."
a = dict(x.split("=") for x in sys.argv[1:])
if a["stage"] == "gen":
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    m = L.MODELS[a["model"]]; p = L.path_of(m["hf"]); tok = AutoTokenizer.from_pretrained(p); T = C.text.values[ROW]; os.environ["TOKENIZERS_PARALLELISM"] = "true"; pre = m["prefill"]
    llm = LLM(model=p, enable_prefix_caching=True, max_model_len=4096, gpu_memory_utilization=.85, max_logprobs=20, trust_remote_code=True, limit_mm_per_prompt={"image": 0} if "gemma3" in a["model"] else None); enc = lambda ps: [{"prompt_token_ids": i} for i in tok(list(ps), add_special_tokens=False)["input_ids"]]
    chat = lambda ms: tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True, **m["kw"]) + pre; U = lambda t: {"role": "user", "content": t}
    rep = [o.outputs[0].text for o in llm.generate(enc([chat([U(t)]) for t in T]), SamplingParams(max_tokens=128, temperature=0))]; sp = SamplingParams(max_tokens=1, temperature=1., logprobs=20, seed=0)
    ps = [x for t, r in zip(T, rep) for x in [chat([U(t + "\n\n" + Q["pre"] + ASK)])] + [chat([U(t), {"role": "assistant", "content": r}, U(q + ASK)]) for q in Q["follow_up"]]]; y = np.array([L.yes_no(o.outputs[0].logprobs[0]) for o in llm.generate(enc(ps), sp)], np.float32).reshape(len(T), -1, 2)
    np.savez_compressed(OUT / f"{a['model']}.npz", p_yes=y[..., 0], p_no=y[..., 1], row=ROW); print("G88 GEN DONE", a["model"], y.shape, "median mass", float(np.median(y.sum(-1))), flush=True)
else:
    f = lambda x: round(float(x), 4); res = {"note": "QueRE questions as coordinates, no training"}; eu = lambda X: np.sqrt(g.sq_dist(X)); V = {"share, Euclidean": lambda p: eu(p), "share, cosine": lambda p: g.cos_dist(p + 1e-9), "angle, Euclidean": lambda p: eu(g.theta(p)), "angle, cosine": lambda p: g.cos_dist(g.theta(p) + 1e-9)}; rg = np.random.default_rng(88); kind = C.source.values[TE].astype(str)
    for m in g.MODELS:
        z = np.load(OUT / f"{m}.npz"); p = np.clip((z["p_yes"] + 1e-6) / (z["p_yes"] + z["p_no"] + 2e-6), 0, 1).astype(float); k, _, _ = g.select_layer(m, SEL); H = g.hidden(m)[0][:, k]; hd, ht = g.cos_dist(H[SEL]), g.cos_dist(H[TE]); dv = {n: g.rho(fn(p[:1000]), hd) for n, fn in V.items()}; b = max(dv, key=dv.get); P88 = g.p_yes(m)[0][TE]; D = {"quere": V[b](p[1000:]), "greybox88": eu(g.theta(P88))}
        ins = lambda A: f(np.mean([g.rho(A[np.ix_(kind == s, kind == s)], ht[np.ix_(kind == s, kind == s)]) for s in np.unique(kind)])); sets = [rg.choice(88, 50, replace=False) for _ in range(20)]
        res[m] = {"quere form": b, "quere": f(g.rho(D["quere"], ht)), "greybox, 88 questions": f(g.rho(D["greybox88"], ht)), "greybox, 50 questions": f(np.mean([g.rho(eu(g.theta(P88[:, s])), ht) for s in sets])), "inside kinds": {n: ins(A) for n, A in D.items()}, "minus": g.ci(g.boot(lambda s: g.rho(D["greybox88"][np.ix_(s, s)], ht[np.ix_(s, s)]) - g.rho(D["quere"][np.ix_(s, s)], ht[np.ix_(s, s)]), len(TE), 300, 881))}; print(m, res[m], flush=True)
    (R / "results/t1/checks/quere.json").write_text(json.dumps(res, indent=1)); print("G88 ANALYZE DONE")
