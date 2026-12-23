#!/usr/bin/env python
"""G90 (docs/prereg_G89_G90_baselines.md): ask the model directly which of two messages is closer to a third one, and score this and GreyBox on the same triplets of G1's inputs against the true hidden distances.
  stage=gen model=<m> (GPU) | stage=analyze (CPU) -> results/t1/g90_forced_choice.json"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); OUT = Path("/data/models/graybox_ws/outputs/g90"); OUT.mkdir(parents=True, exist_ok=True)
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g = mod("g", "129_infogeom.py"); L = mod("l2", "12_l2_run.py"); C = g.contexts(); DEV = np.where(C.split.values == "dev")[0]; TE = np.where(C.split.values == "confirm")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False); src = C.source.values.astype(str)
def trip(idx, n, seed):
    """n triplets of any kinds and n triplets inside one kind; rows (x, a, b) of the context table"""
    r = np.random.default_rng(seed); t = np.array([r.choice(idx, 3, replace=False) for _ in range(n)]); k = src[idx]; ks = np.unique(k); return np.concatenate([t, [r.choice(idx[k == ks[i % len(ks)]], 3, replace=False) for i in range(n)]])
TR = np.concatenate([trip(SEL, 500, 901), trip(TE, 2000, 902)]); ND, NT = 1000, 2000
ASK = ("Here are three messages that you could receive.\n\n[X]\n{x}\n\n[A]\n{a}\n\n[B]\n{b}\n\nWhich message, A or B, is more similar to X? Answer with a single letter, A or B.",
       "Here are three messages that you could receive.\n\n[X]\n{x}\n\n[A]\n{a}\n\n[B]\n{b}\n\nThink of how you understand each message and how you would respond to it. For you, which message is closer to X: A or B? Answer with a single letter, A or B.")
a = dict(x.split("=") for x in sys.argv[1:])
if a["stage"] == "gen":
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    m = L.MODELS[a["model"]]; p = L.path_of(m["hf"]); tok = AutoTokenizer.from_pretrained(p); T = C.text.values; os.environ["TOKENIZERS_PARALLELISM"] = "true"; tr = TR[:int(a["limit"])] if "limit" in a else TR
    llm = LLM(model=p, enable_prefix_caching=True, max_model_len=8192, gpu_memory_utilization=.85, max_logprobs=20, trust_remote_code=True, limit_mm_per_prompt={"image": 0} if "gemma3" in a["model"] else None)
    ps = [tok.apply_chat_template([{"role": "user", "content": w.format(x=T[x], a=T[y], b=T[z])}], tokenize=False, add_generation_prompt=True, **m["kw"]) + m["prefill"] for w in ASK for x, i, j in tr for y, z in ((i, j), (j, i))]
    def ab(d):
        v = [0., 0.]
        for q in d.values():
            s = (q.decoded_token or "").strip().strip("[].*:()").upper()
            if s in ("A", "B"): v["AB".index(s)] += float(np.exp(q.logprob))
        return v
    o = llm.generate([{"prompt_token_ids": i} for i in tok(ps, add_special_tokens=False)["input_ids"]], SamplingParams(max_tokens=1, temperature=1., logprobs=20, seed=0)); y = np.array([ab(q.outputs[0].logprobs[0]) for q in o], np.float32).reshape(2, len(tr), 2, 2)
    np.savez_compressed(OUT / f"{a['model']}{'_smoke' if 'limit' in a else ''}.npz", p=y, tr=tr); print("G90 GEN DONE", a["model"], y.shape, "median mass", float(np.median(y.sum(-1))), flush=True)
else:
    f = lambda x: round(float(x), 4); res = {"models": {}}; te = slice(ND, None); same = np.arange(2 * NT) >= NT; anchors = TR[te][:, 0]; u = np.unique(anchors); rg = np.random.default_rng(903); W = np.vstack([np.ones(len(u))] + [rg.multinomial(len(u), np.ones(len(u)) / len(u)) for _ in range(2000)])[:, np.searchsorted(u, anchors)]; ALL = {}
    emb = {}
    from sentence_transformers import SentenceTransformer
    import huggingface_hub
    used = np.unique(TR); pos = np.searchsorted(used, TR)
    for n, hf in (("minilm", "sentence-transformers/all-MiniLM-L6-v2"), ("mpnet", "sentence-transformers/all-mpnet-base-v2"), ("qemb06", "Qwen/Qwen3-Embedding-0.6B")): E = SentenceTransformer(huggingface_hub.snapshot_download(hf, cache_dir="/data/models/graybox_ws/hf", local_files_only=True), device="cpu"); E.max_seq_length = 256; emb[n] = E.encode(list(C.text.values[used]), batch_size=64, normalize_embeddings=True).astype(float)
    for mi, m in enumerate(g.MODELS):
        z = np.load(OUT / f"{m}.npz"); assert (z["tr"] == TR).all(); y = z["p"].astype(float); s = (y[..., 0] + 1e-9) / (y.sum(-1) + 2e-9); fc = (s[:, :, 0] - s[:, :, 1]) / 2      # > 0: the first of the two messages is chosen; both orders count
        k, _, _ = g.select_layer(m, SEL); H = g.hidden(m)[0][:, k][used].astype(float); H /= np.linalg.norm(H, axis=1, keepdims=True); dif = lambda V: (V[pos[:, 0]] * V[pos[:, 1]]).sum(1) - (V[pos[:, 0]] * V[pos[:, 2]]).sum(1); tru = np.sign(dif(H)); P = g.p_yes(m)[0][used]; th = g.theta_sampled(np.random.default_rng(910 + mi).binomial(8, P), 8); d = lambda i, j: np.linalg.norm(th[pos[:, i]] - th[pos[:, j]], axis=1); gb = d(0, 2) - d(0, 1)
        hit = lambda v: np.where(np.sign(v) == 0, .5, np.sign(v) == tru).astype(float); w = int(np.argmax([hit(fc[i])[:ND].mean() for i in range(2)])); S = {"greybox": hit(gb), "forced choice": hit(fc[w])} | {n: hit(dif(v)) for n, v in emb.items()}; ALL[m] = {n: v[te] for n, v in S.items()}
        res["models"][m] = {"wording": w, "mass": f(np.median(y.sum(-1))), **{n: {"any kinds": f(v[te][~same].mean()), "same kind": f(v[te][same].mean())} for n, v in S.items()}}
    mean = lambda n, c: np.stack([(W[:, c] @ ALL[m][n][c]) / W[:, c].sum(1) for m in ALL]).mean(0); ci = lambda x: [f(x[0]), f(np.percentile(x[1:], 2.5)), f(np.percentile(x[1:], 97.5))]
    for nm, c in (("any kinds", ~same), ("same kind", same)): res[nm] = {n: ci(mean(n, c)) for n in S} | {f"greybox minus {n}": ci(mean("greybox", c) - mean(n, c)) for n in list(S)[1:]}
    (R / "results/t1/g90_forced_choice.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=1)); print("G90 ANALYZE DONE")
