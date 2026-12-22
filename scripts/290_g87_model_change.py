#!/usr/bin/env python
"""G87 (docs/prereg_G87_model_change.md): the inputs stay fixed and the MODEL changes. Does the change of the answers track the change of the hidden geometry?
  stage=prep  cond=<c>    (CPU) weights of an edited model -> /data/models/graybox_ws/outputs/g87/weights/<c>
  stage=gen   cond=<c>    (GPU) P(yes) on the 88 questions and 8 replies, vLLM
  stage=hidden cond=<c>   (GPU) state at the last token at the stored depths
  stage=embed             (GPU/CPU) replies -> two embedding models
  stage=analyze split=dev|test   (CPU) -> results/t1/g87_model_change[_DEV].json
Every variant gets the chat template and the tokenizer of its original, so all inputs are identical token by token.
"""
import importlib.util, itertools, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); OUT = Path("/data/models/graybox_ws/outputs/g87"); WT = OUT / "weights"
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g = mod("g", "129_infogeom.py"); L = mod("l2", "12_l2_run.py"); L2 = g.L2
# condition: (original, source). source: hub id | lora:<hub id> | ablate:<direction>
ORIG = ["llama31_8b", "qwen25_7b", "qwen3_8b", "olmo3_7b", "mistral7b"]
COND = {"llama_base": ("llama31_8b", "meta-llama/Llama-3.1-8B"), "llama_r1": ("llama31_8b", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"), "llama_code": ("llama31_8b", "lora:yuvraj17/EvolCodeLlama-3.1-8B-Instruct"), "llama_uncensored": ("llama31_8b", "lora:reissbaker/llama-3.1-8b-abliterated-lora"),
        "llama_abl_refusal": ("llama31_8b", "ablate:refusal"), "llama_abl_film": ("llama31_8b", "ablate:film"), "llama_abl_random": ("llama31_8b", "ablate:random"),
        "qwen25_base": ("qwen25_7b", "Qwen/Qwen2.5-7B"), "qwen25_math": ("qwen25_7b", "Qwen/Qwen2.5-Math-7B-Instruct"), "qwen25_r1": ("qwen25_7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
        "qwen25_abl_refusal": ("qwen25_7b", "ablate:refusal"), "qwen25_abl_film": ("qwen25_7b", "ablate:film"), "qwen25_abl_random": ("qwen25_7b", "ablate:random"),
        "qwen3_base": ("qwen3_8b", "Qwen/Qwen3-8B-Base"), "qwen3_guard": ("qwen3_8b", "Qwen/Qwen3Guard-Gen-8B"), "olmo3_sft": ("olmo3_7b", "allenai/Olmo-3-7B-Instruct-SFT"), "mistral_base": ("mistral7b", "mistralai/Mistral-7B-v0.3")} | {f"same_{o}": (o, L.MODELS[o]["hf"]) for o in ORIG}
C = g.contexts(); src = C.source.values.astype(object); DEV = np.where(C.split.values == "dev")[0]; TEST = np.where(C.split.values == "confirm")[0]; SEL = np.random.default_rng(0).choice(DEV, 1000, replace=False)
PILOT = np.sort(np.random.default_rng(87).choice(np.setdiff1d(DEV, SEL), 1000, replace=False)); ROW = np.concatenate([PILOT, TEST])       # 1,000 development and all 1,440 test inputs
def layer(o): return g.select_layer(o, SEL)[0]
def path(c): o, s = COND[c]; return str(WT / c) if ":" in s else L.path_of(s)


def prep(c):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    o, s = COND[c]; base = L.path_of(L.MODELS[o]["hf"]); kind, what = s.split(":"); m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    if kind == "lora":
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, snapshot_download(what, cache_dir="/data/models", local_files_only=True)).merge_and_unload()
    else:                                                   # remove one direction from everything that is written to the hidden space
        H = g.hidden(o)[0][:, 2]                            # the 62% depth
        mu = lambda *k: H[[i for i in DEV if str(src[i]) in k]].mean(0); names = sorted(set(map(str, src))); print(names)
        r = {"refusal": lambda: mu("harmful") - mu("benign"), "film": lambda: mu("sst2") - mu("wiki"), "random": lambda: np.random.default_rng(870).standard_normal(H.shape[1])}[what](); r = torch.tensor(r / np.linalg.norm(r), dtype=torch.float32); B = m.model
        with torch.no_grad():
            B.embed_tokens.weight -= torch.outer(B.embed_tokens.weight @ r, r)
            for b in B.layers:
                for w in (b.self_attn.o_proj.weight, b.mlp.down_proj.weight): w -= torch.outer(r, r @ w)
    m.to(torch.bfloat16).save_pretrained(WT / c); AutoTokenizer.from_pretrained(base).save_pretrained(WT / c); print("PREP DONE", c, flush=True)


def gen(c):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    o, _ = COND[c]; m = L.MODELS[o]; tp = L.path_of(m["hf"]); tok = AutoTokenizer.from_pretrained(tp); T = C.text.values[ROW]; Q = L.BATTERY_V2; t0 = time.time(); os.environ["TOKENIZERS_PARALLELISM"] = "true"
    llm = LLM(model=path(c), tokenizer=tp, enable_prefix_caching=True, max_model_len=4096, gpu_memory_utilization=.85, max_logprobs=20)
    enc = lambda ps: [{"prompt_token_ids": i} for i in tok(list(ps), add_special_tokens=False)["input_ids"]]
    a = llm.generate(enc([L.render(tok, t, m, q) for t in T for _, q in Q]), SamplingParams(max_tokens=1, temperature=1., logprobs=20, seed=0)); y = np.array([L.yes_no(x.outputs[0].logprobs[0]) for x in a], np.float32).reshape(len(T), len(Q), 2)
    r = llm.generate(enc([L.render(tok, t, m) for t in T]), SamplingParams(n=8, max_tokens=128, temperature=1., seed=1)); d = OUT / c; d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "psi.npz", p_yes=y[..., 0], p_no=y[..., 1], row=ROW); json.dump([[z.text for z in x.outputs] for x in r], open(d / "replies.json", "w")); print("G87 GEN DONE", c, "median yes+no mass", float(np.median(y.sum(-1))), round(time.time() - t0), "s", flush=True)


def hidden(c):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    o, _ = COND[c]; m = L.MODELS[o]; tok = AutoTokenizer.from_pretrained(L.path_of(m["hf"])); net = AutoModelForCausalLM.from_pretrained(path(c), dtype=torch.bfloat16, device_map="cuda").eval(); ly = [int(x) for x in np.load(L2 / o / "hidden.npz")["layers"]]; H = []
    with torch.no_grad():
        for t in C.text.values[ROW]: h = net(input_ids=tok(L.render(tok, t, m), add_special_tokens=False, return_tensors="pt")["input_ids"].cuda(), output_hidden_states=True, logits_to_keep=1).hidden_states; H.append(np.stack([h[l][0, -1].float().cpu().numpy() for l in ly]))
    np.savez_compressed(OUT / c / "hidden.npz", h=np.stack(H).astype(np.float32), layers=ly, row=ROW); print("G87 HIDDEN DONE", c, flush=True)


def embed():
    import torch
    from sentence_transformers import SentenceTransformer
    for n, hf in (("mpnet", "sentence-transformers/all-mpnet-base-v2"), ("qemb06", "Qwen/Qwen3-Embedding-0.6B")):
        E = SentenceTransformer(L.path_of(hf) if False else __import__("huggingface_hub").snapshot_download(hf, cache_dir="/data/models/graybox_ws/hf", local_files_only=True), device="cuda" if torch.cuda.is_available() else "cpu"); E.max_seq_length = 256
        for c in COND: x = json.load(open(OUT / c / "replies.json")); v = E.encode([z if z.strip() else "(empty)" for y in x for z in y], batch_size=256, normalize_embeddings=True); np.save(OUT / c / f"replies_{n}.npy", v.reshape(len(x), 8, -1).mean(1).astype(np.float32))
    print("G87 EMBED DONE", flush=True)


from scipy.stats import rankdata
def rk(D): v = rankdata(D[np.triu_indices(len(D), 1)]); return (v - v.mean()) / v.std()
def partial(x, y, Z): Q, _ = np.linalg.qr(np.stack(Z, 1)); a, b = x - Q @ (Q.T @ x), y - Q @ (Q.T @ y); return float(a @ b / np.sqrt((a @ a) * (b @ b)))
def readings(c, s, seed):
    """rank vectors of the distances of one model on inputs s: 8 sampled answers, hidden states (all depths), reply embeddings"""
    z = np.load(OUT / c / "psi.npz"); p = np.clip((z["p_yes"][s] + 1e-6) / (z["p_yes"][s] + z["p_no"][s] + 2e-6), 0, 1).astype(np.float64); k = np.random.default_rng(seed).binomial(8, p); b = rk(np.sqrt(np.maximum(g.sq_dist(g.theta_sampled(k, 8)) - 2 * p.shape[1] / 8.5, 0)))
    H = np.load(OUT / c / "hidden.npz")["h"][s].astype(np.float64); return dict(b=b, H=[H[:, j] for j in range(H.shape[1])], mass=float(np.median(z["p_yes"][s] + z["p_no"][s])), p=p, **{e: rk(g.cos_dist(np.load(OUT / c / f"replies_{e}.npy")[s].astype(np.float64))) for e in ("mpnet", "qemb06") if (OUT / c / f"replies_{e}.npy").exists()})


def analyze(split):
    s = np.arange(1000) if split == "dev" else np.arange(1000, len(ROW)); kind = src[ROW[s]].astype(str); same = rk((kind[:, None] != kind[None]).astype(float)); res = {"split": split, "n": len(s), "changes": {}}; f = lambda x: round(float(x), 4); FAM = {}
    for o in ORIG:
        lay = layer(o); cs = [c for c, (a, _) in COND.items() if a == o and not c.startswith("same_") and (OUT / c / "hidden.npz").exists()]; O = readings(f"same_{o}", s, 1); O["h"] = rk(g.cos_dist(O["H"][lay])); V = {c: readings(c, s, 2 + i) for i, c in enumerate(cs)}
        for c in cs: V[c]["h"] = rk(g.cos_dist(V[c]["H"][lay]))
        ctl = lambda q: [O["h"], O[q], same]; mat = {q: np.array([[partial(V[a][q], V[b]["h"], ctl(q)) for b in cs] for a in cs]) for q in ("b", "mpnet", "qemb06") if q in O}
        for i, c in enumerate(cs): res["changes"][c] = {"original": o, "mass": f(V[c]["mass"]), "hidden agreement with the original": f(V[c]["h"] @ O["h"] / len(same)), "answers agreement with the original": f(V[c]["b"] @ O["b"] / len(same)), "mean absolute change of P(yes)": f(np.abs(V[c]["p"] - O["p"]).mean()), **{q: f(mat[q][i, i]) for q in mat}, "answers against the states of the other variants": [f(mat["b"][i, j]) for j in range(len(cs)) if j != i]}; print(c, res["changes"][c], flush=True)
        FAM[o] = (cs, mat)
    for q in ("b", "mpnet", "qemb06"):
        F = [np.array(FAM[o][1][q]) for o in ORIG if len(FAM[o][0]) > 1 and q in FAM[o][1]]; rg = np.random.default_rng(871)
        if F: ob = sum(np.trace(x) for x in F); t = np.array([sum(x[range(len(x)), rg.permutation(len(x))].sum() for x in F) for _ in range(100000)]); res[f"pairing_{q}"] = {"own": f(ob / sum(map(len, F))), "random pairing": f(t.mean() / sum(map(len, F))), "p": f((1 + (t >= ob - 1e-12).sum()) / 100001), "own is best": int(sum((x.argmax(1) == np.arange(len(x))).sum() for x in F)), "of": int(sum(map(len, F)))}
    res["matrices"] = {o: {"variants": v[0], **{q: v[1][q].round(4).tolist() for q in v[1]}} for o, v in FAM.items()}; (R / f"results/t1/g87_model_change{'_DEV' if split == 'dev' else ''}.json").write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k.startswith("pairing")}, "G87 ANALYZE DONE", split)


if __name__ == "__main__":
    a = dict(x.split("=", 1) for x in sys.argv[1:]); {"prep": lambda: prep(a["cond"]), "gen": lambda: gen(a["cond"]), "hidden": lambda: hidden(a["cond"]), "embed": embed, "analyze": lambda: analyze(a["split"])}[a["stage"]]()
