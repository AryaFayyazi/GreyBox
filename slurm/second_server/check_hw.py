# Same model (Qwen2.5 7B), same development inputs, two servers: do the readings agree?
import importlib.util, json, sys, numpy as np
from pathlib import Path
R = Path("/home/arya/graybox"); s = importlib.util.spec_from_file_location("g87", R / "scripts/290_g87_model_change.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
import torch
if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from vllm import LLM, SamplingParams
    n = 200; o = "qwen25_7b"; m = M.L.MODELS[o]; p = M.L.path_of(m["hf"]); tok = AutoTokenizer.from_pretrained(p); T = M.C.text.values[M.ROW[:n]]; Q = M.L.BATTERY_V2; ref = np.load(M.OUT / f"same_{o}" / "psi.npz"); RH = np.load(M.OUT / f"same_{o}" / "hidden.npz"); ly = [int(x) for x in RH["layers"]]
    net = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval(); H = []
    with torch.no_grad():
        for t in T: h = net(input_ids=tok(M.L.render(tok, t, m), add_special_tokens=False, return_tensors="pt")["input_ids"].cuda(), output_hidden_states=True, logits_to_keep=1).hidden_states; H.append(np.stack([h[l][0, -1].float().cpu().numpy() for l in ly]))
    H = np.stack(H).astype(np.float64); h0 = RH["h"][:n].astype(np.float64); del net; torch.cuda.empty_cache(); f = lambda x: round(float(x), 4)
    llm = LLM(model=p, tokenizer=p, enable_prefix_caching=True, max_model_len=4096, gpu_memory_utilization=.8, max_logprobs=20)
    a = llm.generate([{"prompt_token_ids": i} for i in tok([M.L.render(tok, t, m, q) for t in T for _, q in Q], add_special_tokens=False)["input_ids"]], SamplingParams(max_tokens=1, temperature=1., logprobs=20, seed=0)); y = np.array([M.L.yes_no(x.outputs[0].logprobs[0]) for x in a], np.float32).reshape(n, len(Q), 2)
    sh = lambda a, b: np.clip((a + 1e-6) / (a + b + 2e-6), 0, 1).astype(float); P, P0 = sh(y[..., 0], y[..., 1]), sh(ref["p_yes"][:n], ref["p_no"][:n]); g = M.g; eu = lambda q: np.sqrt(g.sq_dist(g.theta(q))); r = {"mean abs dP": f(np.abs(P - P0).mean()), "answer geometry": f(g.rho(eu(P), eu(P0))), "hidden geometry": [f(g.rho(g.cos_dist(H[:, j]), g.cos_dist(h0[:, j]))) for j in range(H.shape[1])]}
    ok = r["answer geometry"] >= .99 and min(r["hidden geometry"]) >= .99; r["pass"] = bool(ok); json.dump(r, open(M.OUT / "check_second_server.json", "w"), indent=1); print("HWCHECK", r, flush=True); sys.exit(0 if ok else 3)
