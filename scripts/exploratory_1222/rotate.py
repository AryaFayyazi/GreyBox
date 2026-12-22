"""Rotate the residual stream of a real chat model (Qwen2.5-7B) through its weights: outputs must not move, coordinates must.
Compares hidden states, answers, a linear probe and a distance-based detector on the original and the rotated network."""
import json, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/arya/graybox/src"); sys.path.insert(0, "/home/arya/graybox/scripts")
import importlib.util
sp = importlib.util.spec_from_file_location("l2", "/home/arya/graybox/scripts/12_l2_run.py"); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT = "/tmp/claude-1006/s/741388786272/scratchpad/t5d/"
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 40); torch.set_grad_enabled(False)
NK = int(sys.argv[2]) if len(sys.argv) > 2 else 60
m = L.MODELS["qwen25_7b"]; path = L.path_of(m["hf"]); tok = AutoTokenizer.from_pretrained(path)
M = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval()
C = pd.read_parquet(L.L2 / "contexts.parquet"); C["i"] = np.arange(len(C)); T = C[C.split == "confirm"].groupby("source").head(NK)
short = [t[:1200] for t in T.text]
QS = [q for k, q in L.BATTERY_V2 if k in ("H01", "T01", "A01", "I05", "E01", "P01", "F06", "H10")]
yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes", " yes")]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No", " no")]
LAYER = 25                                                          # hidden_states index used for this model
def run(tag):
    t0 = time.time(); H, LP, P = [], [], []
    for n, t in enumerate(short):
        o = M(**tok(L.render(tok, t, m), return_tensors="pt", add_special_tokens=False), output_hidden_states=True, logits_to_keep=1)
        H.append(o.hidden_states[LAYER][0, -1].numpy().copy()); LP.append(torch.log_softmax(o.logits[0, -1], -1).numpy().copy())
        qs = [tok(L.render(tok, t, m, q), add_special_tokens=False).input_ids for q in QS]; ml = max(map(len, qs)); pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (ml - len(a)) + a for a in qs]); att = torch.tensor([[0] * (ml - len(a)) + [1] * len(a) for a in qs]); pos = (att.cumsum(-1) - 1).clamp(min=0)
        pr = torch.softmax(M(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=1).logits[:, -1], -1).numpy(); py, pn = pr[:, yes].sum(1), pr[:, no].sum(1); P.append((py + 1e-6) / (py + pn + 2e-6))
        if n % 20 == 0: print(tag, n, round(time.time() - t0), "s", flush=True)
    e = tok(L.render(tok, "Name three animals that live in the sea.", m), return_tensors="pt", add_special_tokens=False)
    g = tok.decode(M.generate(**e, max_new_tokens=40, do_sample=False)[0, e.input_ids.shape[1]:], skip_special_tokens=True)
    return np.stack(H), np.stack(LP), np.stack(P), g
A = run("original")
W = M.model; d = M.config.hidden_size; E0 = W.embed_tokens.weight.data; head = M.lm_head.weight.data.clone()
G = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))[0]
rd = lambda w, gm: (w.double() * gm.double() @ G.T).float()         # reads: fold the norm gain, then rotate
wr = lambda w: (G @ w.double()).float()                             # writes
W.embed_tokens.weight = torch.nn.Parameter((E0.double() @ G.T).float())
for b in W.layers:
    a, c = b.input_layernorm.weight.data, b.post_attention_layernorm.weight.data
    for l in (b.self_attn.q_proj, b.self_attn.k_proj, b.self_attn.v_proj): l.weight.data = rd(l.weight.data, a)
    for l in (b.mlp.gate_proj, b.mlp.up_proj): l.weight.data = rd(l.weight.data, c)
    b.self_attn.o_proj.weight.data = wr(b.self_attn.o_proj.weight.data); b.mlp.down_proj.weight.data = wr(b.mlp.down_proj.weight.data); a.fill_(1); c.fill_(1)
M.lm_head.weight = torch.nn.Parameter(rd(head, W.norm.weight.data)); W.norm.weight.data.fill_(1)
B = run("rotated")
np.savez_compressed(OUT + "rotate.npz", H0=A[0], H1=B[0], P0=A[2], P1=B[2], source=T.source.values.astype(str), idx=T.i.values, G_row=G.numpy()[:4])
GH = (torch.tensor(A[0]).double() @ G.T).numpy(); cs = lambda X, Y: (X * Y).sum(1) / np.linalg.norm(X, axis=1) / np.linalg.norm(Y, axis=1)
tv = 0.5 * np.abs(np.exp(A[1]) - np.exp(B[1])).sum(1); D = lambda X: 1 - (X / np.linalg.norm(X, axis=1, keepdims=True)) @ (X / np.linalg.norm(X, axis=1, keepdims=True)).T
out = dict(n=len(short), max_tv=float(tv.max()), mean_tv=float(tv.mean()), top1_same=float((A[1].argmax(1) == B[1].argmax(1)).mean()), max_dP=float(np.abs(A[2] - B[2]).max()), cos_same_context=float(cs(A[0], B[0]).mean()), cos_to_G_h=float(cs(GH, B[0]).min()),
           max_dist_change=float(np.abs(D(A[0].astype(np.float64)) - D(B[0].astype(np.float64))).max()), text_same=A[3] == B[3], text=A[3], text_rot=B[3])
json.dump(out, open(OUT + "rotate.json", "w"), indent=1); print(json.dumps(out, indent=1))
