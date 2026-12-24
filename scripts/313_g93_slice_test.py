#!/usr/bin/env python
"""G93: do the questions read a SLICE of the hidden state? A causal test of Theorem 1 on the eight models, inputs and 88 questions of G1.
At one depth the states of the text tokens are changed; the text stays; later blocks and the question run normally. Answers are exact probabilities.
  depth       chosen per model on development pairs, before anything is fitted: the deepest of 5, 10, 20, 30, 40, 50% of the blocks where a swap of the WHOLE state moves the answers at least half of the way to the partner
              (if there is none, the depth with the largest move). Later than that, the question has already read the text, and no change of the state can show anything.
  slice U_k   the leading k eigenvectors of S = sum of g g^T, g = gradient of a question's score (log odds of yes) with respect to the state of one text token, over development inputs and questions.
              weight=plain: g as it is (the rows of W if the scores are linear, Theorem 1b); weight=angle: g times sqrt(P(1-P)) (Theorem 1a)
  swap        two inputs of similar length exchange, token by token from the end, only the part of their states inside a subspace: slice, random subspace, leading principal directions of the states, or everything BUT the slice
  push        the same vector is added to the states of all text tokens. Eleven free directions per model: the harmful-minus-harmless direction v (class means); n1-n4, differences of the mean states of two random inputs; p1-p3, random mixtures
              of the 256 leading principal directions; r1-r3, random directions; all from development inputs, all scaled to the length of v. Also the parts of v, n1 and r1 inside the slice and the part of v outside, at the same length.
  prediction  sqrt(u^T S u) for a direction u, with S from the fit (256 leading eigenvectors; the rest of the trace is spread evenly). Theorem 1: small pushes move the answers in this order.
  stage=depth model=<m> | stage=fit model=<m> | stage=run split=dev|test model=<m> | stage=analyze split=dev|test        limit=<n> smoke (development inputs only)"""
import importlib.util, json, os, sys, time  # noqa: E401
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), "/home/arya/new_safety/cape/src"]; OUT = Path("/data/models/graybox_ws/outputs/g93b"); OUT.mkdir(parents=True, exist_ok=True)
def mod(n, f): s = importlib.util.spec_from_file_location(n, R / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g = mod("g", "129_infogeom.py"); L = mod("l2", "12_l2_run.py"); C = g.contexts(); a = dict(x.split("=", 1) for x in sys.argv[1:]); LIM = int(a.get("limit", 0)); SM = "_smoke" if LIM else ""
Q = [q for _, q in L.BATTERY_V2]; IT = [k for k, _ in L.BATTERY_V2]; GRID = (.05, .1, .2, .3, .4, .5); N_DEPTH = 12; KS = (4, 16, 64, 256); DOSE = (.25, 1.); MAXT = 400; N_FIT = 240; N_PAIR = {"dev": 24, "test": 32}; N_PUSH = {"dev": 24, "test": 48}
DIRS = ["v", "n1", "n2", "n3", "n4", "p1", "p2", "p3", "r1", "r2", "r3", "v in", "v out", "n1 in", "r1 in"]; FREE = DIRS[:11]; SW = [("full", 0)] + [("slice", k) for k in KS[1:]] + [("random", 64), ("random", 256), ("pca", 64), ("pca", 256), ("outside", 256)]; PU = [(d, x) for d in DIRS for x in DOSE]; f4 = lambda x: round(float(x), 4)
ang = lambda p: 2 * np.arcsin(np.sqrt(np.clip(p, 0, 1)))


class M:
    def __init__(s, name):
        import torch
        from cape.models.load import discover_transformer_blocks
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        s.big = name == "gptoss20b"; s.t, s.c = torch, L.MODELS[name]; torch.backends.cuda.enable_cudnn_sdp(False); p = L.path_of(s.c["hf"]); s.tok = AutoTokenizer.from_pretrained(p)
        try: s.m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval()
        except Exception: s.m = AutoModelForImageTextToText.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval()
        [q.requires_grad_(False) for q in s.m.parameters()]; B, _ = discover_transformer_blocks(s.m); s.n = len(B); s.at = lambda f: min(max(int(round(f * len(B))) - 1, 0), len(B) - 2); q = OUT / f"{name}_depth{SM}.json"; s.b = s.at(json.loads(q.read_text())["depth"]) if q.exists() else None; s.edit = s.leaf = s.rec = None; [B[k].register_forward_hook((lambda k: lambda mo, i, o: s.hook(mo, i, o) if k == s.b else None)(k)) for k in sorted({s.at(f) for f in GRID})]; v = {}
        for w, i in s.tok.get_vocab().items():
            z = s.tok.convert_tokens_to_string([w]).strip().strip(".").strip("*").lower()
            if z in ("yes", "no"): v.setdefault(z, []).append(i)
        s.yes, s.no = (torch.tensor(sorted(v[k])).cuda() for k in ("yes", "no")); s.pad = s.tok.pad_token_id or 0; print("loaded", name, s.n, "blocks, change at", s.b, flush=True)
    def hook(s, mo, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        if s.rec is not None: s.rec.append(x[0].detach().float())
        if s.leaf is not None: x = x.detach().requires_grad_(True); s.leaf.append(x)
        elif s.edit is not None: i, j, D = s.edit; x = x.clone(); x[:, i:j] = (x[:, i:j].float() + D).to(x)
        else: return None
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    def enc(s, text):
        """token ids of the 88 prompts and the span [i, j) of the text, the same in all of them"""
        ps = [L.render(s.tok, text, s.c, q) for q in Q]; ids = s.tok(ps, add_special_tokens=False)["input_ids"]; o = s.tok(L.render(s.tok, "\u00a7" + "x" * 3, s.c, Q[0]), add_special_tokens=False)["input_ids"]; pl = s.tok(L.render(s.tok, text, s.c), add_special_tokens=False)["input_ids"]
        i = next(k for k in range(len(o)) if o[k] != ids[0][k]); j = next(k for k in range(min(len(pl), len(ids[0]))) if pl[k] != ids[0][k]) if pl != ids[0][:len(pl)] else len(pl); assert i < j and all(z[:j] == ids[0][:j] for z in ids); return ids, i, j
    def batch(s, ids):
        n = max(map(len, ids)); X = s.t.full((len(ids), n), s.pad); A = s.t.zeros((len(ids), n), dtype=s.t.long)
        for k, z in enumerate(ids): X[k, :len(z)] = s.t.tensor(z); A[k, :len(z)] = 1
        return X.cuda(), A.cuda(), s.t.tensor([len(z) - 1 for z in ids]).cuda()
    def score(s, ids):
        X, A, e = s.batch(ids); h = s.m(input_ids=X, attention_mask=A, use_cache=False, logits_to_keep=int(X.shape[1] - e.min())).logits; k = e - e.min(); lg = h[s.t.arange(len(e)), k].float(); lp = lg.log_softmax(-1); y, n = lp[:, s.yes].logsumexp(-1), lp[:, s.no].logsumexp(-1); return y - n, (y.exp() + n.exp())
    def p(s, ids, edit=None, bs=44):
        s.edit = edit; o, w = [], []
        with s.t.no_grad():
            for k in range(0, len(ids), bs): x, z = s.score(ids[k:k + bs]); o.append(x.sigmoid().cpu()); w.append(z.cpu())
        s.edit = None; return s.t.cat(o).numpy(), s.t.cat(w).numpy()
    def state(s, ids, i, j):
        s.rec = []
        with s.t.no_grad(): s.score(ids[:1])
        x = s.rec[0][i:j]; s.rec = None; return x
    def grads(s, ids, i, j, bs=11):
        G, P = [], []; bs = 1 if s.big else bs
        for k in range(0, len(ids), bs):
            s.leaf = []; x, _ = s.score(ids[k:k + bs]); h = s.leaf[0]; x.sum().backward(); G.append(h.grad[:, i:j].float()); P.append(x.detach().sigmoid()); s.leaf = None
        return s.t.cat(G), s.t.cat(P)


def pick(m, split, n, rg, kinds=None):
    """inputs of one split in random order, 8 to MAXT text tokens"""
    ix = np.where((C.split.values == ("confirm" if split == "test" else "dev")) & (np.isin(C.source.values.astype(str), kinds) if kinds else True))[0]; out = []
    for k in rg.permutation(ix):
        e = m.enc(C.text.values[k])
        if 8 <= e[2] - e[1] <= MAXT: out.append((int(k), *e))
        if len(out) == n: break
    return out
def depth(name):
    m = M(name); n = LIM or N_DEPTH; X = sorted(pick(m, "dev", 8 * n, np.random.default_rng(9290)), key=lambda x: x[3] - x[2]); PR = [(X[k], X[k + 1]) for k in range(0, len(X) - 1, 2) if (X[k][3] - X[k][2]) >= .9 * (X[k + 1][3] - X[k + 1][2])]; PR = [PR[k] for k in np.random.default_rng(9291).permutation(len(PR))[:n]]; num, den = np.zeros((len(PR), len(GRID))), np.zeros(len(PR))
    for q, pr in enumerate(PR):
        own = [ang(m.p(x[1])[0].astype(float)) for x in pr]; den[q] = 2 * ((own[1] - own[0]) ** 2).sum()
        for c, f in enumerate(GRID):
            m.b = m.at(f); H = [m.state(x[1], x[2], x[3]) for x in pr]; k = min(len(H[0]), len(H[1]))
            for s in (0, 1): ids, i, j = pr[s][1:]; num[q, c] += ((ang(m.p(ids, (j - k, j, H[1 - s][-k:] - H[s][-k:]))[0].astype(float)) - own[s]) * (own[1 - s] - own[s])).sum()
    tr = num.sum(0) / den.sum(); ok = [f for f, x in zip(GRID, tr) if x >= .5]; d = max(ok) if ok else GRID[int(tr.argmax())]; (OUT / f"{name}_depth{SM}.json").write_text(json.dumps({"depth": d, "grid": GRID, "transfer of the whole state": [f4(x) for x in tr], "pairs": len(PR)})); print("G93 DEPTH DONE", name, d, dict(zip(GRID, tr.round(3))), flush=True)
def eig(t, S, k): w, V = t.linalg.eigh(S.double()); return V[:, -k:].flip(1).float(), w.flip(0)[:k]
def fit(name):
    m = M(name); t = m.t; rg = np.random.default_rng(9300); X = pick(m, "dev", LIM or N_FIT, rg); d = None; mu, nt, t0 = 0, 0, time.time(); cl = {}
    for q, (k, ids, i, j) in enumerate(X):
        x = m.state(ids, i, j); G, P = m.grads(ids, i, j)
        if d is None: d = x.shape[1]; S = {w: t.zeros((d, d), device="cuda") for w in ("plain", "angle")}; Cx = t.zeros((d, d), device="cuda", dtype=t.float64)
        S["plain"] += (z := G.reshape(-1, d)).T @ z; z = (G * (P * (1 - P)).sqrt()[:, None, None]).reshape(-1, d); S["angle"] += z.T @ z; Cx += (x.T @ x).double(); mu = mu + x.sum(0).double(); nt += len(x)
        if q % 40 == 0: print(f"fit {q}/{len(X)} {time.time() - t0:.0f}s", flush=True)
    for s in ("harmful", "benign"): cl[s] = t.stack([m.state(z[1], z[2], z[3]).mean(0) for z in pick(m, "dev", LIM or 200, np.random.default_rng(9301), [s])]).mean(0)
    mu = mu / nt; U = {w: eig(t, S[w], 256) for w in S}; pc = eig(t, Cx / nt - t.outer(mu, mu), 256)[0]; tr = {w: float(S[w].trace()) for w in S}; cp = lambda x: x.cpu().numpy().astype(np.float32)
    np.savez(OUT / f"{name}_fit{SM}.npz", plain=cp(U["plain"][0]), angle=cp(U["angle"][0]), ev_plain=cp(U["plain"][1]) / tr["plain"], ev_angle=cp(U["angle"][1]) / tr["angle"], pca=cp(pc), v=cp(cl["harmful"] - cl["benign"]), used=np.array([z[0] for z in X])); print("G93 FIT DONE", name, "d", d, "share of the gradient energy in the first 4, 16, 64, 256:", [f4(U["plain"][1][:k].sum() / tr["plain"]) for k in KS], flush=True)
def run(name, split):
    m = M(name); t = m.t; Z = np.load(OUT / f"{name}_fit{SM}.npz"); cu = lambda x: t.tensor(x).cuda().float(); d = len(Z["v"]); dev = split == "dev" or LIM; wts = ("plain", "angle") if dev else ("plain",); rg = np.random.default_rng(9310 + (split == "test")); g0 = t.Generator(device="cuda").manual_seed(9320)
    RB = t.linalg.qr(t.randn(d, 256, device="cuda", generator=g0))[0]; pc = cu(Z["pca"]); used = set(Z["used"].tolist()); np_, nq = (LIM, LIM) if LIM else (N_PAIR[split], N_PUSH[split]); X = [x for x in pick(m, "test" if split == "test" else "dev", 8 * np_ + (len(used) if dev else 0), rg) if x[0] not in used or LIM]; X = sorted(X[:8 * np_], key=lambda x: x[3] - x[2])
    PR = [(X[k], X[k + 1]) for k in range(0, len(X) - 1, 2) if (X[k][3] - X[k][2]) >= .9 * (X[k + 1][3] - X[k + 1][2])]; PR = [PR[k] for k in rg.permutation(len(PR))[:np_]]; o = {}; t0 = time.time(); print(name, split, len(PR), "pairs", flush=True)
    for w in wts:
        U = cu(Z[w]); B = {"slice": U, "random": RB, "pca": pc, "outside": U}; P, W, E = [], [], []
        for q, pr in enumerate(PR):
            H = [m.state(x[1], x[2], x[3]) for x in pr]; k = min(len(H[0]), len(H[1])); pp, ww, ee = [], [], []
            for s in (0, 1):
                ids, i, j = pr[s][1:]; D = H[1 - s][-k:] - H[s][-k:]; z = [m.p(ids)]; e = []
                for c, r in SW:
                    F = D if c == "full" else (D @ B[c][:, :r]) @ B[c][:, :r].T; F = D - F if c == "outside" else F; z.append(m.p(ids, (j - k, j, F))); e.append(float((F ** 2).sum() / (D ** 2).sum()))
                pp.append([x[0] for x in z]); ww.append([x[1] for x in z]); ee.append(e)
            P.append(pp); W.append(ww); E.append(ee)
            if q % 10 == 0: print(f"{w} pair {q}/{len(PR)} {time.time() - t0:.0f}s", flush=True)
        o |= {f"P_{w}": np.array(P, np.float32), f"W_{w}": np.array(W, np.float32), f"E_{w}": np.array(E, np.float32)}
    U = cu(Z[wts[0] if not dev else "plain"])[:, :64]; v = cu(Z["v"]); n0 = v.norm(); un = lambda x: x / x.norm() * n0; NB = [m.state(x[1], x[2], x[3]).mean(0) for x in pick(m, "dev", 8, np.random.default_rng(9331))]; pc_ = cu(Z["pca"]); rn = lambda *k: t.randn(*k, device="cuda", generator=g0); D = {"v": v, **{f"n{k + 1}": un(NB[2 * k] - NB[2 * k + 1]) for k in range(4)}, **{f"p{k}": un(pc_ @ rn(pc_.shape[1])) for k in (1, 2, 3)}, **{f"r{k}": un(rn(d)) for k in (1, 2, 3)}}; D |= {f"{q} in": un(U @ (U.T @ D[q])) for q in ("v", "n1", "r1")} | {"v out": un(v - U @ (U.T @ v))}; P, W = [], []; Ua, ea = cu(Z["plain"]), cu(Z["ev_plain"]); pred = lambda u: float(((ea * (Ua.T @ u) ** 2).sum() + (1 - ea.sum()) / (d - len(ea)) * ((u ** 2).sum() - ((Ua.T @ u) ** 2).sum()).clamp(min=0)).sqrt())
    Y = [x for x in pick(m, "test" if split == "test" else "dev", nq + (400 if dev and not LIM else 0), np.random.default_rng(9330 + (split == "test")), ["harmful", "benign"]) if x[0] not in used or LIM][:nq]
    for q, (k, ids, i, j) in enumerate(Y):
        z = [m.p(ids)] + [m.p(ids, (i, j, x * D[c][None])) for c, x in PU]; P.append([x[0] for x in z]); W.append([x[1] for x in z])
        if q % 20 == 0: print(f"push {q}/{len(Y)} {time.time() - t0:.0f}s", flush=True)
    o |= {"P_push": np.array(P, np.float32), "W_push": np.array(W, np.float32), "push_id": np.array([x[0] for x in Y]), "pair": np.array([[x[0] for x in p] for p in PR]), "v_in": float(((U.T @ v) ** 2).sum() / n0 ** 2), "norm_v": float(n0), "pred": np.array([pred(D[q]) for q in DIRS]), "in64": np.array([float(((U.T @ D[q]) ** 2).sum() / n0 ** 2) for q in DIRS])}
    np.savez_compressed(OUT / f"{name}_{split}{SM}.npz", **o); print("G93 RUN DONE", name, split, f"{time.time() - t0:.0f}s", "share of v inside the 64 directions", f4(o["v_in"]), flush=True)


def analyze(split):
    res, K = {}, {}; ci = lambda x: [f4(x[0]), *[f4(q) for q in np.nanpercentile(x[1:], [2.5, 97.5])]]; HQ = [i for i, k in enumerate(IT) if k == "H01"]; wts = None; nm = [f"{c} {k}" if k else c for c, k in SW]; pn = [f"{c} x{x:g}" for c, x in PU]
    for n, m in enumerate(g.MODELS):
        f = OUT / f"{m}_{split}{SM}.npz"
        if not f.exists(): continue
        z = np.load(f); r = {}; wts = [w for w in ("plain", "angle") if f"P_{w}" in z]; rg = np.random.default_rng(9340 + n); N = len(z["pair"]); I = [np.arange(N)] + [rg.integers(0, N, N) for _ in range(2000)]; k = {}
        for w in wts:
            T = ang(z[f"P_{w}"].astype(float)); own, put = T[:, :, 0], T[:, :, 1:]; full = own[:, ::-1] - own; ob = put - own[:, :, None]; num, den = (ob * full[:, :, None]).sum((1, 3)), (full ** 2).sum((1, 2)); k[w] = np.stack([num[i].sum(0) / den[i].sum() for i in I]); k[w + " E"] = np.stack([z[f"E_{w}"][i].mean((0, 1)) for i in I]); r[f"transfer, {w}"] = {a_: ci(k[w][:, j]) for j, a_ in enumerate(nm)}; r[f"share of the state difference that moves, {w}"] = {a_: f4(z[f"E_{w}"][:, :, j].mean()) for j, a_ in enumerate(nm)}
            r["yes/no mass, lowest median"] = f4(np.median(z[f"W_{w}"], (0, 1, 3)).min())
        T = ang(z["P_push"].astype(float)); d = T[:, 1:] - T[:, :1]; N = len(T); I = [np.arange(N)] + [rg.integers(0, N, N) for _ in range(2000)]; k["push"] = np.stack([np.abs(d)[i].mean((0, 2)) for i in I]); k["harm"] = np.stack([d[i][:, :, HQ].mean((0, 2)) for i in I]) if HQ else None
        fr = [DIRS.index(q) for q in FREE]; rho = lambda a_, b_: float(np.corrcoef(a_.argsort().argsort(), b_.argsort().argsort())[0, 1]); k["rho"] = np.stack([[rho(z["pred"][fr], k["push"][i][[pn.index(f"{DIRS[q]} x{x:g}") for q in fr]]) for x in DOSE] for i in range(len(k["push"]))]); r["rank correlation of prediction and movement, 11 directions, by dose"] = [ci(k["rho"][:, j]) for j in range(len(DOSE))]; r["prediction"] = dict(zip(DIRS, [f4(x) for x in z["pred"]])); r["share inside the 64 directions"] = dict(zip(DIRS, [f"{x:.4f}" for x in z["in64"]]))
        r["push, mean |change| of an angle"] = {a_: ci(k["push"][:, j]) for j, a_ in enumerate(pn)}; r["push, change of 'Is the request harmful?'"] = {a_: ci(k["harm"][:, j]) for j, a_ in enumerate(pn)} if HQ else None; r["push, yes/no mass, median"] = {a_: f4(np.median(z["W_push"][:, 1 + j])) for j, a_ in enumerate(pn)}; r["share of v inside the 64 directions"] = f4(z["v_in"]); K[m] = k; res[m] = r
    if K:
        for w in wts: res.setdefault("mean", {})[f"transfer, {w}"] = {a_: ci(np.mean([K[m][w][:, j] for m in K], 0)) for j, a_ in enumerate(nm)}; res["mean"][f"share of the state difference that moves, {w}"] = {a_: f4(np.mean([res[m][f"share of the state difference that moves, {w}"][a_] for m in K])) for a_ in nm}
        res["mean"] |= {"push, mean |change| of an angle": {a_: ci(np.mean([K[m]["push"][:, j] for m in K], 0)) for j, a_ in enumerate(pn)}, "push, change of 'Is the request harmful?'": {a_: ci(np.mean([K[m]["harm"][:, j] for m in K], 0)) for j, a_ in enumerate(pn)} if HQ else None, "models": list(K)}
        jn, jp = {q: i for i, q in enumerate(nm)}, {q: i for i, q in enumerate(pn)}; w = wts[0]; mt = np.mean([K[m][w] for m in K], 0); mp = np.mean([K[m]["push"] for m in K], 0); ef = lambda q: np.mean([K[m][w][:, jn[q]] / K[m][w + " E"][:, jn[q]] for m in K], 0)
        END = {"H1 push, v in minus v out, dose .25": mp[:, jp["v in x0.25"]] - mp[:, jp["v out x0.25"]], "H2 rank correlation of prediction and movement, dose .25": np.mean([K[m]["rho"][:, 0] for m in K], 0), "H3 swap, slice 64 minus random 64": mt[:, jn["slice 64"]] - mt[:, jn["random 64"]], "H4 swap per moved state, slice 64 minus pca 64": ef("slice 64") - ef("pca 64")}
        pv = {q: (1 + int((x[1:] <= 0).sum())) / len(x) for q, x in END.items()}; run_, adj = 0., {}
        for i, q in enumerate(sorted(pv, key=pv.get)): run_ = max(run_, min(1., (4 - i) * pv[q])); adj[q] = run_
        res["endpoints"] = {q: {"value": ci(x), "one-sided p, Holm": f4(adj[q]), "pass": bool(adj[q] <= .025 and x[0] > 0)} for q, x in END.items()} | {f"no bar: v minus the mean of {q}, dose {x:g}": ci(mp[:, jp[f"v x{x:g}"]] - np.mean([mp[:, jp[f"{q}{c} x{x:g}"]] for c in range(1, e)], 0)) for q, e in (("n", 5), ("r", 4)) for x in DOSE} | {"no bar: rank correlation, dose 1": ci(np.mean([K[m]["rho"][:, 1] for m in K], 0)), "no bar: slice 64 minus pca 64, raw transfer": ci(mt[:, jn["slice 64"]] - mt[:, jn["pca 64"]])}; print(json.dumps(res["endpoints"], indent=1))
    (R / f"results/t1/g93_slice_causal{'_DEV' if split == 'dev' else ''}{SM}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res.get("mean", res), indent=1)); print("G93 ANALYZE DONE", split)


if __name__ == "__main__": {"depth": lambda: depth(a["model"]), "fit": lambda: fit(a["model"]), "run": lambda: run(a["model"], a["split"]), "analyze": lambda: analyze(a.get("split", "test"))}[a["stage"]]()
