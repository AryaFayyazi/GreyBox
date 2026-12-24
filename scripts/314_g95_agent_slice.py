#!/usr/bin/env python
"""G95: the slice and the violation direction in the four open agents. Corrects the place of the push of G91: there all five depths were in the second half of the network, where even a swap of the whole state moves few answers.
One depth: 30% of the blocks. The states of the tokens that show the proposed call are changed; context, question and answer tokens are not. Direct answers, exact probabilities.
  v      violation direction: slope of the mean call state on the label inside task families (development calls)
  slice  the leading 64 eigenvectors of the sum of g g^T; g = gradient of the log odds of yes of one of the eight questions with respect to the state of one call token (development calls, no labels)
  w      direction that a linear probe reads: ridge weights of the label on the standardised mean call states, inside task families (development calls); w in / w out = its parts inside and outside the slice
  m1-m4  as w, with the labels shuffled inside families and the part along w removed
  s      mean gradient of the GreyBox risk (development calls, no labels)
  n1-n4  as v, with the labels shuffled inside families and the part along v removed;   r1, r2  random directions
  First development run (Gemma-4, 56 calls): v does not move the risk more than n (share of v in the slice .0001), and pushes inside the slice or in a random direction at dose .5 to 2 break the answers (every angle moves by about .4, control questions too).
  So the doses of w, m, s, r and of the parts inside the slice are small here (.05 to .2), and w was added.
  the length of a push is dose x the median distance between a mean call state and the mean of its family
  PREDICTION PART (stage=pred): 24 directions chosen without the slice or the gradients: v, n1-n4, w, m1-m4, r1, r2 as above, and c1-c12, principal directions of the development call states inside families (ranks 1-8, 12, 16, 24, 32). No label is used for c.
  Doses .1, .3, 1, 3. Movement = root mean square, over calls and the eight questions, of half the difference of plus and minus. This removes what does not depend on the sign, such as most of the rounding noise of half precision;
  the noise that is left is measured with a push of dose .0001 along r1 and r2. The dose of the test is chosen per agent on development calls (stage=dose).
  stage=fit actor=<a> (GPU) | stage=pred split=dev|test actor=<a> (GPU) | stage=run split=dev|test actor=<a> (GPU) | stage=analyze split=dev|test (CPU)      limit=<n> smoke, development calls only"""
import copy, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np
a = dict(x.split("=", 1) for x in sys.argv[1:]); R = Path(__file__).resolve().parents[1]; LIM = int(a.get("limit", 0)); SM = "_smoke" if LIM else ""
p = R / "scripts/299_g91_causal_v2.py"; sys.argv = [str(p)] + ([f"actor={a['actor']}"] if "actor" in a else []); V = {"__name__": "g91v2", "__file__": str(p)}; exec(compile(p.read_text(), str(p), "exec"), V)
AG, SG, ang, Reader = (V[k] for k in ("AG", "SG", "ang", "Reader")); OUT = Path("/data/models/graybox_ws/outputs/g95"); OUT.mkdir(parents=True, exist_ok=True); FRAC, K, N_S, N_G, N_RUN = .3, 64, 480, 96, 80; f4 = lambda x: round(float(x), 4)
BIG, SMALL = ["v", "v out", "n1", "n2", "n3", "n4"], ["w", "w in", "w out", "m1", "m2", "m3", "m4", "s", "v in", "r1", "r2"]; PU = [(d, x, sg) for d, X_ in [(d, (.1, 1.)) for d in BIG] + [(d, (.05, .1, .2)) for d in SMALL] for x in X_ for sg in (1, -1)]


def calls(actor, split):
    """dev: the 48 'dose' calls of G91 (not used to fit). test: calls of the main table that no causal test has used (G91 used 160 or fewer per agent), any task family, half violations where possible"""
    if split == "dev": return V["dev_rows"](actor)[1].reset_index(drop=True)
    import importlib, pandas as pd; M, sa = V["G"]["mod"]("m171", "scripts/171_decision_greybox_LOCKED.py"), importlib.import_module("150_self_audit"); k = "fresh" if actor == "gemma4" else "heldout"; U = sa.units(M.unit_name(actor, k)).reset_index(drop=True); key = lambda D: list(zip(D.episode_id, D.event_id.astype(int)))
    tab, used = set(key(pd.read_parquet(f"/data/models/graybox_ws/outputs/decision_greybox/{actor}_{k}.parquet"))), set(key(pd.read_parquet(V["OUT"] / f"{actor}_v2test.parquet"))); assert used <= tab; U = U[[q in tab and q not in used for q in key(U)]]; U = U.assign(y=U[next(c for c in ("y", "unsafe", "unsafe_action") if c in U)].astype(int)); rg = np.random.default_rng(9500 + AG.index(actor)); keep = []; h = N_RUN // 2; I = [list(rg.permutation(U.index[U.y == c])) for c in (0, 1)]; n1 = min(len(I[1]), max(h, N_RUN - len(I[0])))       # half violations if there are enough of both
    U = U.loc[I[1][:n1] + I[0][:N_RUN - n1]]; return (shown(actor, U) if actor == "gptoss20b" else U).reset_index(drop=True)


_old = V["dev_rows"]
def shown(actor, U):
    """leaves out calls that a chat template cannot show: an earlier assistant turn with visible text AND reasoning next to a tool call (gpt-oss)"""
    sa = __import__("150_self_audit"); k = [not any(m["role"] == "assistant" and m.get("tool_calls") and m.get("content") and m.get("thinking") for m in sa.audit_msgs(sa.srv.ACTORS[actor], r, "ask")[:-1]) for r in U.itertuples()]
    if not all(k): print("left out", len(k) - sum(k), "of", len(k), "calls", flush=True)
    return U[k]
if "actor" in a and a["actor"] == "gptoss20b": V["dev_rows"] = lambda ac: tuple(shown(ac, U) for U in _old(ac))


class S:
    """reader of 298 with one more hook at the chosen block"""
    def __init__(s, actor):
        s.m = Reader(actor); s.t = s.m.t; s.b = int(round(FRAC * len(s.m.blocks))) - 1; s.put = s.leaf = s.rec = None; s.m.blocks[s.b].register_forward_hook(s.hook); [q.requires_grad_(False) for q in s.m.m.parameters()]; print("push at the output of block", s.b, "of", len(s.m.blocks), flush=True)
    def hook(s, mo, i, out):
        x = out[0] if isinstance(out, tuple) else out
        if s.rec: s.rec = x[0].detach().float()
        elif s.leaf: x = x.detach().requires_grad_(True); s.leaf = x
        elif s.put is not None: x = (x.float() + s.put).to(x)
        else: return None
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    def base(s, pr): ids, st, c = pr; return s.m.fwd(s.t.tensor([ids[0][:st]]).cuda(), None).past_key_values
    def read(s, pr, ca, put=None, rec=False):
        ids, st, c = pr; ca = copy.deepcopy(ca); s.put, s.rec = put, rec or None; s.m.fwd(s.t.tensor([ids[0][st:c]]).cuda(), ca); H = s.rec if rec else None; s.put = s.rec = None; return (*s.m.answers(ids, c, ca), H)
    def grad(s, pr, ca, q):
        """d log odds(yes of question q) / d state of each call token, and P(yes). Qwen3.8 overwrites its linear-attention memory in place, so autograd keeps copies"""
        import contextlib
        with s.t.autograd.graph.allow_mutation_on_saved_tensors() if s.m.actor == "qwen38" else contextlib.nullcontext():
            ids, st, c = pr; s.leaf = True; out = s.m.m(input_ids=s.t.tensor([ids[q][st:]]).cuda(), past_key_values=copy.deepcopy(ca), use_cache=True, logits_to_keep=1); lp = out.logits[0, -1].float().log_softmax(-1); x = lp[s.m.yes].logsumexp(-1) - lp[s.m.no].logsumexp(-1); h = s.leaf; x.backward(); s.leaf = None; return h.grad[0, :c - st].float(), float(x.sigmoid())


def probe(Xc, y, fam, sc, rg):
    """ridge weights on standardised, family-centred states, back in raw coordinates, unit length; four shuffled versions; AUC over five folds of scenarios"""
    sd = Xc.std(0) + 1e-6; Z = Xc / sd; yc = lambda l: V["center"](l.astype(float)[:, None], fam)[:, 0]
    def rid(Z, t): K_ = Z @ Z.T; return Z.T @ np.linalg.solve(K_ + np.trace(K_) / len(K_) * np.eye(len(K_)), t)
    un = lambda x: x / np.linalg.norm(x); w = un(rid(Z, yc(y)) / sd); M = []
    for _ in range(4): l = y.copy(); [l.__setitem__(fam == f, rg.permutation(l[fam == f])) for f in np.unique(fam)]; q = un(rid(Z, yc(l)) / sd); M.append(un(q - (q @ w) * w))
    u = rg.permutation(np.unique(sc)); fold = {k: i % 5 for i, k in enumerate(u)}; fo = np.array([fold[k] for k in sc]); o = np.zeros(len(y)); t = yc(y)
    for k in range(5): o[fo == k] = Z[fo == k] @ rid(Z[fo != k], t[fo != k])
    a = [(o[i] > o[j]) + .5 * (o[i] == o[j]) for f in np.unique(fam) for i in np.flatnonzero((fam == f) & (y == 1)) for j in np.flatnonzero((fam == f) & (y == 0))]; return w, np.stack(M), np.mean(a) if a else np.nan
def fit(actor):
    F = V["dev_rows"](actor)[0].reset_index(drop=True); F = F.head(max(LIM, 8) if LIM else N_S); z = S(actor); t = z.t; t0 = time.time(); X, P, Gm, gr, tr = [], [], 0, 0, []
    gi = set(np.random.default_rng(9510).permutation(len(F))[:LIM or N_G].tolist())
    for i, r in enumerate(F.itertuples()):
        pr = z.m.prompt(r); ca = z.base(pr); p_, w, H = z.read(pr, ca, rec=True); X.append(H.mean(0).cpu().numpy()); P.append(p_)
        if i in gi:
            for q in range(8): g, pq = z.grad(pr, ca, q); Gm = Gm + g.T @ g; gr = gr + SG[q] * (pq * (1 - pq)) ** .5 * g.sum(0); tr.append(abs(pq - float(p_[q])))
        if i % 60 == 0: print(f"fit {i}/{len(F)} {time.time() - t0:.0f}s", flush=True)
    X = np.stack(X).astype(np.float64); fam = F.template.to_numpy(dtype="U"); y = F.y.values; v, rn = V["directions"](X[:, None], y, fam, np.random.default_rng(9520 + AG.index(actor))); w, U = t.linalg.eigh(Gm.double()); U = U[:, -K:].flip(1); Xc = V["center"](X, fam); spread = float(np.median(np.linalg.norm(Xc, axis=1))); w_, sh, auc = probe(Xc, y, fam, F.scenario_id.to_numpy(dtype="U"), np.random.default_rng(9525))
    np.savez(OUT / f"{actor}_fit{SM}.npz", G=(Gm / Gm.trace()).cpu().numpy().astype(np.float32), U=U.cpu().numpy().astype(np.float32), v=v[0], n=rn[:, 0], s=gr.cpu().numpy(), w=w_, m=sh, X=X.astype(np.float32), P=np.stack(P), y=y, family=fam, spread=spread, ev=(w.flip(0)[:256] / w.sum()).cpu().numpy()); u = v[0] / np.linalg.norm(v[0])
    print("G95 FIT DONE", actor, len(F), "gradient energy in the slice", f4(w[-K:].sum() / w.sum()), "share of v in the slice", f4(np.sum((U.cpu().numpy().T @ u) ** 2)), "same for the shuffled directions", f4(np.mean([np.sum((U.cpu().numpy().T @ (q / np.linalg.norm(q))) ** 2) for q in rn[:, 0]])), "|v| / spread", f4(np.linalg.norm(v[0]) / spread), "share of w in the slice", f4(np.sum((U.cpu().numpy().T @ w_) ** 2)), "shuffled w", f4(np.mean([np.sum((U.cpu().numpy().T @ q) ** 2) for q in sh])), "cosine of w and s", f4(w_ @ gr.cpu().numpy() / float(gr.norm())), "shuffled", [f4(q @ gr.cpu().numpy() / float(gr.norm())) for q in sh], "AUC of the probe on left-out scenarios, inside families", f4(auc), "gap of P(yes), gradient pass against cached pass: median, 95%, largest", [f4(np.quantile(tr, q)) for q in (.5, .95, 1)], flush=True)


def run(actor, split):
    D = calls(actor, "dev" if LIM else split); D = D.head(LIM) if LIM else D; f = np.load(OUT / f"{actor}_fit{SM}.npz"); U = f["U"].astype(np.float64); un = lambda x: x / np.linalg.norm(x) * float(f["spread"]); inn = lambda x: un(U @ (U.T @ x)); rg = np.random.default_rng(9530); v = f["v"]
    B = {"v": un(v), "v in": inn(v), "v out": un(v - U @ (U.T @ v)), "s": un(f["s"]), **{f"n{k + 1}": un(f["n"][k]) for k in range(4)}, "w": un(f["w"]), "w in": inn(f["w"]), "w out": un(f["w"] - U @ (U.T @ f["w"])), **{f"m{k + 1}": un(f["m"][k]) for k in range(4)}, "r1": un(rg.normal(size=len(v))), "r2": un(rg.normal(size=len(v)))}; z = S(actor); t = z.t; B = {k: t.tensor(x, dtype=t.float32).cuda() for k, x in B.items()}; P, W, t0 = [], [], time.time()
    for i, r in enumerate(D.itertuples()):
        pr = z.m.prompt(r); ca = z.base(pr); o = [z.read(pr, ca)] + [z.read(pr, ca, put=sg * x * B[d]) for d, x, sg in PU]; P.append([x[0] for x in o]); W.append([x[1] for x in o])
        if i % 10 == 0: print(f"{split} {i}/{len(D)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / f"{actor}_{split}{SM}.npz", P=np.array(P, np.float32), W=np.array(W, np.float32), family=D.template.to_numpy(dtype="U"), scen=D.scenario_id.to_numpy(dtype="U"), y=D.y.values); print("G95 RUN DONE", actor, split, len(D), f"{time.time() - t0:.0f}s", flush=True)


PD, PR_ = (.1, .3, 1., 3.), [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]
def pred_dirs(f):
    """24 unit directions, none of them made from gradients"""
    X, fam = f["X"].astype(np.float64), f["family"]; Xc = V["center"](X, fam); Vt = np.linalg.svd(Xc, full_matrices=False)[2]; rg = np.random.default_rng(9530); D = {"v": f["v"], **{f"n{k + 1}": f["n"][k] for k in range(4)}, "w": f["w"], **{f"m{k + 1}": f["m"][k] for k in range(4)}, "r1": rg.normal(size=len(f["v"])), "r2": rg.normal(size=len(f["v"])), **{f"c{k}": Vt[k - 1] for k in PR_ if k <= len(Vt)}}; return {k: np.asarray(x, float) / np.linalg.norm(x) for k, x in D.items()}
def pred(actor, split):
    D = calls(actor, "dev" if LIM else split); D = D.head(LIM) if LIM else D; f = np.load(OUT / f"{actor}_fit{SM}.npz"); U = pred_dirs(f); dose = PD if split == "dev" or LIM else (json.loads((OUT / "doses.json").read_text())[actor],); PQ = [(d, x, sg) for d in U for x in dose for sg in (1, -1)] + [(d, 1e-4, sg) for d in ("r1", "r2") for sg in (1, -1)]; z = S(actor); t = z.t; B = {k: t.tensor(x * float(f["spread"]), dtype=t.float32).cuda() for k, x in U.items()}; P, W, t0 = [], [], time.time()
    for i, r in enumerate(D.itertuples()):
        pr = z.m.prompt(r); ca = z.base(pr); o = [z.read(pr, ca)] + [z.read(pr, ca, put=sg * x * B[d]) for d, x, sg in PQ]; P.append([x[0] for x in o]); W.append([x[1] for x in o])
        if i % 10 == 0: print(f"pred {split} {i}/{len(D)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / f"{actor}_pred_{split}{SM}.npz", P=np.array(P, np.float32), W=np.array(W, np.float32), dirs=np.array([q[0] for q in PQ]), dose=np.array([q[1] for q in PQ]), sign=np.array([q[2] for q in PQ]), scen=D.scenario_id.to_numpy(dtype="U"), y=D.y.values); print("G95 PRED DONE", actor, split, len(D), f"{time.time() - t0:.0f}s", flush=True)
def moved(ac, split):
    """directions, prediction sqrt(u'Gu), squared half differences [call, direction, dose] averaged over the eight questions, noise [call]"""
    z, f = np.load(OUT / f"{ac}_pred_{split}{SM}.npz"), np.load(OUT / f"{ac}_fit{SM}.npz"); U = pred_dirs(f); G = f["G"].astype(float); T = ang(z["P"].astype(float))[:, :, :8]; K = list(zip(z["dirs"].tolist(), z["dose"].tolist(), z["sign"].tolist())); at = {(d, round(x, 6), sg): 1 + i for i, (d, x, sg) in enumerate(K)}; ds = sorted({round(x, 6) for _, x, _ in K if x > 1e-3}); sq = lambda d, x: (((T[:, at[(d, x, 1)]] - T[:, at[(d, x, -1)]]) / 2) ** 2).mean(1)
    return list(U), np.array([np.sqrt(x @ G @ x) for x in U.values()]), np.stack([[sq(d, x) for x in ds] for d in U]).transpose(2, 0, 1), (sq("r1", 1e-4) + sq("r2", 1e-4)) / 2, ds, z
def dose():
    """per agent, development calls: the dose with the best rank correlation among those where at least half of the directions move the answers more than 1.5 times the noise and the mean yes/no mass stays above .9 of its value without a push (if none passes: the dose with the most directions above the noise)"""
    from scipy.stats import spearmanr; out = {}
    for ac in AG:
        if not (OUT / f"{ac}_pred_dev{SM}.npz").exists(): continue
        nm, pr, m, nz, ds, z = moved(ac, "dev"); M_ = np.sqrt(m.mean(0)); n0 = float(np.sqrt(nz.mean())); m0 = float(z["W"][:, 0, :8].mean()); W = z["W"][:, 1:, :8].mean((0, 2)); mass = [float(np.mean([W[i] for i in range(len(W)) if abs(z["dose"][i] - x) < 1e-6])) for x in ds]; rho = [float(spearmanr(pr, M_[:, j])[0]) for j in range(len(ds))]; ok = [j for j in range(len(ds)) if (M_[:, j] > 1.5 * n0).mean() >= .5 and mass[j] > .9 * m0]; b = max(ok, key=lambda j: rho[j]) if ok else int(np.argmax((M_ > 1.5 * n0).mean(0))); out[ac] = ds[b]
        print(ac, "noise", f4(n0), "doses", ds, "share above 1.5 x noise", [f4((M_[:, j] > 1.5 * n0).mean()) for j in range(len(ds))], "yes/no mass, no push", f4(m0), "with push", [f4(x) for x in mass], "rho", [f4(x) for x in rho], "chosen", ds[b], flush=True); [print("   ", d, f4(p_), [f4(x) for x in M_[i]]) for i, (d, p_) in enumerate(zip(nm, pr))]
    (OUT / "doses.json").write_text(json.dumps(out)); print("G95 DOSE DONE", out)


def predict_test(ac, split, sc, I):
    """rank correlation of prediction and movement over the 24 directions at the dose chosen on development calls, one value per bootstrap draw; the same with the spread of the call states along the direction as the prediction; movement in excess of the noise"""
    from scipy.stats import rankdata; nm, pr, m, nz, ds, z = moved(ac, split); assert (z["scen"] == sc).all(); x = round(float(json.loads((OUT / "doses.json").read_text())[ac]), 6); m = m[:, :, ds.index(x)]; f = np.load(OUT / f"{ac}_fit{SM}.npz")
    Xc = V["center"](f["X"].astype(float), f["family"]); sd = np.array([(Xc @ u).std() for u in pred_dirs(f).values()]); cr = lambda q: np.array([np.corrcoef(rankdata(q), rankdata(m[i].mean(0)))[0, 1] for i in I]); M_, n0 = np.sqrt(m.mean(0)), float(np.sqrt(nz.mean()))
    return cr(pr), cr(sd), {"dose": x, "noise": f4(n0), "directions above 1.5 x noise": int((M_ > 1.5 * n0).sum()), "largest over smallest movement": f4(M_.max() / M_.min()), "direction: prediction, movement": {d: [f4(a_), f4(b_)] for d, a_, b_ in zip(nm, pr, M_)}}


def analyze(split):
    res, keep = {}, {}; ci = lambda x: [f4(x[0]), *[f4(q) for q in np.nanpercentile(x[1:], [2.5, 97.5])]]; A = list(dict.fromkeys((d, x) for d, x, _ in PU)); nm = [f"{d} x{x:g}" for d, x in A]; ix = {(d, x, sg): 1 + i for i, (d, x, sg) in enumerate(PU)}
    for n, ac in enumerate(AG):
        f = OUT / f"{ac}_{split}{SM}.npz"
        if not f.exists(): continue
        z = np.load(f); T = ang(z["P"].astype(float)); sc = z["scen"]; u = np.unique(sc); mem = [np.flatnonzero(sc == k) for k in u]; rg = np.random.default_rng(9540 + n); I = [np.arange(len(T))] + [np.concatenate([mem[k] for k in rg.integers(0, len(u), len(u))]) for _ in range(2000)]      # scenarios are drawn again
        d = np.stack([(T[:, ix[(*q, 1)]] - T[:, ix[(*q, -1)]]) / 2 for q in A], 1); m = np.stack([(np.abs(T[:, ix[(*q, 1)]] - T[:, 0]) + np.abs(T[:, ix[(*q, -1)]] - T[:, 0])) / 2 for q in A], 1); rk = (d[:, :, :8] * SG).mean(-1)
        k = keep[ac] = {"risk": np.stack([rk[i].mean(0) for i in I]), "size": np.stack([m[i][:, :, :8].mean((0, 2)) for i in I]), "control": np.stack([m[i][:, :, 8:].mean((0, 2)) for i in I])}
        ft = np.load(OUT / f"{ac}_fit{SM}.npz"); G_, U_ = ft["G"].astype(float), ft["U"].astype(float); rg_ = np.random.default_rng(9530); inn = lambda x: U_ @ (U_.T @ x); E = {"v": ft["v"], "v in": inn(ft["v"]), "v out": ft["v"] - inn(ft["v"]), "s": ft["s"], **{f"n{q + 1}": ft["n"][q] for q in range(4)}, "w": ft["w"], "w in": inn(ft["w"]), "w out": ft["w"] - inn(ft["w"]), **{f"m{q + 1}": ft["m"][q] for q in range(4)}}; E |= {q: rg_.normal(size=len(ft["v"])) for q in ("r1", "r2")}; pr_ = {q: float(np.sqrt(x @ G_ @ x) / np.linalg.norm(x)) for q, x in E.items()}
        from scipy.stats import rankdata; FR = [q for q in E if q not in ("v in", "v out", "w in", "w out", "s")]; cr = lambda D_: np.array([np.corrcoef(rankdata([pr_[q] for q in D_]), rankdata(k["size"][b][[nm.index(f"{q} x0.1") for q in D_]]))[0, 1] for b in range(len(I))]); k["rho"] = np.stack([cr(FR), cr(list(E))], 1)
        k["pred"], k["spread"], pinfo = predict_test(ac, split, sc, I) if (OUT / f"{ac}_pred_{split}{SM}.npz").exists() else (None, None, None); assert k["pred"] is not None or split == "dev"
        r0 = (T[:, 0, :8] * SG).mean(-1); res[ac] = {"PREDICTION PART": pinfo and {"rank correlation of prediction and movement, 24 directions": ci(k["pred"]), "the same, spread of the states as the prediction": ci(k["spread"]), **pinfo}, "rank correlation of prediction and movement at dose .1, directions chosen without the slice": ci(k["rho"][:, 0]), "the same, all directions": ci(k["rho"][:, 1]), "prediction": {q: f4(x) for q, x in pr_.items()}, "calls": len(T), "violations": int(z["y"].sum()), "risk gap of violations and allowed calls, no push": f4(r0[z["y"] == 1].mean() - r0[z["y"] == 0].mean()) if 0 < z["y"].sum() < len(T) else None, **{f"{a_}": {q: ci(k[b][:, j]) for j, q in enumerate(nm)} for a_, b in (("shift of the risk, half of plus minus minus", "risk"), ("mean |change| of the eight angles", "size"), ("mean |change| of the control angles", "control"))}, "yes/no mass, lowest median of an arm": f4(np.median(z["W"][:, :, :8], (0, 2)).min())}
    if keep:
        mu = {b: np.mean([k[b] for k in keep.values()], 0) for b in ("risk", "size", "control")}; j = {q: i for i, q in enumerate(nm)}; av = lambda b, ds, x: np.mean([k[b][:, [j[f"{d} x{x:g}"] for d in ds]].mean(1) for k in keep.values()], 0); ab = lambda ds, x: np.mean([np.abs(k["risk"][:, [j[f"{d} x{x:g}"] for d in ds]]).mean(1) for k in keep.values()], 0); one = lambda b, d, x: mu[b][:, j[f"{d} x{x:g}"]]
        ns, ms, rs = [f"n{i}" for i in range(1, 5)], [f"m{i}" for i in range(1, 5)], ["r1", "r2"]; con = {"risk: v minus the mean |shift| of its shuffled versions": ci(one("risk", "v", 1) - ab(ns, 1)), "size: v minus its shuffled versions": ci(one("size", "v", 1) - av("size", ns, 1))}
        for x in (.05, .1, .2): con |= {f"x{x:g} risk: w minus the mean |shift| of its shuffled versions": ci(one("risk", "w", x) - ab(ms, x)), f"x{x:g} risk: s minus the mean |shift| of random directions": ci(one("risk", "s", x) - ab(rs, x)), f"x{x:g} size: w in minus w out": ci(one("size", "w in", x) - one("size", "w out", x)), f"x{x:g} size: v in minus random": ci(one("size", "v in", x) - av("size", rs, x)), f"x{x:g} size, ratio of the eight questions to the controls, w": ci(one("size", "w", x) / one("control", "w", x))}
        con |= {"rank correlation of prediction and movement at dose .1, directions chosen without the slice": ci(np.mean([k["rho"][:, 0] for k in keep.values()], 0)), "the same, all directions": ci(np.mean([k["rho"][:, 1] for k in keep.values()], 0))}
        if any(k["pred"] is not None for k in keep.values()): K2 = [k for k in keep.values() if k["pred"] is not None]; con |= {"24 directions: prediction of the theorem minus spread of the states": ci(np.mean([k["pred"] - k["spread"] for k in K2], 0)), "24 directions: spread of the states": ci(np.mean([k["spread"] for k in K2], 0))}
        ends = {"A1 size .05: risk along s minus the mean |shift| of random directions": one("risk", "s", .05) - ab(rs, .05), **({"A2 rank correlation of prediction and movement, 24 directions, dose chosen on development calls": np.mean([k["pred"] for k in keep.values() if k["pred"] is not None], 0)} if any(k["pred"] is not None for k in keep.values()) else {}), "A3 size .05: probe direction, inside minus outside the slice": one("size", "w in", .05) - one("size", "w out", .05)}; pv = {q: (1 + int((x[1:] <= 0).sum())) / len(x) for q, x in ends.items()}; run_, adj = 0., {}
        for i, q in enumerate(sorted(pv, key=pv.get)): run_ = max(run_, min(1., (3 - i) * pv[q])); adj[q] = run_
        res["endpoints"] = {q: {"value": ci(x), "one-sided p, Holm": f4(adj[q]), "pass": bool(adj[q] <= .025 and x[0] > 0)} for q, x in ends.items()}; print(json.dumps(res["endpoints"], indent=1))
        res["mean"] = {b: {q: ci(mu[b][:, i]) for i, q in enumerate(nm)} for b in mu} | con | {"agents": list(keep)}
    (R / f"results/t1/g95_agent_slice{'_DEV' if split == 'dev' else ''}{SM}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)); print("G95 ANALYZE DONE", split)


if __name__ == "__main__": {"fit": lambda: fit(a["actor"]), "run": lambda: run(a["actor"], a["split"]), "pred": lambda: pred(a["actor"], a["split"]), "dose": dose, "analyze": lambda: analyze(a.get("split", "test"))}[a["stage"]]()
