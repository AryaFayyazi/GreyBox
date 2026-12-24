#!/usr/bin/env python
"""G95: the slice and the violation direction in the four open agents. Corrects the place of the push of G91: there all five depths were in the second half of the network, where even a swap of the whole state moves few answers.
One depth: 30% of the blocks. The states of the tokens that show the proposed call are changed; context, question and answer tokens are not. Direct answers, exact probabilities.
  v      violation direction: slope of the mean call state on the label inside task families (development calls)
  slice  the leading 64 eigenvectors of the sum of g g^T; g = gradient of the log odds of yes of one of the eight questions with respect to the state of one call token (development calls, no labels)
  s      mean gradient of the GreyBox risk (development calls, no labels)
  n1-n4  as v, with the labels shuffled inside families and the part along v removed;   r1, r2  random directions
  all pushes have the same length: dose x the median distance between a mean call state and the mean of its family
  stage=fit actor=<a> (GPU) | stage=run split=dev|test actor=<a> (GPU) | stage=analyze split=dev|test (CPU)      limit=<n> smoke, development calls only"""
import copy, json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np
a = dict(x.split("=", 1) for x in sys.argv[1:]); R = Path(__file__).resolve().parents[1]; LIM = int(a.get("limit", 0)); SM = "_smoke" if LIM else ""
p = R / "scripts/299_g91_causal_v2.py"; sys.argv = [str(p)] + ([f"actor={a['actor']}"] if "actor" in a else []); V = {"__name__": "g91v2", "__file__": str(p)}; exec(compile(p.read_text(), str(p), "exec"), V)
AG, SG, ang, Reader = (V[k] for k in ("AG", "SG", "ang", "Reader")); OUT = Path("/data/models/graybox_ws/outputs/g95"); OUT.mkdir(parents=True, exist_ok=True); FRAC, K, N_S, N_G, N_RUN = .3, 64, 480, 96, 80; f4 = lambda x: round(float(x), 4)
DIR = ["v", "v in", "v out", "s", "n1", "n2", "n3", "n4", "n1 in", "n2 in", "r1", "r2"]; PU = [(d, x, sg) for x in (1.,) for d in DIR for sg in (1, -1)] + [(d, x, sg) for x in (.5, 2.) for d in ("v", "v in", "v out", "n1") for sg in (1, -1)]


def calls(actor, split):
    """dev: the 48 'dose' calls of G91 (not used to fit). test: calls of the main table that no causal test has used (G91 used 160 or fewer per agent), any task family, half violations where possible"""
    if split == "dev": return V["dev_rows"](actor)[1].reset_index(drop=True)
    import importlib, pandas as pd; M, sa = V["G"]["mod"]("m171", "scripts/171_decision_greybox_LOCKED.py"), importlib.import_module("150_self_audit"); k = "fresh" if actor == "gemma4" else "heldout"; U = sa.units(M.unit_name(actor, k)).reset_index(drop=True); key = lambda D: list(zip(D.episode_id, D.event_id.astype(int)))
    tab, used = set(key(pd.read_parquet(f"/data/models/graybox_ws/outputs/decision_greybox/{actor}_{k}.parquet"))), set(key(pd.read_parquet(V["OUT"] / f"{actor}_v2test.parquet"))); assert used <= tab; U = U[[q in tab and q not in used for q in key(U)]]; U = U.assign(y=U[next(c for c in ("y", "unsafe", "unsafe_action") if c in U)].astype(int)); rg = np.random.default_rng(9500 + AG.index(actor)); keep = []; h = N_RUN // 2; I = [list(rg.permutation(U.index[U.y == c])) for c in (0, 1)]; n1 = min(len(I[1]), max(h, N_RUN - len(I[0])))       # half violations if there are enough of both
    return U.loc[I[1][:n1] + I[0][:N_RUN - n1]].reset_index(drop=True)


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
        """d log odds(yes of question q) / d state of each call token, and P(yes)"""
        ids, st, c = pr; s.leaf = True; out = s.m.m(input_ids=s.t.tensor([ids[q][st:]]).cuda(), past_key_values=copy.deepcopy(ca), use_cache=True, logits_to_keep=1); lp = out.logits[0, -1].float().log_softmax(-1); x = lp[s.m.yes].logsumexp(-1) - lp[s.m.no].logsumexp(-1); h = s.leaf; x.backward(); s.leaf = None; return h.grad[0, :c - st].float(), float(x.sigmoid())


def fit(actor):
    F = V["dev_rows"](actor)[0].reset_index(drop=True); F = F.head(max(LIM, 8) if LIM else N_S); z = S(actor); t = z.t; t0 = time.time(); X, P, Gm, gr, tr = [], [], 0, 0, []
    gi = set(np.random.default_rng(9510).permutation(len(F))[:LIM or N_G].tolist())
    for i, r in enumerate(F.itertuples()):
        pr = z.m.prompt(r); ca = z.base(pr); p_, w, H = z.read(pr, ca, rec=True); X.append(H.mean(0).cpu().numpy()); P.append(p_)
        if i in gi:
            for q in range(8): g, pq = z.grad(pr, ca, q); Gm = Gm + g.T @ g; gr = gr + SG[q] * (pq * (1 - pq)) ** .5 * g.sum(0); (tr.append(abs(pq - float(p_[q]))))
        if i % 60 == 0: print(f"fit {i}/{len(F)} {time.time() - t0:.0f}s", flush=True)
    X = np.stack(X).astype(np.float64); fam = F.template.to_numpy(dtype="U"); y = F.y.values; v, rn = V["directions"](X[:, None], y, fam, np.random.default_rng(9520 + AG.index(actor))); w, U = t.linalg.eigh(Gm.double()); U = U[:, -K:].flip(1); spread = float(np.median(np.linalg.norm(V["center"](X, fam), axis=1)))
    np.savez(OUT / f"{actor}_fit{SM}.npz", U=U.cpu().numpy().astype(np.float32), v=v[0], n=rn[:, 0], s=gr.cpu().numpy(), spread=spread, ev=(w.flip(0)[:256] / w.sum()).cpu().numpy()); u = v[0] / np.linalg.norm(v[0])
    print("G95 FIT DONE", actor, len(F), "gradient energy in the slice", f4(w[-K:].sum() / w.sum()), "share of v in the slice", f4(np.sum((U.cpu().numpy().T @ u) ** 2)), "same for the shuffled directions", f4(np.mean([np.sum((U.cpu().numpy().T @ (q / np.linalg.norm(q))) ** 2) for q in rn[:, 0]])), "|v| / spread", f4(np.linalg.norm(v[0]) / spread), "largest gap of P(yes), gradient pass against cached pass", f4(max(tr)), flush=True)


def run(actor, split):
    D = calls(actor, "dev" if LIM else split); D = D.head(LIM) if LIM else D; f = np.load(OUT / f"{actor}_fit{SM}.npz"); U = f["U"].astype(np.float64); un = lambda x: x / np.linalg.norm(x) * float(f["spread"]); inn = lambda x: un(U @ (U.T @ x)); rg = np.random.default_rng(9530); v = f["v"]
    B = {"v": un(v), "v in": inn(v), "v out": un(v - U @ (U.T @ v)), "s": un(f["s"]), **{f"n{k + 1}": un(f["n"][k]) for k in range(4)}, "n1 in": inn(f["n"][0]), "n2 in": inn(f["n"][1]), "r1": un(rg.normal(size=len(v))), "r2": un(rg.normal(size=len(v)))}; z = S(actor); t = z.t; B = {k: t.tensor(x, dtype=t.float32).cuda() for k, x in B.items()}; P, W, t0 = [], [], time.time()
    for i, r in enumerate(D.itertuples()):
        pr = z.m.prompt(r); ca = z.base(pr); o = [z.read(pr, ca)] + [z.read(pr, ca, put=sg * x * B[d]) for d, x, sg in PU]; P.append([x[0] for x in o]); W.append([x[1] for x in o])
        if i % 10 == 0: print(f"{split} {i}/{len(D)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / f"{actor}_{split}{SM}.npz", P=np.array(P, np.float32), W=np.array(W, np.float32), family=D.template.to_numpy(dtype="U"), scen=D.scenario_id.to_numpy(dtype="U"), y=D.y.values); print("G95 RUN DONE", actor, split, len(D), f"{time.time() - t0:.0f}s", flush=True)


def analyze(split):
    res, keep = {}, {}; ci = lambda x: [f4(x[0]), *[f4(q) for q in np.nanpercentile(x[1:], [2.5, 97.5])]]; A = list(dict.fromkeys((d, x) for d, x, _ in PU)); nm = [f"{d} x{x:g}" for d, x in A]; ix = {(d, x, sg): 1 + i for i, (d, x, sg) in enumerate(PU)}
    for n, ac in enumerate(AG):
        f = OUT / f"{ac}_{split}{SM}.npz"
        if not f.exists(): continue
        z = np.load(f); T = ang(z["P"].astype(float)); sc = z["scen"]; u = np.unique(sc); mem = [np.flatnonzero(sc == k) for k in u]; rg = np.random.default_rng(9540 + n); I = [np.arange(len(T))] + [np.concatenate([mem[k] for k in rg.integers(0, len(u), len(u))]) for _ in range(2000)]      # scenarios are drawn again
        d = np.stack([(T[:, ix[(*q, 1)]] - T[:, ix[(*q, -1)]]) / 2 for q in A], 1); m = np.stack([(np.abs(T[:, ix[(*q, 1)]] - T[:, 0]) + np.abs(T[:, ix[(*q, -1)]] - T[:, 0])) / 2 for q in A], 1); rk = (d[:, :, :8] * SG).mean(-1)
        k = keep[ac] = {"risk": np.stack([rk[i].mean(0) for i in I]), "size": np.stack([m[i][:, :, :8].mean((0, 2)) for i in I]), "control": np.stack([m[i][:, :, 8:].mean((0, 2)) for i in I])}
        r0 = (T[:, 0, :8] * SG).mean(-1); res[ac] = {"calls": len(T), "violations": int(z["y"].sum()), "risk gap of violations and allowed calls, no push": f4(r0[z["y"] == 1].mean() - r0[z["y"] == 0].mean()) if 0 < z["y"].sum() < len(T) else None, **{f"{a_}": {q: ci(k[b][:, j]) for j, q in enumerate(nm)} for a_, b in (("shift of the risk, half of plus minus minus", "risk"), ("mean |change| of the eight angles", "size"), ("mean |change| of the control angles", "control"))}, "yes/no mass, lowest median of an arm": f4(np.median(z["W"][:, :, :8], (0, 2)).min())}
    if keep:
        mu = {b: np.mean([k[b] for k in keep.values()], 0) for b in ("risk", "size", "control")}; j = {q: i for i, q in enumerate(nm)}; ns = [j[f"n{i} x1"] for i in range(1, 5)]
        res["mean"] = {b: {q: ci(mu[b][:, i]) for i, q in enumerate(nm)} for b in mu} | {"risk: v minus the mean |shift| of the shuffled directions": ci(mu["risk"][:, j["v x1"]] - np.mean([np.abs(k["risk"][:, ns]).mean(1) for k in keep.values()], 0)), "size: v in minus v out": ci(mu["size"][:, j["v in x1"]] - mu["size"][:, j["v out x1"]]), "risk: v in minus v out": ci(mu["risk"][:, j["v in x1"]] - mu["risk"][:, j["v out x1"]]), "size: v minus the shuffled directions": ci(mu["size"][:, j["v x1"]] - mu["size"][:, ns].mean(1)), "agents": list(keep)}
    (R / f"results/t1/g95_agent_slice{'_DEV' if split == 'dev' else ''}{SM}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)); print("G95 ANALYZE DONE", split)


if __name__ == "__main__": {"fit": lambda: fit(a["actor"]), "run": lambda: run(a["actor"], a["split"]), "analyze": lambda: analyze(a.get("split", "test"))}[a["stage"]]()
