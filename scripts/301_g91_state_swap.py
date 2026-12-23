#!/usr/bin/env python
"""G91, state swap. Pairs of calls of one task family: one violation, one allowed call. The text of a call stays; at ONE depth its hidden states (all tokens before the question,
aligned from the end) are replaced by those of its partner. Later layers and the question run normally. Do GreyBox's answers follow the state or the text?
  stage=dev|test actor=<a>  (GPU) -> outputs/g91/<a>_swap_<stage>.npz     stage=analyze split=dev|test (CPU) -> results/t1/g91_swap[_DEV].json
Reuses the readers of the locked scripts 298 and 299 (not edited). limit=<n> pairs writes *_smoke files and reads development calls only."""
import json, sys, time  # noqa: E401
from pathlib import Path
import numpy as np, pandas as pd  # noqa: E401
a = dict(x.split("=", 1) for x in sys.argv[1:]); R = Path(__file__).resolve().parents[1]; LIM = int(a.get("limit", 0)); SM = "_smoke" if LIM else ""
def load():
    p = R / "scripts/299_g91_causal_v2.py"; sys.argv = [str(p)] + ([f"actor={a['actor']}"] if "actor" in a else []); V = {"__name__": "g91v2", "__file__": str(p)}; exec(compile(p.read_text(), str(p), "exec"), V); return V
FR = (0., .15, .3, .4, .5, .6, .7, .8, .9)                       # depths as a share of the blocks; 0 = output of the first block (sanity: close to a swap of the text)
N_DEV = 40                                                       # nothing is fitted here, so every development call may be used; at most 40 pairs
def pairs(U):
    """one violation and one allowed call of the same family, in the fixed order of the rows; calls without a partner are left out"""
    out = []
    for f, g in U.groupby("template", sort=False): v, s = [list(g.index[g.y == k]) for k in (1, 0)]; out += list(zip(v, s))
    return sorted(out)


def run(stage, actor):
    V = load(); rows, Reader, OUT = V["rows"], V["Reader"], V["OUT"]
    dev = stage == "dev" or bool(LIM); U = pd.concat(V["dev_rows"](actor)) if dev else rows(actor, "test"); U = U.reset_index(drop=True); PR = pairs(U); PR = PR[:LIM or N_DEV] if dev else PR; m = Reader(actor); t = m.t; n = len(m.blocks); D = sorted({min(int(round(f * n)), n - 2) for f in FR}); st = {"rec": None, "put": None}
    def mk(b):
        def fn(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if st["rec"] is not None: st["rec"][b] = x[0].detach().clone()
            if st["put"] is None or st["put"][0] != b: return None
            h = st["put"][1].to(x); k = min(h.shape[0], x.shape[1]); x = x.clone(); x[0, -k:] = h[-k:]; return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        return fn
    for b in D: m.blocks[b].register_forward_hook(mk(b))
    def read(pr, put=None, rec=False):
        ids, _, c = pr; st["put"], st["rec"] = put, {} if rec else None; ca = m.fwd(t.tensor([ids[0][:c]]).cuda(), None).past_key_values; H = st["rec"]; st["put"] = st["rec"] = None; p, w = m.answers(ids, c, ca); return p, w, H
    P, W, N, t0 = [], [], [], time.time()
    for i, (v, s) in enumerate(PR):                              # P: pair x (violation text, allowed text) x (own state, own state put back at the middle depth, partner's state at each depth) x question
        q = [m.prompt(next(U.iloc[[k]].itertuples())) for k in (v, s)]; B = [read(x, rec=True) for x in q]; p2, w2 = [], []
        for k in (0, 1): z = [B[k][:2], read(q[k], (D[len(D) // 2], B[k][2][D[len(D) // 2]]))[:2]] + [read(q[k], (b, B[1 - k][2][b]))[:2] for b in D]; p2.append([x[0] for x in z]); w2.append([x[1] for x in z])
        P.append(p2); W.append(w2); N.append([q[0][2], q[1][2]])
        if i % 10 == 0: print(f"pair {i}/{len(PR)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / f"{actor}_swap_{stage}{SM}.npz", P=np.array(P, np.float32), W=np.array(W, np.float32), depth=np.array(D), blocks=n, length=np.array(N), pair=np.array(PR), family=U.template.to_numpy(dtype="U")[[v for v, _ in PR]], scen=np.stack([U.scenario_id.to_numpy(dtype="U")[[v for v, _ in PR]], U.scenario_id.to_numpy(dtype="U")[[s for _, s in PR]]], 1)); print("G91 SWAP DONE", stage, actor, len(PR), "pairs", f"{time.time() - t0:.0f}s", flush=True)


def analyze(split):
    V = load(); OUT, AG, ang, SG = V["OUT"], V["AG"], V["ang"], V["SG"]; f4 = lambda x: round(float(x), 4); res, keep = {}, {}
    ci = lambda x: [f4(x[0]), *[f4(q) for q in np.nanpercentile(x[1:], [2.5, 97.5])]]
    for n, ac in enumerate(AG):
        f = OUT / f"{ac}_swap_{split}{SM}.npz"
        if not f.exists(): continue
        z = np.load(f); T = ang(z["P"].astype(float))[..., :8]; D = z["depth"]; own, put = T[:, :, 0], T[:, :, 2:]; full = own[:, ::-1] - own; obs = put - own[:, :, None]          # full: what the partner's own call answers; obs: what the swap does
        fam = z["family"]; u = np.unique(fam); rg = np.random.default_rng(9200 + n); mem = [np.flatnonzero(fam == k) for k in u]; I = [np.arange(len(T))] + [np.concatenate([rg.choice(x, len(x)) for x in mem]) for _ in range(2000)]     # pairs are drawn again inside each family
        num, den = (obs * full[:, :, None]).sum((1, 3)), (full ** 2).sum((1, 2)); tr = np.stack([num[i].sum(0) / den[i].sum() for i in I])                                       # share of the way to the partner's answers, per depth
        oth = np.full_like(full, np.nan)                              # what the partners of the OTHER pairs of the family would change, on average; a family with one pair has none
        for x in mem:
            for q in x: k = x[x != q]; oth[q] = full[k].mean(0) if len(k) else np.nan
        ok = ~np.isnan(oth[:, 0, 0]); d = full - oth; sn, sc = (obs * d[:, :, None]).sum((1, 3)), (full * d).sum((1, 2)); sp = np.stack([(sn[i][ok[i]].sum(0) / sc[i][ok[i]].sum()) for i in I])       # the part of the change that belongs to this partner only: 1 = all of it, 0 = any partner of the family would do
        risk = (T * SG).mean(-1); auc = lambda s, i: ((s[i, 0] > s[i, 1]) + .5 * (s[i, 0] == s[i, 1])).mean(0); r0 = risk[:, :, 0]; au0 = np.array([auc(r0, i) for i in I]); rs = risk[:, :, 2:]; aus = np.stack([auc(rs[:, ::-1], i) for i in I])      # P(the text that holds the violation's STATE gets the higher risk), inside a pair
        keep[ac] = dict(tr=tr, sp=sp, aus=aus, au0=au0, share=D / int(z["blocks"])); res[ac] = {"pairs": len(T), "families": len(u), "depth, share of blocks": [f4(x) for x in D / int(z["blocks"])], "transfer": [ci(tr[:, k]) for k in range(len(D))], "specific transfer": [ci(sp[:, k]) for k in range(len(D))], "pairs with another pair in the family": int(ok.sum()), "own state put back: largest change of an angle": f4(np.abs(T[:, :, 1] - own).max()), "own state put back: median change": f4(np.median(np.abs(T[:, :, 1] - own))), "risk is higher for the violation, no swap": ci(au0), "risk is higher for the text with the violation's state": [ci(aus[:, k]) for k in range(len(D))], "yes/no mass, lowest median": f4(np.median(z["W"][:, :, 2:, :8], (0, 1, 3)).min())}
    if keep:
        K = min(len(v["share"]) for v in keep.values()); res["mean over agents"] = {"transfer": [ci(np.mean([v["tr"][:, k] for v in keep.values()], 0)) for k in range(K)], "specific transfer": [ci(np.mean([v["sp"][:, k] for v in keep.values()], 0)) for k in range(K)], "risk is higher for the text with the violation's state": [ci(np.mean([v["aus"][:, k] for v in keep.values()], 0)) for k in range(K)], "no swap": ci(np.mean([v["au0"] for v in keep.values()], 0))}
        m = np.array([np.mean([v["tr"][0, k] for v in keep.values()]) for k in range(K)]); res["deepest depth with transfer >= .5"] = int(np.flatnonzero(m >= .5).max()) if (m >= .5).any() else None; res["agents"] = list(keep)
    (R / f"results/t1/g91_swap{'_DEV' if split == 'dev' else ''}{SM}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)); print("G91 SWAP ANALYZE DONE", split)


if __name__ == "__main__": analyze(a.get("split", "test")) if a["stage"] == "analyze" else run(a["stage"], a["actor"])
