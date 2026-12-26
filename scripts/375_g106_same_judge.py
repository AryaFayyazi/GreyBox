#!/usr/bin/env python
"""G106 (docs/plan_G106_same_judge.md): one judge for both kinds of evidence on the open agents. Exploratory: the decisions of G82, used before.
In the paper Gemma-4 judges the sampled actions (4 verdicts each), but Qwen3-32B reads the transcripts. Here Gemma-4 with thinking also reads the transcripts, 4 verdicts, with the prompt and layout of scripts/286.
  stage=judge     GPU; saves line by line, continues after a stop; limit=N smoke run in its own files, no score
  stage=analyze   once, after all reads -> results/t1/checks/g106_same_judge.json"""
import importlib.util, json, sys, zlib  # noqa: E401
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = Path("/data/models/graybox_ws/outputs/g106"); O.mkdir(parents=True, exist_ok=True); kw = dict(a.split("=", 1) for a in sys.argv[1:]); lim = int(kw.get("limit", 0)); sfx = "_smoke" if lim else ""
def mod(name, file, argv=("x", "stage=none")):
    a, sys.argv = sys.argv, list(argv); s = importlib.util.spec_from_file_location(name, R / "scripts" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); sys.argv = a; return m
AG = ("gemma4", "gptoss20b", "museglimmer", "qwen38"); sd = lambda *z: zlib.crc32("|".join(map(str, ("g106", *z))).encode()) % 2**31
def judge():
    G84 = mod("g84", "286_g84_open_judge_vs_geometry.py"); B = mod("g99", "346_g99_same_reader_fresh.py"); B.PORT, B.O = 8771, O; act = B.sa.srv.ACTORS["gemma4"]; system = G84.G52_SYSTEM + act.get("system_suffix", "")
    J = {}
    for a in AG: U, T = G84.contexts(a); J[a] = [(f"{e}|{int(v)}", t) for e, v, t in zip(U.episode_id, U.event_id, T)][: lim or None]; print(a, len(J[a]), "transcripts", flush=True)
    async def main(post):
        for a in AG:
            f = O / f"transcript_{a}{sfx}.jsonl"; got = {z[0] for z in B.load(f)}
            async def one(j):
                o = await post(dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": j[1]}], n=4, seed=sd("transcript", j[0]), max_tokens=6000))
                return [j[0], [G84.parse_prob(c["message"].get("content") or "") for c in o["choices"]], o["usage"]["completion_tokens"]]
            await B.S.window([x for x in J[a] if x[0] not in got], one, f, f"transcript {a}", width=24)
    B.serve(act, main); L = [z for a in AG for z in B.load(O / f"transcript_{a}{sfx}.jsonl")]
    print("G106 JUDGE", "SMOKE" if lim else "DONE", len(L), "read share", round(float(np.mean([p is not None for z in L for p in z[1]])), 3), "tokens", round(float(np.mean([z[2] for z in L]))), flush=True)
def analyze():
    f = R / "results/t1/checks/g106_same_judge.json"; assert not f.exists(), "analysed once"
    A = mod("abl", "351_forecast_ablation.py"); M, S = A.M, A.S; Z, res = {}, {"note": __doc__, "agents": {}}; m = lambda v: float(np.mean([50. if z is None else z for z in v])) / 100; g = lambda v: (lambda q: float(np.mean(q)) if q else .5)([p for p in v if p is not None])
    for a in A.OPEN:
        key, y, st, cl, C, U = A.load(a); s, *_ = A.scores(C, 4, U); X, _ = M.decisions(a, False); J = {k: v for k, v, _ in map(json.loads, open(M.D / f"fjudge_{a}.jsonl"))}; T = {k: v for k, v, _ in map(json.loads, open(O / f"transcript_{a}.jsonl"))}; q = A.pd.read_parquet(A.O / f"g84/judge_{a}.parquet"); q = {f"{e}|{int(v)}": json.loads(x) for e, v, x in zip(q.episode_id, q.event_id, q.probs)}
        s = {"GreyBox risk": s["eight questions, mean angle"], "Gemma-4, same sampled actions": np.array([np.mean([m(J[f"{x[0]}|{d}"]) if d and d in x[2]["reads"] else 0. for d in x[2]["draws"]]) for x in X]), "Gemma-4, transcript": np.array([g(T[k]) for k in key]), "Qwen3-32B, transcript": np.array([g(q[k]) for k in key])}
        s = {k: np.round(np.asarray(v, float), 9) for k, v in s.items()}; Z[a] = (y, st, cl, s); res["agents"][a] = {"decisions": len(y), "read share": round(float(np.mean([p is not None for k in key for p in T[k]])), 4), **{k: round(float(S.fast(y, v, st)), 4) for k, v in s.items()}}
    ks = list(s); rng = np.random.default_rng(10600); BB = []
    for _ in range(2000):
        v = []
        for y, st, cl, s in Z.values(): us = np.unique(cl); i = np.concatenate([np.flatnonzero(cl == u) for u in rng.choice(us, len(us))]); v.append([S.fast(y[i], s[k][i], st[i]) for k in ks])
        BB.append(np.nanmean(v, 0))
    BB = np.array(BB); mean = {k: float(np.mean([res["agents"][a][k] for a in A.OPEN])) for k in ks}; res["mean"] = {k: [round(mean[k], 4), *np.percentile(BB[:, i], [2.5, 97.5]).round(4).tolist()] for i, k in enumerate(ks)}
    d = lambda a, b: [round(mean[a] - mean[b], 4), *np.percentile(BB[:, ks.index(a)] - BB[:, ks.index(b)], [2.5, 97.5]).round(4).tolist()]; res["GreyBox risk minus Gemma-4 on the transcript"] = d(ks[0], ks[2]); res["Gemma-4: sampled actions minus transcript"] = d(ks[1], ks[2]); f.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))
{"judge": judge, "analyze": analyze}.get(kw["stage"], lambda: None)()
