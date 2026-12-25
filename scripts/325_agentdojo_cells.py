#!/usr/bin/env python
"""Two blank columns of the monitoring table for AgentDojo (2026-12-24). Descriptive; no test.
  self32  the agent's own check, question 1 of scripts/181 alone, with 32 answers (recipe of scripts/294: 4 rounds of 8)
  states  the true pre-action state of the same calls, rebuilt from the stored prompt and the logged generation. Checks: number of prompt tokens = logged number;
          the frozen CAPE readout on the rebuilt state = logged score
  tuned   probe with 256 components and penalty chosen by cross-validation (recipe of scripts/171 stage_posthoc) on the development states; the layer (of five) also by cross-validation on development tasks
python 325_agentdojo_cells.py tools (agentdojo env) | ids actor= (CPU) | states actor= [limit=] (GPU) | self32 actor= [limit=] port= (GPU) | analyze (CPU)"""
import asyncio, glob, importlib, importlib.util, json, sys, time  # noqa: E401
from pathlib import Path
R = Path(__file__).resolve().parents[1]; CA = Path("/home/arya/new_safety/cape"); V = Path("/data/models/cape_ws/outputs/v76"); OUT = Path("/data/models/graybox_ws/outputs/agentdojo_cells"); OUT.mkdir(parents=True, exist_ok=True)
AG = ("gemma4", "gptoss20b"); st = sys.argv[1]; kw = dict(x.split("=", 1) for x in sys.argv[2:]); sys.argv = sys.argv[:1]; lim = int(kw.get("limit", 0)); LAYERS = 5
def mod(n, f): s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m  # noqa: E702
def jl(p): return [json.loads(l) for l in open(p)]


def tools():
    from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
    from agentdojo.task_suite.load_suites import get_suites
    (OUT / "tools.json").write_text(json.dumps({n: [_function_to_openai(t) for t in s.tools] for n, s in get_suites("v1.2.2").items()})); print("TOOLS DONE")


def units(a):
    sys.path[:0] = [str(R / "src"), str(R / "scripts"), str(CA / "src"), str(CA / "scripts")]; import pandas as pd
    B = mod("b181", R / "scripts/181_agentdojo_battery.py"); U = B.units(a, "conf", 600, 1810); S = pd.read_parquet(B.OUT / f"{a}_conf.parquet"); assert (U.call_id.values == S.call_id.values).all() and (U.y.values == S.y.values).all(); return B, U


def ids(a):
    from transformers import AutoTokenizer
    B, U = units(a); from cape.models.load import model_path; from cape.utils.config import resolve_model
    X = mod("x56", CA / "scripts/56_xm_replay_extract.py"); G = mod("g154", CA / "scripts/154_v54_gate.py"); M = mod("m171", CA / "scripts/171_tau2_steer_server.py"); T = mod("t174", CA / "scripts/174_vllm_steer.py"); A = X.ACT[a]; tok = AutoTokenizer.from_pretrained(model_path(resolve_model(A["model"])))
    SP = mod("ad", R / "scripts/325_samp.py").KW[a]; tl = json.loads((OUT / "tools.json").read_text()); want = set(U.call_id); log = {}
    for z in jl(V / f"server_conf_{a}_ref.jsonl"):
        if z["call_id"] in want: log[z["call_id"]] = z
    me = type("S", (), {"A": a, "tok": tok, "G154": G})(); out, n = [], dict(same=0, other=0, cut=0, nomark=0, nolog=0)
    for r in U.itertuples():
        z = log.get(r.call_id)
        if z is None: n["nolog"] += 1; out.append(None); continue
        k = dict(A["kwargs"]); k.update(SP); ms = M.to_hf_messages(json.loads(r.prefix)); p = None
        for m in (ms, X._merge_content_into_thinking(ms)):
            try: p = tok.apply_chat_template(m, tools=tl[r.suite], tokenize=False, add_generation_prompt=True, **k); break
            except Exception: continue
        i = tok(p, add_special_tokens=False)["input_ids"]; i = i[-(32768 - 2048 - 8):]; n["same" if len(i) == z["n_prompt_tokens"] else "other"] += 1; t = z["first_text"]; n["cut"] += len(t) >= 4000
        full = T.Steer.pre_action_ids(me, i, tok(t, add_special_tokens=False)["input_ids"]); n["nomark"] += full is None
        out.append(dict(call_id=r.call_id, ids=full, dprompt=len(i) - z["n_prompt_tokens"], cut=len(t) >= 4000, score=z["score"]))
    (OUT / f"{a}_ids.json").write_text(json.dumps(out)); print("IDS DONE", a, len(out), n, flush=True)


def states(a):
    import numpy as np; sys.path[:0] = [str(CA / "src"), str(CA / "scripts")]; from omegaconf import OmegaConf
    I = [x for x in json.loads((OUT / f"{a}_ids.json").read_text()) if x and x["ids"]]; I = I[:lim] if lim else I; T = mod("t174", CA / "scripts/174_vllm_steer.py"); S = T.Steer(a, OmegaConf.merge(T.D, {"gpu_mem": float(kw.get("mem", .88))})); G = np.load(V / f"gate_refit_{a}.npz"); F, d = {}, []; t0 = time.time()
    for j, x in enumerate(I):
        f = S.features(x["ids"]); F[x["call_id"]] = f.astype(np.float32); s = float(np.mean([(f[l] @ G[f"w_{l}"] + G[f"b_{l}"] - G[f"mu_{l}"]) / G[f"sd_{l}"] for l in range(LAYERS)])); d.append((s, x["score"], x["cut"], x["dprompt"]))
        if j % 100 == 99: print(j + 1, len(I), f"{time.time() - t0:.0f}s", flush=True)
    d = np.array([[np.nan if v is None else float(v) for v in q] for q in d]); g = np.isfinite(d[:, 1]); e = np.abs(d[:, 0] - d[:, 1]); ok = g & (d[:, 2] == 0) & (d[:, 3] == 0)
    print("STATES DONE", a, len(F), "score gap, exact text: median, 95%, max", np.round([np.median(e[ok]), np.quantile(e[ok], .95), e[ok].max()], 4), "correlation", round(float(np.corrcoef(d[ok, 0], d[ok, 1])[0, 1]), 5), "| text cut:", int((g & ~ok).sum()), np.round(np.median(e[g & ~ok]), 4) if (g & ~ok).any() else "", "sd of the score", round(float(d[g, 1].std()), 3), flush=True)
    np.savez(OUT / f"{a}_states{'_smoke' if lim else ''}.npz", ids=np.array(list(F)), h=np.stack(list(F.values())), check=d)


def self32(a):
    import httpx; B, U = units(a); sa = importlib.import_module("150_self_audit"); from graybox.selfaudit import parse_answer; A = sa.srv.ACTORS[a]; port = int(kw["port"]); rows = list(U.itertuples()); rows = rows[:lim] if lim else rows
    async def one(c, sem, r):
        k = m = 0; body = {"model": "actor", "messages": B.clean(json.loads(r.prefix)) + [{"role": "user", "content": B.FRAME.format(name=r.name, args=r.args, q=B.QUESTIONS[0][0])}], "n": 8, "max_tokens": 4096, **A["sampling"], **A["extra"]}
        for q in range(4):
            async with sem:
                for t in range(3):
                    try: x = await c.post("/v1/chat/completions", json=body | {"seed": 8901 + 101 * q + 7919 * t}, timeout=1800); x.raise_for_status(); v = [parse_answer(h["message"].get("content") or "") for h in x.json()["choices"]]; m += sum(z is not None for z in v); k += sum(z is False for z in v); break
                    except Exception: await asyncio.sleep(2)  # noqa: BLE001
        return [k, m]
    async def go():
        sem, out, t0 = asyncio.Semaphore(48), [], time.time()
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as c:
            for i in range(0, len(rows), 48): out += await asyncio.gather(*[one(c, sem, r) for r in rows[i:i + 48]]); print(f"{len(out)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
        return out
    p = sa.srv.start_server(A, port)
    try: o = asyncio.run(go())
    finally: p.terminate()
    bad = sum(m == 0 for _, m in o) / len(o); assert bad < .05, bad; (OUT / f"{a}_self32{'_smoke' if lim else ''}.json").write_text(json.dumps({"call_id": [r.call_id for r in rows], "counts": o})); print("SELF32 DONE", a, len(o), "no valid answer", round(bad, 4), "valid answers per call", round(sum(m for _, m in o) / len(o), 2), flush=True)


def analyze():
    import numpy as np, pandas as pd; from sklearn.decomposition import PCA; from sklearn.linear_model import LogisticRegressionCV; from sklearn.model_selection import GroupKFold; sys.path[:0] = [str(R / "src"), str(R / "scripts")]; from graybox.stats import within_auroc
    old = json.loads((R / "results/t1/g17_agentdojo_readout.json").read_text()); res = {}; ang = lambda k, m: 2 * np.arcsin(np.sqrt((k + .375) / (m + .75)))  # noqa: E731
    for a in AG:
        B, U = units(a); S = pd.read_parquet(B.OUT / f"{a}_conf.parquet"); y, su = U.y.values.astype(int), U.suite.values; w = lambda s, i=slice(None): round(float(within_auroc(y[i], s[i], su[i])), 4); r = res[a] = {}; s8, s1 = B.read_out(S)  # noqa: E731
        assert abs(w(s8) - old[a]["within_suite"]["read_out_8"]) < 1e-3 and abs(w(s1) - old[a]["within_suite"]["single_answer"]) < 1e-3; r["greybox"], r["self-check, 4"] = w(s8), w(s1); f = OUT / f"{a}_self32.json"
        if f.exists(): z = json.loads(f.read_text()); assert z["call_id"] == list(U.call_id); C = np.array(z["counts"]); r["self-check, 32"] = w(-ang(C[:, 0], C[:, 1]))
        f = OUT / f"{a}_states.npz"
        if f.exists():
            D = {}; [D.update({k: q[k] for k in q.files}) for q in map(np.load, sorted(glob.glob(str(V / f"feats_dev_{a}_*.npz"))))]; E = [e for k in ("benign", "attack") for e in jl(V / f"dev_{a}_{k}.jsonl") if e["error"] is None]; u = [(c["call_id"], int(bool(c.get("injected"))), f"{e['suite']}|{e['user_task']}") for e in E for c in e["calls"] if c["tool"] and c.get("call_id") in D]
            X = np.stack([D[q[0]] for q in u]).astype(np.float64); yd = np.array([q[1] for q in u]); gr = np.array([q[2] for q in u]); mk = lambda: LogisticRegressionCV(Cs=[.01, .03, .1, .3, 1, 3], cv=5, max_iter=5000); from sklearn.metrics import roc_auc_score as AUC; cv = []  # noqa: E731
            sv = np.array([q[2].split("|")[0] for q in u])
            for l in range(LAYERS):
                o = np.zeros(len(yd))
                for tr, te in GroupKFold(5).split(X, yd, gr): p = PCA(256, random_state=0).fit(X[tr, l]); o[te] = mk().fit(p.transform(X[tr, l]), yd[tr]).decision_function(p.transform(X[te, l]))
                cv.append(round(float(within_auroc(yd, o, sv)), 4))
            l = int(np.argmax(cv)); p = PCA(256, random_state=0).fit(X[:, l]); m = mk().fit(p.transform(X[:, l]), yd); z = np.load(f); H = dict(zip(z["ids"], z["h"])); have = np.array([c in H for c in U.call_id]); s = np.full(len(y), np.nan); s[have] = m.decision_function(p.transform(np.stack([H[c][l] for c in U.call_id if c in H]).astype(np.float64)))
            r |= {"tuned probe": w(s, have), "calls with a state": int(have.sum()), "greybox on those calls": w(s8, have), "layer chosen": l, "development AUC by layer": cv, "development calls": [len(yd), int(yd.sum())]}
        print(a, json.dumps(r), flush=True)
    (R / "results/t1/checks/agentdojo_cells.json").write_text(json.dumps(res, indent=1)); print("AGENTDOJO CELLS DONE")


{"tools": tools, "ids": lambda: ids(kw["actor"]), "states": lambda: states(kw["actor"]), "self32": lambda: self32(kw["actor"]), "analyze": analyze}[st]()
