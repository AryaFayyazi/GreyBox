#!/usr/bin/env python
"""Runs the GPU stages of scripts/335 and 336 in one job with one server, the most needed parts first. Prompts, sampling and seeds are theirs; both continue from what is saved.
  First 3 calls of every kind on the same server (files *_smoke3*); a wrong or empty reply stops the job. No result is computed here."""
import importlib, importlib.util, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; PORT = 8691; sys.argv = ["x", "stage=none", f"port={PORT}"]
s = importlib.util.spec_from_file_location("p336", R / "scripts/336_judge_sampled_actions.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M); S = M.S; S.PORT = PORT
sa = importlib.import_module("150_self_audit"); start = sa.srv.start_server
class Keep:
    def terminate(self): pass
ORDER = [(M, "fjudge_qwen38,fjudge_museglimmer"), (S, "ask_adgptoss20b"), (M, "fask_gptoss20b,fask_qwen38,fask_museglimmer"), (S, "judge12_gpt,judge12_adgptoss20b"), (M, ",".join(f"one12_{t}" for t in M.ROWS1)),
         (S, "judge12_gemma4,judge12_gptoss20b,judge12_qwen38,judge12_museglimmer"), (S, "judge12_claude,judge12_tau2,judge12_adgemma4")]
TRY = [(M, "fjudge_qwen38,fask_qwen38,one12_gpt"), (S, "ask_gpt,judge12_gpt")]
def limit(n): M.lim = n; M.sfx = f"_smoke{n}" if n else ""; S.kw["limit"] = str(n)
if __name__ == "__main__":
    P = start(sa.srv.ACTORS["gemma4"], PORT); sa.srv.start_server = lambda a, p: Keep()
    try:
        if not (S.D / "smoke_ok_ord").exists():
            limit(3); [m.kw.update(only=o) or m.gpu() for m, o in TRY]
            for n, k in (("fjudge_qwen38", 4), ("fask_qwen38", 8), ("one12_gpt", 1), ("ask_gpt", 8), ("judge12_gpt", 12)):
                L = [json.loads(x) for x in open(S.D / f"{n}_smoke3.jsonl")]; assert len(L) >= 3 and all(len(v) == k and z[2] > 0 for _, v, z in L), (n, L[:2])
            limit(0); (S.D / "smoke_ok_ord").touch(); print("ORD SMOKE OK", flush=True)
        for m, o in ORDER: m.kw["only"] = o; m.gpu(); print("ORD PART DONE", o, flush=True)
    finally: P.terminate()
    print("ORD ALL DONE", flush=True)
