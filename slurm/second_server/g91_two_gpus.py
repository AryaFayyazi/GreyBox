"""Run the locked scripts/299_g91_causal_v2.py with the model spread over the visible GPUs. Two text changes in the locked reader (scripts/298), checked to match exactly once or twice:
  1. device_map "cuda" -> "auto"   2. in the hook, the directions follow the device of the block. Nothing else changes."""
import sys
from pathlib import Path
R = Path("/home/arya/graybox/scripts"); s = (R / "299_g91_causal_v2.py").read_text()
old = 'G = {"__name__": "g91"'; assert s.count(old) == 1
new = '''for x, y, n in (('device_map="cuda"', 'device_map="auto"', 2), ("u, c = s.abl[0][i], s.abl[1][i]; y = x.float()", "u, c = s.abl[0][i].to(x.device), s.abl[1][i].to(x.device); y = x.float()", 1)): assert src.count(x) == n; src = src.replace(x, y)
'''
sys.argv[0] = str(R / "299_g91_causal_v2.py"); exec(compile(s.replace(old, new + old), sys.argv[0], "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
