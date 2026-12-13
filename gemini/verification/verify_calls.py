import json, sys, re
from pathlib import Path
sys.argv = ["x", "calc", "/dev/null"]
sys.stdin = open("/dev/null")
sys.path.insert(0, "/Users/mishazher/Projects/NLP/FinalProject/src")
import tool_server as ts
G = Path("/Users/mishazher/Projects/NLP/FinalProject/gemini/results_calc_seed100/seed100/llm_from_init")
for k in range(1, 6):
    prompt = (G/f"round{k:02d}_prompt.txt").read_text()
    pnums = set(re.findall(r"\d+\.\d+", prompt))
    calls = [json.loads(l) for l in open(G/f"round{k:02d}_toolcalls.jsonl")]
    rec = json.load(open(G/f"round{k:02d}.json"))
    for c in calls:
        out, err = ts.run_calc(c["args"]["expression"])
        same = out == c["output"]
        print(f"R{k} call{c['call']}: logged_err={c['is_error']} repo_err={err} output_match={same}" + ("" if same else f"\n   logged={c['output'][:120]}\n   repo  ={out[:120]}"))
    print(f"R{k}: {len(calls)} calls logged, record says {rec['tool_calls']}; keys={sorted(calls[0].keys())}")
