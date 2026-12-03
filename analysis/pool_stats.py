"""Supplementary measurement for the SyncPool analysis (CPU is enough).

For a few prompts, sample ordinary text and record at every step: size of the
candidate set, number of ambiguity pools, probability mass of the largest pool,
and the share of entropy that survives at the pool level.

    python -m analysis.pool_stats --model openai-community/gpt2 --prompts data/imdb_context_1000.jsonl --chat 0
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stego.lm import LM, SamplingConfig, entropy_bits
from stego.syncpool import PoolIndex

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--prompts"); ap.add_argument("--chat", type=int, default=-1)
ap.add_argument("--tag"); ap.add_argument("--n_prompts", type=int, default=20); ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--top_p", type=float, nargs="+", default=[0.95, 1.0])
a = ap.parse_args()
lm = LM(a.model, device="cpu", chat=None if a.chat < 0 else bool(a.chat))
idx = PoolIndex(lm.token_bytes)
prompts = [json.loads(l) for l in open(a.prompts)][:a.n_prompts]
out = {}
for tp in a.top_p:
    rows = []
    for pr in prompts:
        st = lm.stepper(lm.encode_prompt(pr["prompt"]), SamplingConfig(top_p=tp))
        g = torch.Generator().manual_seed(pr["id"])
        for _ in range(a.steps):
            p, ids = st.probs()
            pool_p, pools = idx.build(ids, p)
            rows.append((len(ids), len(pool_p), float(pool_p.max()), entropy_bits(p), entropy_bits(pool_p)))
            st.feed(int(ids[torch.multinomial(p, 1, generator=g)]))
    r = np.array(rows)
    H, Hp = r[:, 3].sum(), r[:, 4].sum()
    out[str(tp)] = {"steps": len(r), "cand_median": float(np.median(r[:, 0])), "cand_mean": float(r[:, 0].mean()),
                    "pools_median": float(np.median(r[:, 1])), "pools_mean": float(r[:, 1].mean()),
                    "largest_pool_mass_mean": float(r[:, 2].mean()), "entropy_per_step": float(r[:, 3].mean()),
                    "pool_entropy_share": float(Hp / H)}
    print(a.tag, tp, out[str(tp)], flush=True)
os.makedirs("results/summary", exist_ok=True)
json.dump(out, open(f"results/summary/pool_stats_{a.tag}.json", "w"), indent=2)
