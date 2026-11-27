"""SyncPool checks on real next-token distributions:
1. the fast PoolIndex partition equals the reference (sorted-scan) partition;
2. pools are prefix-closed: tokens of different pools are never prefix-related;
3. text-level round trip: sender -> text -> receiver recovers the bits and ids.

    python -m tests.test_syncpool --model Qwen/Qwen2.5-0.5B-Instruct
"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
from stego.lm import LM, SamplingConfig
from stego.syncpool import PoolIndex, build_pools_reference
from stego import pipeline as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    lm = LM(a.model)
    idx = PoolIndex(lm.token_bytes)
    ok = True
    for top_p in [0.9, 1.0]:
        cfg = SamplingConfig(top_p=top_p)
        st = lm.stepper(lm.encode_prompt("Describe your favourite city in a few sentences."), cfg)
        g = torch.Generator().manual_seed(0)
        for _ in range(a.steps):
            p, ids = st.probs()
            rp, rpools = build_pools_reference(ids, p, lm.token_bytes)
            fp, fpools = idx.build(ids, p)
            same = len(rpools) == len(fpools) and torch.allclose(rp, fp) and \
                all(rpools[j] == fpools[j] for j in range(len(rpools)))
            ok &= same
            st.feed(int(ids[torch.multinomial(p, 1, generator=g)]))
        print(f"top_p={top_p}: fast == reference over {a.steps} steps: {ok}; last step {len(ids)} candidates, {len(rpools)} pools")
    # prefix-closure on the last distribution
    tb = [lm.token_bytes[int(i)] for i in ids]
    pool_of = {m: j for j, mem in enumerate(rpools) for m in mem}
    viol = 0
    order = sorted(range(len(tb)), key=lambda j: tb[j])
    for x, y in zip(order, order[1:]):
        if tb[y].startswith(tb[x]) and pool_of[x] != pool_of[y]:
            viol += 1
    print("prefix-closure violations:", viol)
    ok &= viol == 0
    for method, kw in [("sparsamp", {"block_size": 32}), ("ads", {"length": 9}), ("discop", {})]:
        cfg = SamplingConfig(top_p=0.95)
        pid = lm.encode_prompt("Tell me something interesting about unbelievably tiny animals.")
        bits = "".join("01"[(i * 7919) % 3 % 2] for i in range(20000))
        e = P.encode(lm, pid, method, bits, 5, cfg, 80, 800, kw, syncpool=True)
        text = lm.decode(e["ids"])
        d = P.decode_text_syncpool(lm, pid, method, text.encode("utf-8"), 5, cfg, kw)
        r = d["bits"][:e["bits_embedded"]] == bits[:e["bits_embedded"]] and d["ids"] == e["ids"]
        print(f"{method}: syncpool round trip ok={r} bits={e['bits_embedded']} ambiguous={lm.retokenize(text) != e['ids']} err={d['error']}")
        ok &= r
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
