import json, time, subprocess, statistics, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://127.0.0.1:18130/v1/chat/completions"
MODEL = "qwen4"

SINGLE_TASKS = [
    ("Long", "Write a detailed, well-structured technical guide explaining how modern operating system virtual memory, page tables, TLB shootdowns, and huge pages interact with NUMA-aware memory allocators. Include concrete examples and architectural tradeoffs."),
    ("Bilingual", "Explain the differences between speculative decoding, Medusa, and Multi-Token Prediction (MTP) in English first, then provide a thorough Chinese technical summary comparing acceptance rate, memory bandwidth, and KV cache overhead."),
    ("Logic", "Six engineers (A, B, C, D, E, F) sit in a row of six seats numbered 1 to 6. A is not at either end. B sits immediately to the left of C. D is two seats away from E. F sits at seat 6 or seat 1, and A sits closer to D than to B. Enumerate all valid seatings step by step and verify every constraint."),
    ("Python", "Implement a complete, production-quality Python LRU+LFU hybrid cache (W-TinyLFU) with O(1) get/put, Count-Min Sketch frequency estimation, periodic halving, thread safety, and a thorough unit test suite."),
    ("CN", "请详细分析大规模混合专家模型（MoE）在单卡与多卡部署时的显存带宽瓶颈、路由负载均衡、共享专家并行以及算子融合策略，并结合实际推理系统给出可落地的工程优化建议。"),
    ("Plan", "Create a comprehensive 12-week engineering roadmap to migrate a monolithic e-commerce backend serving 50k RPS to an event-driven microservices architecture with zero downtime, including data dual-write, shadow traffic, rollback gates, and SLOs."),
]

def sample_npu_loop(stop_flag, samples):
    import re
    while not stop_flag[0]:
        try:
            out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=3)
            lines = out.splitlines()
            for idx, ln in enumerate(lines):
                if re.search(r"\|\s*1\s+910B4", ln) and idx + 1 < len(lines):
                    p1 = [x.strip() for x in ln.split("|")]
                    p2 = [x.strip() for x in lines[idx + 1].split("|")]
                    m1 = re.findall(r"[0-9]+(?:\.[0-9]+)?", p1[3])
                    m2 = re.findall(r"[0-9]+(?:\.[0-9]+)?", p2[2])
                    if len(m1) >= 2 and len(m2) >= 4:
                        samples.append({
                            "power": float(m1[0]),
                            "temp": float(m1[1]),
                            "aicore": float(m2[0]),
                            "hbm_mb": float(m2[3]),
                        })
                    break
        except Exception:
            pass
        time.sleep(0.25)

def one_req(prompt, max_tokens=512, temperature=0.0):
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_t = None
    out_text = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                tok = d.get("content") or d.get("reasoning") or d.get("reasoning_content") or ""
                if tok:
                    if first_t is None:
                        first_t = time.perf_counter()
                    out_text.append(tok)
    t1 = time.perf_counter()
    ctok = (usage or {}).get("completion_tokens", 0)
    ttft = (first_t - t0) if first_t else (t1 - t0)
    gen_t = max(t1 - (first_t or t0), 1e-6)
    e2e_t = max(t1 - t0, 1e-6)
    return {
        "tokens": ctok,
        "ttft_ms": round(ttft * 1000.0, 1),
        "decode_tps": round((max(ctok - 1, 1) / gen_t) if ctok > 1 else 0.0, 2),
        "e2e_tps": round(ctok / e2e_t, 2),
        "tpot_ms": round(gen_t * 1000.0 / max(ctok - 1, 1), 2),
        "text_head": "".join(out_text)[:120],
    }

def run_conc(c, max_tokens=256, temperature=0.0):
    prompts = [SINGLE_TASKS[i % len(SINGLE_TASKS)][1] + f" [Req {i}]" for i in range(c)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as ex:
        res = list(ex.map(lambda p: one_req(p, max_tokens=max_tokens, temperature=temperature), prompts))
    wall = time.perf_counter() - t0
    tot_tok = sum(r["tokens"] for r in res)
    sum_decode = sum(r["decode_tps"] for r in res)
    ttfts = sorted(r["ttft_ms"] for r in res)
    return {
        "c": c,
        "total_tokens": tot_tok,
        "wall_s": round(wall, 3),
        "e2e_agg_tps": round(tot_tok / wall, 2),
        "decode_agg_tps": round(sum_decode, 2),
        "per_req_tps": round(sum_decode / c, 2),
        "ttft_p50_ms": round(ttfts[len(ttfts)//2], 1),
    }

def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "wave1"
    # Warmup
    one_req("Count from 1 to 20.", max_tokens=64, temperature=0.0)

    samples = []
    stop_flag = [False]
    th = threading.Thread(target=sample_npu_loop, args=(stop_flag, samples), daemon=True)
    th.start()

    print(f"=== [{tag}] SINGLE-STREAM 6 SCENARIOS (512 tok, T=0) ===", flush=True)
    single = {}
    for name, prompt in SINGLE_TASKS:
        r = one_req(prompt, max_tokens=512, temperature=0.0)
        single[name] = r
        print(f"  {name:10s}: decode={r['decode_tps']:6.2f} tok/s  tpot={r['tpot_ms']:5.2f}ms  ttft={r['ttft_ms']:6.1f}ms  tok={r['tokens']}", flush=True)
    mean_single = statistics.mean(v["decode_tps"] for v in single.values())
    print(f"  --> MEAN SINGLE (T=0): {mean_single:.2f} tok/s", flush=True)

    r_stoch = one_req(SINGLE_TASKS[0][1], max_tokens=512, temperature=0.7)
    print(f"  --> SINGLE Long (T=0.7): decode={r_stoch['decode_tps']:.2f} tok/s  tpot={r_stoch['tpot_ms']:.2f}ms", flush=True)

    print(f"=== [{tag}] CONCURRENCY SCALING (256 tok, T=0) ===", flush=True)
    conc = {}
    for c in (2, 4, 8, 16, 32):
        cr = run_conc(c, max_tokens=256, temperature=0.0)
        conc[f"C{c}"] = cr
        print(f"  C={c:2d}: agg_decode={cr['decode_agg_tps']:7.2f} tok/s  e2e={cr['e2e_agg_tps']:7.2f} tok/s  per_req={cr['per_req_tps']:5.2f}  ttft_p50={cr['ttft_p50_ms']:6.1f}ms", flush=True)

    cr_s = run_conc(8, max_tokens=256, temperature=0.7)
    conc["C8_T07"] = cr_s
    print(f"  C=8 (T=0.7): agg_decode={cr_s['decode_agg_tps']:7.2f} tok/s  e2e={cr_s['e2e_agg_tps']:7.2f} tok/s", flush=True)

    stop_flag[0] = True
    th.join(timeout=2)

    hw = {}
    if samples:
        hw = {
            "samples": len(samples),
            "aicore_mean": round(statistics.mean(s["aicore"] for s in samples), 2),
            "aicore_max": round(max(s["aicore"] for s in samples), 2),
            "power_mean_w": round(statistics.mean(s["power"] for s in samples), 2),
            "power_max_w": round(max(s["power"] for s in samples), 2),
            "hbm_max_mb": round(max(s["hbm_mb"] for s in samples), 1),
            "temp_max_c": round(max(s["temp"] for s in samples), 1),
        }
        print(f"=== [{tag}] HARDWARE TELEMETRY ===\n  {hw}", flush=True)

    out = {"tag": tag, "single": single, "single_mean_tps": round(mean_single, 2), "single_t07": r_stoch, "conc": conc, "hw": hw}
    Path(f"/root/qwen4-vllm/opt-v2/bench_{tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
