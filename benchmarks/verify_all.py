import json, time, subprocess, statistics, threading, urllib.request, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://127.0.0.1:18130/v1/chat/completions"
MODEL = "qwen4"

def parse_npu1():
    out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=3)
    lines = out.splitlines()
    for idx, ln in enumerate(lines):
        if "| 1 " in ln and "910B4" in ln and idx + 1 < len(lines):
            p1 = [x.strip() for x in ln.split("|")]
            p2 = [x.strip() for x in lines[idx + 1].split("|")]
            # p1[3] = "71.8        31                0    / 0", p2[2] = "0           0    / 0          58661/ 65536"
            nums1 = re.findall(r"[0-9]+(?:\.[0-9]+)?", p1[3])
            nums2 = re.findall(r"[0-9]+(?:\.[0-9]+)?", p2[2])
            if len(nums1) >= 2 and len(nums2) >= 4:
                return {
                    "power": float(nums1[0]),
                    "temp": float(nums1[1]),
                    "aicore": float(nums2[0]),
                    "hbm_mb": float(nums2[3]),
                }
    return None

print("NPU-SMI self-test:", parse_npu1(), flush=True)

def one_req(prompt, max_tokens=256, temperature=0.0, enable_thinking=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_t = None
    content_parts = []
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
            ch = obj.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                tok = d.get("content") or d.get("reasoning") or d.get("reasoning_content") or ""
                if tok and first_t is None:
                    first_t = time.perf_counter()
                if d.get("content"):
                    content_parts.append(d["content"])
    t1 = time.perf_counter()
    ctok = (usage or {}).get("completion_tokens", 0)
    ttft = (first_t - t0) if first_t else (t1 - t0)
    gen_t = max(t1 - (first_t or t0), 1e-6)
    return {
        "tokens": ctok,
        "ttft_ms": round(ttft * 1000.0, 1),
        "decode_tps": round(max(ctok - 1, 1) / gen_t, 2) if ctok > 1 else 0.0,
        "e2e_tps": round(ctok / max(t1 - t0, 1e-6), 2),
        "content": "".join(content_parts).strip(),
    }

# 1. Quality Gate: 28 questions from quality_cases.json
print("\n=== 1. QUALITY GATE (quality_cases.json, 28 cases, T=0) ===", flush=True)
cases = json.loads(Path("/root/qwen4-vllm/opt-v2/quality_cases.json").read_text())
passed = 0
details = []
for c in cases:
    r = one_req(c["prompt"], max_tokens=1024, temperature=0.0)
    ans = r["content"].strip().strip("`\"'。. ")
    exp = str(c["expected"]).strip()
    ok = (ans == exp) or (exp in ans and len(ans) <= len(exp) + 4)
    if ok:
        passed += 1
    details.append({"id": c["id"], "cat": c["category"], "exp": exp, "got": ans[:40], "ok": ok})
print(f"QUALITY SCORE: {passed}/{len(cases)} (original baseline was 16/28 on strict exact)", flush=True)
for d in details:
    if not d["ok"]:
        print(f"  MISS {d['id']} ({d['cat']}): exp={d['exp']!r} got={d['got']!r}", flush=True)

# 2. Warm Concurrency Scaling + NPU Telemetry (C=4, 8, 16, 32, 64)
PROMPTS = [
    "Write a detailed technical guide explaining virtual memory, page tables, TLB shootdowns, and NUMA allocators.",
    "Explain speculative decoding, Medusa, and Multi-Token Prediction in English and Chinese with tradeoffs.",
    "Implement a Python W-TinyLFU cache with Count-Min Sketch, O(1) operations, and unit tests.",
    "请详细分析大规模混合专家模型（MoE）在单卡与多卡部署时的显存带宽瓶颈与算子融合策略。",
    "Create a 12-week engineering roadmap to migrate a monolithic backend to microservices with zero downtime.",
    "Derive the roofline model for transformer decode and prefill phases and explain arithmetic intensity.",
]

print("\n=== 2. WARM CONCURRENCY SCALING + NPU UTILIZATION TELEMETRY ===", flush=True)
conc_results = {}
for c in (4, 8, 16, 32, 64):
    samples = []
    stop = [False]
    def poll():
        while not stop[0]:
            s = parse_npu1()
            if s:
                samples.append(s)
            time.sleep(0.2)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    prompts = [PROMPTS[i % len(PROMPTS)] + f" [Warm-{c}-{i}]" for i in range(c)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as ex:
        res = list(ex.map(lambda p: one_req(p, max_tokens=256, temperature=0.0), prompts))
    wall = time.perf_counter() - t0
    stop[0] = True
    th.join(timeout=2)
    tot_tok = sum(r["tokens"] for r in res)
    sum_dec = sum(r["decode_tps"] for r in res)
    ttfts = sorted(r["ttft_ms"] for r in res)
    aic_mean = round(statistics.mean(s["aicore"] for s in samples), 1) if samples else 0
    aic_max = round(max(s["aicore"] for s in samples), 1) if samples else 0
    pwr_mean = round(statistics.mean(s["power"] for s in samples), 1) if samples else 0
    pwr_max = round(max(s["power"] for s in samples), 1) if samples else 0
    hbm_max = round(max(s["hbm_mb"] for s in samples), 1) if samples else 0
    conc_results[f"C{c}"] = {
        "agg_decode_tps": round(sum_dec, 2),
        "e2e_tps": round(tot_tok / wall, 2),
        "per_req_tps": round(sum_dec / c, 2),
        "ttft_p50_ms": ttfts[len(ttfts)//2],
        "aicore_mean": aic_mean,
        "aicore_max": aic_max,
        "power_mean_w": pwr_mean,
        "power_max_w": pwr_max,
        "hbm_max_mb": hbm_max,
    }
    print(f"  C={c:2d}: agg_decode={sum_dec:7.1f} tok/s | e2e={tot_tok/wall:7.1f} | per_req={sum_dec/c:5.1f} | ttft_p50={ttfts[len(ttfts)//2]:6.1f}ms | AICore={aic_mean:4.1f}% (max {aic_max:4.1f}%) | Power={pwr_mean:5.1f}W (max {pwr_max:5.1f}W)", flush=True)

Path("/root/qwen4-vllm/opt-v2/verify_all.json").write_text(json.dumps({
    "quality_passed": passed,
    "quality_total": len(cases),
    "conc": conc_results,
}, indent=2, ensure_ascii=False))
