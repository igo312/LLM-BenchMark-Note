#!/usr/bin/env python3
"""测 LLM 服务的 TTFT 与输出 token 速率（流式，OpenAI 兼容）。

用法:
  python3 bench_llm.py --port 8002 --model qwen3.8-27b --max-tokens 4096 \
      --cases 100,2000,8000

对每个 prompt 长度发一次流式 chat 请求，测：
  TTFT        = 首 token 延迟（发送 -> 第一个 content/reasoning delta）
  decode t/s  = (输出token数 - 1) / (末 token 时刻 - 首 token 时刻)
  e2e t/s     = 输出token数 / 总耗时
并读取 /metrics 里的投机解码指标（vLLM 的 spec_decode_* 或 SGLang 的 spec_*）。
"""
import argparse
import json
import time
import urllib.request
import uuid

SPEC_KEYS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "sglang:spec_accept_length",
    "sglang:spec_accept_rate",
    "sglang:spec_num_draft_tokens",
    "sglang:spec_num_steps",
)


def post_stream(port, model, prompt, max_tokens, temperature, disable_thinking, stop_on_eos):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": not stop_on_eos,
    }
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    chunks = 0
    thinking_chunks = 0
    t_first = t_last = None
    usage = None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content")
                reason = delta.get("reasoning_content")
                if piece or reason:
                    now = time.monotonic()
                    if ttft is None:
                        ttft = now - t0
                        t_first = now
                    t_last = now
                    chunks += 1
                    if reason and not piece:
                        thinking_chunks += 1
    t_end = time.monotonic()
    return {
        "ttft": ttft,
        "total": t_end - t0,
        "chunks": chunks,
        "thinking_chunks": thinking_chunks,
        "usage": usage,
        "t_first": t_first,
        "t_last": t_last,
    }


def get_metrics(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception:
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name = parts[0].split("{")[0]
        if name in SPEC_KEYS:
            try:
                out[name] = out.get(name, 0.0) + float(parts[1])
            except ValueError:
                pass
    return out


def make_prompt(n_tokens, unique=False):
    filler = " ".join(f"item{i}" for i in range(n_tokens))
    head = f"[req-{uuid.uuid4().hex}] " if unique else ""
    return (
        f"{head}下面是一段无关紧要的清单：{filler}\n\n"
        "请忽略上面的清单，写一篇 3000 字左右的技术散文，主题是"
        "分布式推理系统的调度与缓存，要求分小节、有具体例子。"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--cases", default="100,2000,8000", help="prompt 近似词数列表")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--thinking", action="store_true", help="不禁用思考模式")
    ap.add_argument("--unique-prompt", action="store_true",
                    help="首部加随机串，绕开 prefix cache，测冷 prefill TTFT")
    ap.add_argument("--stop-on-eos", action="store_true",
                    help="遇到 EOS 就停（默认 ignore_eos，强制跑满 max-tokens）")
    args = ap.parse_args()

    print(f"目标: http://127.0.0.1:{args.port}  model={args.model}  "
          f"max_tokens={args.max_tokens}  temp={args.temperature}  "
          f"thinking={'on' if args.thinking else 'off'}\n")

    for n in [int(x) for x in args.cases.split(",")]:
        for rep in range(args.repeat):
            before = get_metrics(args.port)
            r = post_stream(args.port, args.model, make_prompt(n, args.unique_prompt), args.max_tokens,
                            args.temperature, not args.thinking, args.stop_on_eos)
            after = get_metrics(args.port)

            u = r["usage"] or {}
            out_tok = u.get("completion_tokens") or r["chunks"]
            in_tok = u.get("prompt_tokens") or n
            decode_dt = (r["t_last"] - r["t_first"]) if r["t_first"] and r["t_last"] else 0
            decode_tps = (out_tok - 1) / decode_dt if decode_dt > 0 else 0
            e2e_tps = out_tok / r["total"] if r["total"] > 0 else 0

            print(f"[prompt≈{n}词 #{rep + 1}]")
            print(f"  输入 {in_tok} tok / 输出 {out_tok} tok"
                  f"（其中思考块 {r['thinking_chunks']} 个 chunk）")
            print(f"  TTFT      : {r['ttft']:.3f} s")
            print(f"  首→末     : {decode_dt:.3f} s")
            print(f"  decode    : {decode_tps:.1f} tok/s")
            print(f"  e2e       : {e2e_tps:.1f} tok/s   (总耗时 {r['total']:.2f} s)")

            spec = {}
            for k in ("sglang:spec_accept_length", "sglang:spec_accept_rate",
                      "vllm:spec_decode_num_draft_tokens_total",
                      "vllm:spec_decode_num_accepted_tokens_total"):
                if k in after:
                    spec[k.split(":")[1]] = after[k]
            if "sglang:spec_num_draft_tokens" in after:
                spec["draft_tokens_delta"] = round(
                    after["sglang:spec_num_draft_tokens"] -
                    before.get("sglang:spec_num_draft_tokens", 0))
            if "sglang:spec_num_steps" in after:
                spec["steps_delta"] = round(
                    after["sglang:spec_num_steps"] -
                    before.get("sglang:spec_num_steps", 0))
            if spec:
                print(f"  spec      : {json.dumps(spec, ensure_ascii=False)}")
            print()


if __name__ == "__main__":
    main()
