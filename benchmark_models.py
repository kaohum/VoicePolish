"""
LLM 模型对比测试脚本 v2
对比多个模型在 ASR 转写纠错任务上的速度与质量，支持关闭 thinking 模式。

运行：
    D:\v\vi\Scripts\python D:\GIT\information\dev\voice-input\benchmark_models.py
"""

import sys
import re
import time
import json
import requests

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

OLLAMA_URL = "http://localhost:11434/api/generate"

# ============ 测试样例（模拟真实 ASR 转写输出） ============

TEST_TEXTS = [
    {
        "name": "1. 技术讨论（术语+口语化）",
        "text": "我最近在弄那个黑群晖的NAS，就是那个na s，用那个docker装了好多服务，然后外网IP访问的话需要设置那个端口转发，就是路由器里面443端口映射到内网的那个IP地址上，然后还需要弄个域名解析，就是DDNS，动态域名那种",
    },
    {
        "name": "2. 日常工作汇报（数据+口语化）",
        "text": "嗯就是今天开会的时候领导说了嘛，说下个季度我们要把那个用户留存率提升到百分之六十五，然后呢就是说要减少那个bug数量，就是每周不能超过五个那个严重的bug，然后还要把那个新功能的开发周期缩短到两周以内",
    },
    {
        "name": "3. 短消息（简单纠错）",
        "text": "明天下午三点我们在那个公司楼下星巴克碰个头吧，就是讨论一下新项目的那个技术方案",
    },
    {
        "name": "4. 同音字纠错（语音转写典型错误）",
        "text": "那个旺网IP地址是192点168点1点100，然后那个bv6的地址我还没配，嗯还有那个防火墙的端口要开一下，就是80和43这里都要开",
    },
    {
        "name": "5. 长段落（多要点+数据）",
        "text": "嗯今天跟客户开了个会，然后客户主要提了几个要求吧，第一个就是说那个服务器响应时间要从现在的3秒降到1秒以内，第二个呢就是那个并发用户数要支持到5000以上，第三个就是那个数据备份要从每天一次改成每小时一次，然后呢还有个附加需求就是希望能加一个那个AIcoing的功能，就是自动回复的那种",
    },
    {
        "name": "6. 英文术语密集（AI/Coding 场景）",
        "text": "我最近在研究那个口ing Aent，就是AI编程助手嘛，然后发现那个deepsick的R1模型挺厉害的，然后还有那个olama可以本地跑大模型，就是需要一张好点的GPU，然后那个fastapi可以用来搭后端服务",
    },
    {
        "name": "7. 日常聊天（生活场景）",
        "text": "嗯就是周末想去那个杭州西湖玩一下，然后呢就是坐高铁去大概四个小时吧，然后到了之后先找个酒店放行李，然后下午去那个灵隐寺逛逛，晚上去那个河坊街吃点东西",
    },
    {
        "name": "8. 游戏开发（专业领域）",
        "text": "然后那个SLG游戏的那个地图系统需要重构一下，就是现在那个寻路算法太慢了，A星算法的那个启发函数需要优化，然后呢就是那个战争迷雾的渲染也有点问题，就是那个shader在移动端上会闪烁，然后还有那个资源采集的那个刷新机制要改一下",
    },
]

# ============ Prompt ============

PROMPT_TEMPLATE = """以下是语音识别（ASR）转写的文字，其中包含同音字错误、错别字和口语化表达。
请你完成两个任务：**先纠正错别字，再整理为正式文字**。

纠错规则：
- 根据上下文语义，修正所有同音字、近音字错误
- 修正语音识别常见错误：数字、专有名词、技术术语的误识别
- 如果某个词在上下文中说不通，优先替换为语义最接近的正确词汇

整理规则：
- 去掉口语化表达和语气填充词（嗯、啊、那个、就是、然后等）
- 修正语法不通顺的地方
- **完整保留所有细节、数据、条件、限定说明**，不要省略或过度精简
- 如果内容有多个要点，用分条列出的格式，每条保持完整表述
- 如果是单一话题，用流畅的段落格式
- 保留原始信息的完整含义和上下文，不要添加新内容

直接输出整理后的文字，不要加任何前缀说明、总结或评论。

语音转写原文：
{text}"""

# ============ 模型配置 ============

MODELS = [
    {"name": "qwen3.5:2b",   "think": False, "label": "qwen3.5:2b (无思考)"},
    {"name": "qwen3.5:2b",   "think": True,  "label": "qwen3.5:2b (思考)"},
    {"name": "qwen3.5:4b",   "think": False, "label": "qwen3.5:4b (无思考)"},
    {"name": "qwen3.5:4b",   "think": True,  "label": "qwen3.5:4b (思考)"},
    {"name": "qwen3.5:0.8b", "think": False, "label": "qwen3.5:0.8b (无思考)"},
    {"name": "qwen3.5:0.8b", "think": True,  "label": "qwen3.5:0.8b (思考)"},
]


def clean_thinking(text: str) -> str:
    """去除 <think'>...</think'> 或 <think ...>...</think > 标签内容"""
    return re.sub(r'<think.*?>.*?</think.*?>', '', text, flags=re.DOTALL).strip()


def extract_thinking(text: str) -> tuple[str, str]:
    """分离 thinking 内容和实际输出。返回 (thinking, output)"""
    think_match = re.search(r'<think.*?>(.*?)</think.*?>', text, flags=re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()
        output = re.sub(r'<think.*?>.*?</think.*?>', '', text, flags=re.DOTALL).strip()
        return thinking, output
    return "", text.strip()


def test_model(model_cfg: dict, text: str) -> tuple[str, str, float, str, int]:
    """返回 (thinking, 结果, 耗时秒, 错误信息, token数)"""
    prompt = PROMPT_TEMPLATE.format(text=text)
    payload = {
        "model": model_cfg["name"],
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3},
    }
    if model_cfg["think"] is not None:
        payload["think"] = model_cfg["think"]

    try:
        t0 = time.time()
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        resp.raise_for_status()
        dt = time.time() - t0
        data = resp.json()
        raw = data.get("response", "").strip()
        thinking, result = extract_thinking(raw)
        eval_count = data.get("eval_count", 0)
        return thinking, result, dt, "", eval_count
    except requests.exceptions.ConnectionError:
        return "", "", 0, "ollama 未启动", 0
    except requests.exceptions.ReadTimeout:
        return "", "", 0, "超时 (300s)", 0
    except Exception as e:
        return "", "", 0, str(e), 0


def main():
    print("=" * 80)
    print("LLM 模型对比测试 v3 — Qwen3.5 思考 vs 无思考")
    print("=" * 80)

    # 汇总表
    summary = {m["label"]: {"times": [], "tokens": [], "errors": 0} for m in MODELS}

    for tidx, test in enumerate(TEST_TEXTS):
        print(f"\n{'━' * 80}")
        print(f" {test['name']}")
        print(f" 原文: {test['text']}")
        print(f"{'━' * 80}")

        for model in MODELS:
            label = model["label"]
            print(f"\n  [{label}]")
            thinking, result, dt, err, tokens = test_model(model, test["text"])
            if err:
                print(f"  ERROR: {err}")
                summary[label]["errors"] += 1
            else:
                summary[label]["times"].append(dt)
                summary[label]["tokens"].append(tokens)
                speed = tokens / dt if dt > 0 else 0
                print(f"  {dt:.1f}s | {tokens} tokens | {speed:.1f} tok/s")
                if thinking:
                    # 只显示思考内容的前200字
                    think_preview = thinking[:200] + ("..." if len(thinking) > 200 else "")
                    print(f"  [思考] {think_preview}")
                print(f"  [输出] {result}")

    # ============ 汇总 ============
    print(f"\n\n{'=' * 80}")
    print("汇总对比")
    print(f"{'=' * 80}")
    print(f"\n{'模型':<30} {'平均耗时':>8} {'最快':>6} {'最慢':>6} {'平均tok/s':>10} {'错误':>4}")
    print("-" * 80)

    for model in MODELS:
        label = model["label"]
        s = summary[label]
        if s["times"]:
            avg_t = sum(s["times"]) / len(s["times"])
            min_t = min(s["times"])
            max_t = max(s["times"])
            total_tokens = sum(s["tokens"])
            total_time = sum(s["times"])
            avg_speed = total_tokens / total_time if total_time > 0 else 0
            print(f"{label:<30} {avg_t:>7.1f}s {min_t:>5.1f}s {max_t:>5.1f}s {avg_speed:>9.1f} {s['errors']:>4}")
        else:
            print(f"{label:<30} {'N/A':>8} {'N/A':>6} {'N/A':>6} {'N/A':>10} {s['errors']:>4}")

    print(f"\n{'=' * 80}")
    print("测试完成")


if __name__ == "__main__":
    main()
