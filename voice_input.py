"""
语音输入 AI 整理工具 - 最小原型

运行：
    D:\v\vi\Scripts\python D:\GIT\information\dev\voice-input\voice_input.py

日志文件：
    D:\GIT\information\dev\voice-input\voice_input.log
"""

import sys
import os
import time
import wave
import tempfile
import threading
import traceback
import logging

# ============ 日志配置 ============
LOG_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(LOG_DIR, "voice_input.log")

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8", mode="w"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("voice_input")

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import requests
import pyaudio
import pyperclip

# ============ 配置 ============

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 480

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 120

# 可选模型列表（name: ollama 名称, think: None=不传/FALSE=关闭/FALSE=关闭思考）
AVAILABLE_MODELS = [
    {"name": "qwen3.5:2b",   "think": False, "label": "qwen3.5:2b   (最快~4s)"},
    {"name": "qwen3.5:4b",   "think": False, "label": "qwen3.5:4b   (术语最强~9s)"},
    {"name": "qwen3.5:0.8b", "think": False, "label": "qwen3.5:0.8b  (轻量~7s)"},
    {"name": "qwen2.5:7b",   "think": None,  "label": "qwen2.5:7b   (旧版~10s)"},
]
OLLAMA_MODEL_CFG = AVAILABLE_MODELS[0]  # 默认: qwen3.5:2b

REWRITE_PROMPT = """以下是语音识别（ASR）转写的文字，其中包含同音字错误、错别字和口语化表达。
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

# ============ ASR 引擎 ============

class ASREngine:
    def __init__(self):
        log.info("正在加载 ASR 模型 SenseVoiceSmall ...")
        t0 = time.time()
        try:
            from funasr import AutoModel
            self.model = AutoModel(
                model="iic/SenseVoiceSmall",
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device="cuda:0",
                disable_update=True,
            )
            dt = time.time() - t0
            log.info(f"ASR 模型加载完成 ({dt:.1f}s)")
        except Exception as e:
            log.error(f"ASR 模型加载失败: {e}")
            log.debug(traceback.format_exc())
            raise

    def recognize(self, audio_data: bytes) -> str:
        import numpy as np
        # PCM bytes -> int16 numpy array -> float32, simulating file read
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        try:
            t0 = time.time()
            res = self.model.generate(
                input=audio_np,
                cache={},
                language="zh",
                use_itn=True,
                batch_size_s=0,
            )
            from funasr.utils.postprocess_utils import rich_transcription_postprocess
            text = rich_transcription_postprocess(res[0]["text"])
            dt = time.time() - t0
            log.info(f"识别完成 ({dt:.2f}s): {text.strip()[:100]}")
            return text.strip()
        except Exception as e:
            log.error(f"识别失败: {e}")
            log.debug(traceback.format_exc())
            return ""


# ============ LLM 整理 ============

def rewrite_with_llm(text: str) -> str:
    prompt = REWRITE_PROMPT.format(text=text)
    model_name = OLLAMA_MODEL_CFG["name"]
    try:
        log.info(f"调用 ollama ({model_name})...")
        t0 = time.time()
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3},
        }
        if OLLAMA_MODEL_CFG["think"] is not None:
            payload["think"] = OLLAMA_MODEL_CFG["think"]
        resp = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        result = data.get("response", "").strip()
        dt = time.time() - t0
        log.info(f"LLM 整理完成 ({dt:.1f}s)")
        log.debug(f"LLM 原始返回: {result[:200]}")
        return result
    except requests.exceptions.ConnectionError:
        log.error("无法连接 ollama (localhost:11434)，请确认已启动: ollama serve")
        return ""
    except requests.exceptions.ReadTimeout:
        log.error(f"ollama 响应超时 ({OLLAMA_TIMEOUT}s)，模型可能正在首次加载，请重试")
        return ""
    except Exception as e:
        log.error(f"LLM 调用失败: {e}")
        log.debug(traceback.format_exc())
        return ""


# ============ 录音器 ============

class Recorder:
    def __init__(self):
        self.pa = pyaudio.PyAudio()
        self.frames = []
        self.recording = False
        self.stream = None
        self.thread = None

    def start(self):
        self.frames = []
        self.recording = True
        try:
            self.stream = self.pa.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
            )
        except Exception as e:
            log.error(f"麦克风打开失败: {e}")
            self.recording = False
            return False

        self.thread = threading.Thread(target=self._record, daemon=True)
        self.thread.start()
        return True

    def _record(self):
        while self.recording:
            try:
                data = self.stream.read(CHUNK_SIZE, exception_on_overflow=False)
                self.frames.append(data)
            except OSError:
                break
            except Exception:
                break

    def stop(self) -> bytes:
        self.recording = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
        data = b"".join(self.frames)
        duration = len(data) / (SAMPLE_RATE * 2)
        log.info(f"录音时长: {duration:.1f}s, 数据量: {len(data)} bytes")
        return data

    def list_devices(self):
        log.info("可用音频输入设备:")
        for i in range(self.pa.get_device_count()):
            info = self.pa.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                log.info(f"  [{i}] {info['name']} (输入通道: {info['maxInputChannels']})")


# ============ 主流程 ============

def main():
    log.info("=" * 40)
    log.info("语音输入 AI 整理工具 v0.2 启动")
    log.info(f"日志文件: {LOG_FILE}")
    log.info("=" * 40)

    # Step 1: 检查环境
    log.info("--- 检查环境 ---")
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            log.info(f"PyTorch {torch.__version__}, CUDA OK, GPU: {gpu_name} ({vram:.1f}GB)")
        else:
            log.warning("CUDA 不可用，将使用 CPU（速度较慢）")
    except ImportError:
        log.error("PyTorch 未安装")
        return

    try:
        import funasr
        log.info(f"FunASR {funasr.__version__}")
    except ImportError:
        log.error("FunASR 未安装: pip install funasr")
        return

    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        models = [m["name"] for m in resp.json().get("models", [])]
        log.info(f"ollama 已启动, 可用模型: {models}")

        # 过滤出本地已有的可选模型
        available = [m for m in AVAILABLE_MODELS if any(m["name"] in x for x in models)]
        if not available:
            log.warning(f"无可用模型，请先下载: ollama pull {AVAILABLE_MODELS[0]['name']}")
            return

        # 模型选择
        global OLLAMA_MODEL_CFG
        if len(available) == 1:
            OLLAMA_MODEL_CFG = available[0]
            log.info(f"自动选择唯一可用模型: {OLLAMA_MODEL_CFG['name']}")
        else:
            print("\n可选模型:")
            for i, m in enumerate(available):
                marker = " <-- 默认" if m["name"] == OLLAMA_MODEL_CFG["name"] else ""
                print(f"  [{i}] {m['label']}{marker}")
            try:
                choice = input(f"选择模型 (回车=默认 {OLLAMA_MODEL_CFG['name']}): ").strip()
                if choice and choice.isdigit() and 0 <= int(choice) < len(available):
                    OLLAMA_MODEL_CFG = available[int(choice)]
            except (EOFError, ValueError):
                pass
            log.info(f"已选择模型: {OLLAMA_MODEL_CFG['name']}")
    except Exception:
        log.error("ollama 未启动或无法连接，请运行: ollama serve")
        return

    # Step 2: 麦克风
    recorder = Recorder()
    recorder.list_devices()

    # Step 3: 加载 ASR
    log.info("--- 加载语音识别模型 ---")
    try:
        asr = ASREngine()
    except Exception:
        log.error("ASR 模型加载失败，无法继续")
        return

    log.info("--- 准备就绪 ---")
    log.info("按回车开始录音，再按回车结束。Ctrl+C 退出")

    try:
        while True:
            try:
                input("\n>>> 按回车开始录音...")
            except EOFError:
                break

            log.info("开始录音...")
            ok = recorder.start()
            if not ok:
                continue

            try:
                input()
            except EOFError:
                pass

            audio_data = recorder.stop()

            if len(audio_data) < SAMPLE_RATE * 2 * 0.3:
                log.info("录音太短 (<0.3s)，已忽略")
                continue

            # ASR
            raw_text = asr.recognize(audio_data)
            if not raw_text:
                log.info("未识别到有效内容")
                continue
            log.info(f"[原文] {raw_text}")

            # LLM
            polished = rewrite_with_llm(raw_text)
            if not polished:
                log.info("LLM 未返回结果，使用原始转写")
                polished = raw_text

            log.info("=" * 40)
            log.info(f"[整理结果] {polished}")
            log.info("=" * 40)

            # 剪贴板
            try:
                pyperclip.copy(polished)
                log.info("已复制到剪贴板 -> Ctrl+V 粘贴发送")
            except Exception as e:
                log.warning(f"剪贴板复制失败: {e}")

    except KeyboardInterrupt:
        log.info("用户退出，再见!")


if __name__ == "__main__":
    main()
