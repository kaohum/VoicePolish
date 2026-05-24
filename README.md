# VoicePolish

**语音输入 → AI 润色 → 一键发送**

本地运行的语音输入工具。对着麦克风说话，AI 自动将语音转写为文字并深度整理——纠正错别字、去除口语化表达、重新组织为正式文字，一键复制到剪贴板。

**100% 本地运行，无需联网，数据不上传。**

## 功能特性

- **语音识别**：基于 FunASR SenseVoiceSmall，支持中文，GPU 加速，识别耗时约 3 秒
- **AI 文本整理**：通过本地 Ollama 调用大语言模型，自动纠错 + 润色
- **一键复制**：整理结果自动写入剪贴板，Ctrl+V 即可粘贴发送
- **多模型可选**：启动时可选择不同模型，平衡速度与质量
- **隐私安全**：ASR 和 LLM 均在本地运行，不依赖任何云端服务

## 系统要求

| 项目 | 最低配置 | 推荐配置 |
|---|---|---|
| GPU | NVIDIA GTX 1060 6GB | NVIDIA RTX 2080 Ti 11GB+ |
| 内存 | 8GB | 16GB+ |
| 系统 | Windows 10/11 | Windows 11 |
| Python | 3.10+ | 3.11+ |
| 麦克风 | 任意 | USB 麦克风 |

> **无 GPU？** 可以用 CPU 运行 ASR（速度较慢），LLM 模型选择 qwen3.5:0.8b 即可在 8GB 内存下运行。

## 快速开始

### 1. 安装 Ollama 并下载模型

```powershell
# 下载安装 Ollama: https://ollama.com/download

# 下载推荐模型（默认，速度最快）
ollama pull qwen3.5:2b

# 可选：术语纠错更强的模型（稍慢）
ollama pull qwen3.5:4b
```

### 2. 创建 Python 虚拟环境

```powershell
# 建议使用短路径（避免 Windows 长路径问题）
python -m venv D:\v\vp
D:\v\vp\Scripts\activate
```

### 3. 安装依赖

```powershell
# PyTorch with CUDA 12.6（根据你的 CUDA 版本调整）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126

# 项目依赖
pip install -r requirements.txt

# 安装 ffmpeg（音频处理依赖）
# 方式一：winget
winget install ffmpeg
# 方式二：手动下载 https://ffmpeg.org/download.html
```

### 4. 运行

```powershell
python voice_input.py
```

启动后按提示操作：

```
可选模型:
  [0] qwen3.5:2b   (最快~4s) <-- 默认
  [1] qwen3.5:4b   (术语最强~9s)

选择模型 (回车=默认 qwen3.5:2b):

>>> 按回车开始录音...    ← 按回车，开始说话
                         ← 说完再按回车
[整理结果] xxxxxxxxxxxxxxxx
已复制到剪贴板 -> Ctrl+V 粘贴发送
```

## 工作流程

```
┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────┐
│ 麦克风录音 │───→│ ASR 语音识别  │───→│ LLM 文本整理 │───→│ 剪贴板复制 │
│ (PyAudio) │    │(SenseVoice)  │    │(Ollama API) │    │(pyperclip)│
└──────────┘    └──────────────┘    └─────────────┘    └──────────┘
   按回车开始       ~3 秒识别          ~4 秒整理          Ctrl+V
   再按回车结束
```

## 模型选择

启动时可交互选择模型。不同模型的速度和质量对比：

| 模型 | 平均耗时 | 中文纠错 | 英文术语 | 适用场景 |
|---|---|---|---|---|
| **qwen3.5:2b** (默认) | **~4s** | 良好 | 一般 | 日常聊天，追求速度 |
| qwen3.5:4b | ~9s | 很好 | **最强** | 技术讨论，英文术语多 |
| qwen3.5:0.8b | ~7s | 中等 | 基本可用 | 低配机器（8GB 内存） |
| qwen2.5:7b | ~10s | 很好 | 一般 | 旧版备选 |

> **注意**：Qwen3.5 系列必须关闭 thinking 模式（脚本已自动处理），开启 thinking 会导致模型只思考不输出。

详细的模型评测报告见 [docs/model-evaluation.md](docs/model-evaluation.md)。

## 配置说明

编辑 `voice_input.py` 头部的配置项：

```python
# 音频参数（一般无需修改）
SAMPLE_RATE = 16000    # 采样率
CHANNELS = 1           # 单声道
CHUNK_SIZE = 480       # 缓冲区大小

# Ollama API
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 120   # 超时秒数

# 可选模型列表
AVAILABLE_MODELS = [
    {"name": "qwen3.5:2b",   "think": False, ...},  # 默认
    {"name": "qwen3.5:4b",   "think": False, ...},
    ...
]
```

## 已知限制

1. **非流式识别**：当前 ASR 为录完再识别模式，需要"按回车开始→说话→再按回车结束"
2. **同音字纠错**：所有模型对语音转写特有错误（如"旺网"→"外网"）纠错能力有限
3. **仅 Windows**：当前版本仅测试过 Windows，Linux/macOS 需适配 PyAudio

## Roadmap

### v0.2（当前）
- [x] 基础语音识别 + LLM 整理 + 剪贴板复制
- [x] 多模型选择（qwen3.5:2b/4b/0.8b、qwen2.5:7b）
- [x] 模型评测报告

### v0.3（计划中）
- [ ] 系统托盘常驻 + 全局快捷键
- [ ] 多种 Prompt 模板（聊天/写作/会议）
- [ ] pycorrector 前置纠错（提升同音字纠正能力）

### v1.0（桌面版）
- [ ] 独立桌面应用（Electron/Tauri）
- [ ] 实时转写显示窗口
- [ ] 流式 ASR（FunASR Paraformer）
- [ ] 历史记录与搜索

## 文件结构

```
VoicePolish/
├── voice_input.py          # 主脚本
├── benchmark_models.py     # 模型对比测试脚本
├── requirements.txt        # Python 依赖
├── .gitignore
├── LICENSE                 # MIT
├── README.md               # 本文件
└── docs/
    ├── model-evaluation.md       # 模型评测报告（8 模型实测）
    └── chinese-text-polish-research.md  # 中文润色模型调研
```

## 常用命令

```powershell
# 运行主程序
python voice_input.py

# 运行模型对比测试
python benchmark_models.py

# 查看 ollama 已下载模型
ollama list

# 下载新模型
ollama pull <model_name>
```

## 致谢

- [FunASR](https://github.com/modelscope/FunASR) — 阿里达摩院语音识别框架
- [Ollama](https://ollama.com/) — 本地大模型运行时
- [Qwen3.5](https://qwenlm.github.io/) — 阿里通义千问系列模型

## License

[MIT](LICENSE)
