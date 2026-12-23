# qwen-audio-transcript

把本地音频或视频转成**带说话人区分的逐字稿**和 **SRT 字幕**，使用阿里云百炼的 `qwen-audio-3.1-asr-flash-filetrans` 模型。

既可以作为 Agent Skill 使用（Claude Code、Codex 等），也可以直接在命令行运行。

## 能做什么

- 输入：任意 ffmpeg 能读取的音频或视频（mp3、m4a、wav、mp4、mov、mkv 等）。
- 输出：
  - `<文件名>-逐字稿.md`：按说话人分段，每段带时间码
  - `<文件名>.srt`：只有文字的字幕，每条一行，最多 14 个字
  - `<文件名>-全文.txt`：纯文本
  - `<文件名>-原始结果.json`：模型原始返回，含词级时间码
- 新转写整份音频只提交一次。逐字稿保留百炼原文、说话人和原始时间。中文字幕另用本地 Zipformer 定位发音，再匹配原文、重排插话并检查时间轴。

## 准备

1. **Python 3.8 或更高版本**。中文校时推荐 64 位 Python 3.11 或 3.12，并确保可用 pip。
2. **ffmpeg**，并加入 PATH。
   - Windows：`winget install Gyan.FFmpeg`
   - macOS：`brew install ffmpeg`
3. **新转写需要阿里云百炼 API Key**，需要能调用 `qwen-audio-3.1-asr-flash-filetrans`。已有中文字幕单独校时可跳过这一步。
   - 在 [百炼控制台](https://bailian.console.aliyun.com/) 的「API-KEY」页面创建 Key，并确认已开通该模型。
   - 设置环境变量：

     ```powershell
     setx DASHSCOPE_API_KEY "sk-xxx"
     ```

     macOS / Linux：在 `~/.zshrc` 或 `~/.bashrc` 里加一行 `export DASHSCOPE_API_KEY="sk-xxx"`。
   - Key 属于新加坡等国际地域时，再设置 `DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com`。默认是北京地域。

## 安装为 Skill

把整个仓库放进 Agent 的 skills 目录：

```powershell
git clone https://github.com/marvellam/qwen-audio-transcript "$HOME\.claude\skills\qwen-audio-transcript"
```

- Claude Code：`~/.claude/skills/qwen-audio-transcript`
- Codex：`~/.codex/skills/qwen-audio-transcript`

也可以用 [skills CLI](https://github.com/vercel-labs/skills) 安装：

```powershell
npx skills add marvellam/qwen-audio-transcript
```

装好后对 Agent 说「把 `D:\录音\访谈.mp4` 转成逐字稿和字幕」即可。

## 命令行直接使用

```powershell
python scripts/transcribe.py "D:\录音\访谈.mp4"
```

| 参数 | 作用 |
| --- | --- |
| `--out <目录>` | 输出目录，默认在输入文件旁边建 `<文件名>-转写/` |
| `--title <标题>` | 逐字稿标题，默认用文件名 |
| `--speakers <N>` | 预估说话人数（2-100） |
| `--no-diarization` | 不区分说话人 |
| `--api-key <key>` | 临时指定 Key，默认读 `DASHSCOPE_API_KEY` |
| `--base-url <url>` | 接口地址，默认读 `DASHSCOPE_BASE_URL`，再默认北京地域 |
| `--max-wait <秒>` | 最长等待时间，默认 3600 |
| `--no-local-align` | 新转写只用百炼时间并校正重叠，跳过本地模型和依赖安装 |
| `--retime-srt <文件>` | 仅用原音视频校时已有 UTF-8 中文字幕，无需 API Key，与上一项互斥 |

### 已有 SRT，修正时间轴

```powershell
python scripts/transcribe.py "D:\录音\访谈.mp4" --retime-srt "D:\录音\访谈.srt"
```

使用与字幕对应的同一剪辑版本。生成 `访谈-转写/访谈-本地校时.srt`。保留每条字幕的原文和分行，插话可能调整顺序。本地校时失败时退出并报告原因。此入口不会上传录音。

### 首次本地校时

程序从 [sherpa-onnx 官方发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 下载约 50 MB 的 `sherpa-onnx-zipformer-ctc-small-zh-int8-2025-07-16`，核对 SHA-256，并通过 pip 准备 NumPy、ONNX Runtime 和 kaldi-native-fbank。模型和依赖放在用户缓存 `~/.cache/qwen-audio-transcript/`，Windows 实测合计约 170 MiB。后续复用缓存，在 CPU 上运行。

本地识别用于找时间，文字以原稿为准。短回应、多人抢话、同音词需要重点复核。纯外语的新转写沿用百炼时间。新转写遇到下载、兼容性或匹配问题会打印警告，按百炼时间安排单轨字幕；环境就绪后可用 `--retime-srt` 重新校时。

## 处理流程

1. ffmpeg 把输入转成 16kHz 单声道 mp3。说话人区分只支持单声道。
2. 通过百炼的临时上传接口上传音频，拿到 `oss://` 地址。
3. 提交异步转写任务，开启说话人区分，然后轮询直到完成。
4. 下载并保存原始 JSON，生成逐字稿和全文。按标点和词边界分行，中文默认用本地模型重新定位，再导出字幕。

## 字幕规则

参考 [Netflix 简体中文字幕规范](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215986007-Chinese-Simplified-Timed-Text-Style-Guide)，行宽按竖屏视频收窄：

- 每条一行，最多 14 个字
- 逗号、句号换成空格；问号、感叹号保留，统一用全角
- 优先在标点处断开，其次在词与词之间断开；词间停顿超过 0.8 秒也会断开
- 新转写每条显示目标为 0.4 至 7 秒，抢话密集时优先保持时间同步。导出前检查起止时间、重叠和音频边界
- 完成时提示每秒超过 9 字的条数，以及本地校时中沿用原时间估计的条数

数值在 `scripts/transcribe.py` 顶部的 `SRT_*` 常量里，可以按需修改。

## 限制和隐私

- 新转写会把音频上传到阿里云百炼的临时存储，48 小时后自动失效。保密内容请先确认能否上传。
- 说话人编号按出现顺序排列，模型不知道谁是谁，可能分错，引用前请核对。
- 官方文档建议开启说话人区分时单个文件不超过 2 小时。
- 费用按百炼的模型计费，见[模型页面](https://help.aliyun.com/en/model-studio/qwen-audio-3-1-asr-flash-filetrans)。

## License

MIT
