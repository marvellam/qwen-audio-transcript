"""本地音频/视频 -> 阿里云百炼 qwen-audio-3.1-asr-flash-filetrans -> 逐字稿 + SRT 字幕。

用法:
    python transcribe.py <输入文件> [选项]

需要:
    - 环境变量 DASHSCOPE_API_KEY：能调用 qwen-audio-3.1-asr-flash-filetrans 的阿里云百炼 API Key
    - ffmpeg / ffprobe
    - Python 3.8+，中文本地校时首次运行自动准备依赖

流程: ffmpeg 转单声道 -> 上传到百炼临时存储 -> 提交异步转写任务 -> 轮询 -> 生成文件
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

if __package__:
    from . import subtitle_timing as timing
else:
    import subtitle_timing as timing

MODEL = "qwen-audio-3.1-asr-flash-filetrans"
DEFAULT_BASE = "https://dashscope.aliyuncs.com"

# 字幕规则（参考 Netflix 简体中文字幕规范，行宽按竖屏视频收窄）
SRT_MAX_CHARS = 14     # 每条最多字数（单行）
SRT_MIN_DUR = 0.4      # 短回应的目标最短显示秒数
SRT_MAX_DUR = 7.0      # 每条最长显示秒数
SRT_PAUSE_GAP = 0.8    # 词间停顿超过这个秒数就断条
SRT_MAX_CPS = 9        # 阅读速度提示阈值（字/秒）

PAUSE_PUNCT = set("，。！？；：、,.!?;:…")

KEY_HELP = """\
缺少 API Key，无法调用 {model}。

请提供一个能调用 {model} 的阿里云百炼（DashScope）API Key：
  1. 登录阿里云百炼控制台 https://bailian.console.aliyun.com/ ，在「API-KEY」页面创建 Key
  2. 确认该 Key 所在账号/业务空间已开通 {model}
  3. 设置环境变量 DASHSCOPE_API_KEY：
       Windows PowerShell:  setx DASHSCOPE_API_KEY "sk-xxx"   （设置后重开终端）
       macOS / Linux:       export DASHSCOPE_API_KEY="sk-xxx"  （写进 ~/.zshrc 或 ~/.bashrc）
     或临时用参数 --api-key sk-xxx
"""


# ---------- 小工具 ----------

def die(msg, code=1):
    print(msg, file=sys.stderr)
    sys.exit(code)


def hms(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def srt_time(sec):
    ms = max(0, int(round(sec * 1000)))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"


def http_json(url, key, data=None, headers=None, timeout=60):
    h = {"Authorization": "Bearer " + key}
    if data is not None:
        h["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        hint = ""
        if e.code in (401, 403):
            hint = "\n提示：Key 无效，或该 Key 没有开通 " + MODEL + "，或 Key 与地域（--base-url）不匹配。"
        die(f"请求失败 HTTP {e.code}：{url.split('?')[0]}\n{body}{hint}")
    except urllib.error.URLError as e:
        die(f"网络错误：{e}")


# ---------- 第 1 步：转单声道 ----------

def prepare_audio(src, workdir):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
         "-of", "csv=p=0", src], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        die(f"ffprobe 读取失败：{r.stderr.strip()}")
    if not r.stdout.strip():
        die(f"文件里没有音轨：{src}")
    dst = os.path.join(workdir, "audio_mono16k.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "libmp3lame", "-b:a", "64k", dst], check=True)
    d = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", dst], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
    return dst, float(d or 0)


# ---------- 第 2 步：上传到百炼临时存储 ----------

def upload(base, key, path):
    pol = http_json(f"{base}/api/v1/uploads?action=getPolicy&model={MODEL}", key)
    d = pol.get("data") or die(f"获取上传凭证失败：{pol}")
    size_mb = os.path.getsize(path) / 1024 / 1024
    if size_mb > float(d.get("max_file_size_mb", 1024)):
        die(f"文件 {size_mb:.0f} MB，超过上传上限 {d.get('max_file_size_mb')} MB")
    obj = f"{d['upload_dir']}/{uuid.uuid4().hex}{os.path.splitext(path)[1]}"
    fields = {
        "OSSAccessKeyId": d["oss_access_key_id"],
        "Signature": d["signature"],
        "policy": d["policy"],
        "x-oss-object-acl": d["x_oss_object_acl"],
        "x-oss-forbid-overwrite": d["x_oss_forbid_overwrite"],
        "key": obj,
        "success_action_status": "200",
    }
    boundary = "----qwenasr" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{os.path.basename(path)}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode())
    with open(path, "rb") as f:
        parts.append(f.read())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(d["upload_host"], data=b"".join(parts), headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            if r.status != 200:
                die(f"上传失败 HTTP {r.status}")
    except urllib.error.HTTPError as e:
        die(f"上传失败 HTTP {e.code}：{e.read().decode('utf-8', 'replace')[:300]}")
    return "oss://" + obj


# ---------- 第 3 步：提交 + 轮询 ----------

def transcribe(base, key, oss_url, diarize, speakers, max_wait):
    params = {}
    if diarize:
        params["diarization_enabled"] = True
        if speakers:
            params["speaker_count"] = speakers
    sub = http_json(
        f"{base}/api/v1/services/audio/asr/transcription", key,
        data={"model": MODEL, "input": {"file_urls": [oss_url]}, "parameters": params},
        headers={"X-DashScope-Async": "enable", "X-DashScope-OssResourceResolve": "enable"})
    task = (sub.get("output") or {}).get("task_id") or die(f"提交任务失败：{sub}")
    print(f"任务已提交：{task}", flush=True)
    t0 = time.time()
    while True:
        r = http_json(f"{base}/api/v1/tasks/{task}", key)
        o = r.get("output") or {}
        st = o.get("task_status")
        if st in ("SUCCEEDED", "FAILED", "CANCELED", "UNKNOWN"):
            break
        if time.time() - t0 > max_wait:
            die(f"等待超过 {max_wait} 秒仍未完成，任务号 {task}，可稍后重试。")
        print(f"  {st} … 已等 {int(time.time() - t0)} 秒", flush=True)
        time.sleep(4)
    res = (o.get("results") or [{}])[0]
    if st != "SUCCEEDED" or res.get("subtask_status") not in (None, "SUCCEEDED"):
        die(f"转写失败：{st} {res.get('code', '')} {res.get('message', '')}\n{json.dumps(o, ensure_ascii=False)[:800]}")
    url = res.get("transcription_url") or o.get("transcription_url")
    with urllib.request.urlopen(url, timeout=120) as f:
        return json.load(f)


# ---------- 第 4 步：生成文件 ----------

def get_sentences(result):
    out = []
    for tr in result.get("transcripts", []):
        out += tr.get("sentences", [])
    out.sort(key=lambda s: s.get("begin_time", 0))
    return out


def srt_clean(text):
    """Netflix 简中规则：逗号句号换空格，问号叹号保留全角，行尾不留顿号。"""
    t = text.replace("?", "？").replace("!", "！")
    t = re.sub(r"[，。,；;]|(?<![0-9])\.(?![0-9])", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.rstrip("、：: ").strip()


def split_cues(sentences):
    """把句子拆成字幕条。优先在标点处断，其次在词边界断，不切开词。"""
    cues = []
    for s in sentences:
        words = s.get("words") or []
        if not words:
            text = srt_clean(s.get("text", ""))
            if not text:
                continue
            b, e = s["begin_time"] / 1000, s["end_time"] / 1000
            n = max(1, -(-len(text) // SRT_MAX_CHARS))
            step = (e - b) / n
            for i in range(n):
                cues.append([b + i * step, b + (i + 1) * step,
                             text[i * SRT_MAX_CHARS:(i + 1) * SRT_MAX_CHARS]])
            continue

        cur, cb, ce = "", None, None

        def flush():
            nonlocal cur, cb, ce
            t = srt_clean(cur)
            if t:
                cues.append([cb, ce, t])
            cur, cb, ce = "", None, None

        for w in words:
            tok = (w.get("text") or "") + (w.get("punctuation") or "")
            wb, we = w["begin_time"] / 1000, w["end_time"] / 1000
            if len(srt_clean(tok)) > SRT_MAX_CHARS:
                flush()
                text = srt_clean(tok)
                for i in range(0, len(text), SRT_MAX_CHARS):
                    end = min(i + SRT_MAX_CHARS, len(text))
                    cues.append([wb + (we - wb) * i / len(text),
                                 wb + (we - wb) * end / len(text), text[i:end]])
                continue
            if cur:
                too_long = len(srt_clean(cur + tok)) > SRT_MAX_CHARS
                too_slow = we - cb > SRT_MAX_DUR
                paused = wb - ce > SRT_PAUSE_GAP
                if too_long or too_slow or paused:
                    flush()
            if not cur:
                tok = tok.lstrip()
                cb = wb
            cur += tok
            ce = we
            # 已经够长又遇到停顿标点，就在这里断
            if tok and tok[-1] in PAUSE_PUNCT and len(srt_clean(cur)) >= SRT_MAX_CHARS * 0.5:
                flush()
        flush()

    return [timing.Cue(round(b * 1000), round(e * 1000), t) for b, e, t in cues]


def build_cues(sentences):
    """Compatibility entry point for callers with only a Qwen result."""
    cues = split_cues(sentences)
    duration = max((max(c.end, c.start + 400) for c in cues), default=0)
    fitted, _ = timing.retime(cues, duration)
    return [[c.start / 1000, c.end / 1000, c.text] for c in fitted]


def read_srt(path):
    def milliseconds(value):
        h, m, s, ms = map(int, re.split("[:,.]", value))
        return ((h * 60 + m) * 60 + s) * 1000 + ms

    text = Path(path).read_text(encoding="utf-8-sig").strip()
    stamp = r"(\d+:\d{2}:\d{2}[,.]\d{3})"
    cues = []
    for number, block in enumerate(re.split(r"\n\s*\n", text), 1):
        lines = block.splitlines()
        if lines and lines[0].strip().isdigit():
            lines.pop(0)
        if len(lines) < 2:
            raise ValueError(f"第 {number} 条字幕缺少时间或文字")
        match = re.fullmatch(stamp + r"\s*-->\s*" + stamp, lines[0].strip())
        if not match:
            raise ValueError(f"第 {number} 条字幕时间格式错误")
        start, end = map(milliseconds, match.groups())
        cues.append(timing.Cue(start, end, "\n".join(lines[1:])))
    return cues


def write_srt(cues, dest, src, duration, local, strict=False):
    if not cues:
        raise ValueError("没有可导出的字幕")
    events = []
    if local and any(timing.is_chinese(c.text) for c in cues):
        print("使用本地 Zipformer 对齐中文字幕 …", flush=True)
        try:
            if __package__:
                from . import local_asr
            else:
                import local_asr
            events, duration = local_asr.recognize(src)
            if not events:
                raise ValueError("未定位到中文语音")
        except Exception as exc:
            if strict:
                raise RuntimeError(f"本地校时失败：{exc}") from exc
            print(f"警告：本地校时失败，使用百炼时间并校正重叠：{exc}", file=sys.stderr)
    elif strict:
        raise ValueError("本地校时需要中文字幕")
    settings = dict(min_ms=round(SRT_MIN_DUR * 1000), max_ms=round(SRT_MAX_DUR * 1000),
                    cps=SRT_MAX_CPS)
    try:
        result, missing = timing.retime(cues, duration, events, **settings)
    except ValueError as exc:
        if strict or not events:
            raise
        print(f"警告：{exc}，使用百炼时间并校正重叠", file=sys.stderr)
        events = []
        result, missing = timing.retime(cues, duration, **settings)
    if events:
        print(f"本地校时完成：{len(result) - missing} 条获得声学定位，"
              f"{missing} 条参考原时间排入单轨，请复核短回应与插话。")
    else:
        print("字幕使用百炼时间，已校正重叠。")
    lines = []
    fast = 0
    for i, (begin, end, text) in enumerate(result, 1):
        if len(text.replace(" ", "")) * 1000 > SRT_MAX_CPS * (end - begin):
            fast += 1
        lines.extend([str(i), f"{srt_time(begin / 1000)} --> {srt_time(end / 1000)}", text, ""])
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_text("\n".join(lines), encoding="utf-8")
        os.replace(temp_path, dest)
    finally:
        temp_path.unlink(missing_ok=True)
    return fast


def write_outputs(result, outd, stem, title, src, dur, diarize, local=True):
    os.makedirs(outd, exist_ok=True)
    sents = get_sentences(result)
    if not sents:
        die("转写结果为空（音频可能没有人声）。原始结果已保存。")

    spk_ids = sorted({s.get("speaker_id") for s in sents if s.get("speaker_id") is not None})
    show_spk = diarize and len(spk_ids) > 1
    spk_name = {sid: f"说话人{i + 1}" for i, sid in enumerate(spk_ids)}

    # 按说话人轮次合并成段
    turns = []
    for s in sents:
        sid = s.get("speaker_id") if show_spk else None
        if turns and turns[-1]["sid"] == sid and not (not show_spk and len(turns[-1]["text"]) > 300):
            turns[-1]["text"] += s["text"]
        else:
            turns.append({"sid": sid, "t": s["begin_time"] / 1000, "text": s["text"]})

    full = "\n\n".join(t["text"].strip() for t in turns)
    with open(os.path.join(outd, f"{stem}-全文.txt"), "w", encoding="utf-8") as f:
        f.write(full + "\n")

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    chars = sum(len(s["text"]) for s in sents)
    md = [
        f"# {title}", "",
        "| 项目 | 内容 |", "| --- | --- |",
        f"| 源文件 | `{os.path.basename(src)}` |",
        f"| 时长 | {hms(dur)} |",
        f"| 字数 | {chars} |",
        f"| 说话人 | {len(spk_ids) if diarize else '未开启区分'} |",
        f"| 转写模型 | {MODEL} |",
        f"| 转写时间 | {now} |", "",
        "> 未改字的原始识别结果。时间码来自模型，精确到句。",
    ]
    if show_spk:
        md.append("> 说话人由模型自动区分，编号按首次出现顺序排列，可能有误，引用前请核对。")
    md += ["", "---", ""]
    for t in turns:
        label = f"**{spk_name[t['sid']]}**：" if show_spk else ""
        md.append(f"[{hms(t['t'])}] {label}{t['text'].strip()}")
        md.append("")
    with open(os.path.join(outd, f"{stem}-逐字稿.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    cues = split_cues(sents)
    fast = write_srt(cues, Path(outd) / f"{stem}.srt", src, round(dur * 1000), local)

    return {"sentences": len(sents), "chars": chars, "speakers": len(spk_ids),
            "cues": len(cues), "fast_cues": fast}


# ---------- 入口 ----------

def main():
    # 被 Agent 或管道调用时统一输出 UTF-8，避免 Windows 下中文乱码
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="本地音频/视频转逐字稿和 SRT（阿里云百炼 " + MODEL + "）")
    ap.add_argument("src", help="音频或视频文件路径")
    ap.add_argument("--out", help="输出目录，默认在输入文件旁建 <文件名>-转写/")
    ap.add_argument("--title", help="逐字稿标题，默认用文件名")
    ap.add_argument("--speakers", type=int, help="预估说话人数（2-100），不填由模型判断")
    ap.add_argument("--no-diarization", action="store_true", help="不区分说话人")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--no-local-align", action="store_true", help="只用百炼时间，校正重叠")
    modes.add_argument("--retime-srt", metavar="SRT", help="仅本地校时已有中文字幕，无需上传或 API Key")
    ap.add_argument("--api-key", help="API Key，默认读环境变量 DASHSCOPE_API_KEY")
    ap.add_argument("--base-url", help="接口地址，默认读环境变量 DASHSCOPE_BASE_URL，再默认北京地域 " + DEFAULT_BASE)
    ap.add_argument("--max-wait", type=int, default=3600, help="最长等待秒数，默认 3600")
    a = ap.parse_args()

    key = a.api_key or os.environ.get("DASHSCOPE_API_KEY", "")
    if not key and not a.retime_srt:
        die(KEY_HELP.format(model=MODEL), code=2)
    base = (a.base_url or os.environ.get("DASHSCOPE_BASE_URL") or DEFAULT_BASE).rstrip("/")

    for tool in ("ffmpeg", "ffprobe"):
        try:
            subprocess.run([tool, "-version"], capture_output=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            die(f"找不到 {tool}，请先安装 ffmpeg 并加入 PATH。")

    src = os.path.abspath(a.src)
    if not os.path.isfile(src):
        die(f"找不到文件：{src}")
    stem = os.path.splitext(os.path.basename(src))[0]
    outd = os.path.abspath(a.out or os.path.join(os.path.dirname(src), f"{stem}-转写"))
    if a.retime_srt:
        dest = Path(outd) / f"{stem}-本地校时.srt"
        if dest.resolve() in (Path(a.retime_srt).resolve(), Path(src).resolve()):
            die("输出与输入同名，请用 --out 指定其他目录")
        try:
            cues = read_srt(a.retime_srt)
            fast = write_srt(cues, dest, src, None, local=True, strict=True)
        except (OSError, RuntimeError, ValueError) as exc:
            die(str(exc))
        print(f"完成：{dest}（{len(cues)} 条，{fast} 条超过每秒 {SRT_MAX_CPS} 字）")
        return
    diarize = not a.no_diarization
    if a.speakers is not None and not 2 <= a.speakers <= 100:
        die("--speakers 需在 2 到 100 之间")

    with tempfile.TemporaryDirectory() as work:
        print("1/4 转换音频为单声道 …", flush=True)
        audio, dur = prepare_audio(src, work)
        print(f"    时长 {hms(dur)}", flush=True)
        if diarize and dur > 2 * 3600:
            print("    注意：超过 2 小时，开启说话人区分时可能失败或超时，可加 --no-diarization", flush=True)
        print("2/4 上传到百炼临时存储（48 小时后自动失效）…", flush=True)
        oss_url = upload(base, key, audio)

    print("3/4 转写中 …", flush=True)
    result = transcribe(base, key, oss_url, diarize, a.speakers, a.max_wait)
    os.makedirs(outd, exist_ok=True)
    with open(os.path.join(outd, f"{stem}-原始结果.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    print("4/4 生成文件 …", flush=True)
    st = write_outputs(result, outd, stem, a.title or stem, src, dur, diarize, not a.no_local_align)
    print(f"完成：{outd}")
    print(f"  {stem}-逐字稿.md   {st['sentences']} 句，{st['chars']} 字，说话人 {st['speakers'] if diarize else '未区分'}")
    print(f"  {stem}.srt         {st['cues']} 条字幕" +
          (f"（{st['fast_cues']} 条语速超过每秒 {SRT_MAX_CPS} 字）" if st["fast_cues"] else ""))
    print(f"  {stem}-全文.txt")
    print(f"  {stem}-原始结果.json")


if __name__ == "__main__":
    main()
