"""CPU-only Chinese timestamp hints. Local recognition never supplies subtitle text."""
import codecs
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

CACHE = Path.home() / ".cache" / "qwen-audio-transcript"
MODEL = "sherpa-onnx-zipformer-ctc-small-zh-int8-2025-07-16"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL}.tar.bz2"
SHA256 = "6a71c0cc442ba85ac1455ca23e4561e2a1ef18e55269a184a649d54e9cd0524c"
RATE = 16000
WINDOW_SEC = 24
CONTEXT_SEC = 3
FRAME_MS = 40
# CTC peaks slightly precede displayed speech in the reference recording.
DISPLAY_OFFSET_MS = 80


def _install_once(target, populate):
    """Concurrent first runs may prepare the same files. Publish only a complete directory."""
    if target.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "payload"
        stage.mkdir()
        populate(stage)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise


def _dependencies(stage):
    print("首次准备本地校时依赖（仅安装到用户缓存）…", flush=True)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "--only-binary=:all:", "--quiet", "--target", str(stage),
        "numpy>=1.24,<3", "onnxruntime>=1.17,<2", "kaldi-native-fbank==1.24.0",
    ], check=True)


def _download(stage):
    print("首次下载中文 Zipformer 模型（约 50 MB）…", flush=True)
    archive = stage.parent / "model.tar.bz2"
    digest = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as out:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Zipformer 模型校验失败，请检查网络后重试")
    with tarfile.open(archive, "r:bz2") as bundle:
        for name in ("model.int8.onnx", "tokens.txt"):
            member = bundle.getmember(f"{MODEL}/{name}")
            if not member.isfile():
                raise ValueError("Zipformer 模型文件异常")
            with bundle.extractfile(member) as src, (stage / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _tokens(path):
    # Icefall byte-BPE alphabet restricted to the UTF-8 bytes in this pinned Chinese model.
    alphabet = "ġĢģĤĥĦħĨĩĪīĬĭĮįİıĴĵĶķĸĹĺĻļĽľŁłŃńŅņŇňŊŋŌōŎŏŐőŒœŔŕŖŗŘřŚśŜŝŞşŠšŢţŤť"
    byte_map = {c: i for i, c in enumerate(alphabet, 128)}
    byte_map.update({c: i for i, c in enumerate("ƋƌƍƎƏƐ", 228)})
    tokens = {}
    for line in path.read_text("utf-8").splitlines():
        piece, index = line.split()
        if int(index) >= 3:
            tokens[int(index)] = bytes(byte_map[c] for c in piece.replace("▁", ""))
    return tokens


def _characters(ids, tokens):
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    previous = None
    start = 0
    for frame, token in enumerate(ids):
        repeat = token == previous
        previous = token
        if repeat or token not in tokens:
            continue
        for byte in tokens[token]:
            if byte >= 192:
                start = frame * FRAME_MS
            for char in decoder.decode(bytes([byte])):
                if char.isalnum():
                    yield start, char


def _recognizer():
    libs = CACHE / f"runtime-v1-{sys.implementation.cache_tag}-{sys.platform}-{platform.machine()}"
    _install_once(libs, _dependencies)
    sys.path.insert(0, str(libs))
    import kaldi_native_fbank as fbank
    import numpy as np
    import onnxruntime as ort

    model = CACHE / MODEL
    _install_once(model, _download)
    tokens = _tokens(model / "tokens.txt")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.log_severity_level = 3
    session = ort.InferenceSession(str(model / "model.int8.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    config = fbank.FbankOptions()
    config.frame_opts.dither = 0
    config.frame_opts.snip_edges = False
    config.mel_opts.num_bins = 80
    config.mel_opts.high_freq = -400

    def decode(pcm):
        if len(pcm) < RATE // 2:
            pcm = pcm.ljust(RATE // 2, b"\x00")
        bank = fbank.OnlineFbank(config)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        bank.accept_waveform(RATE, samples.tolist())
        bank.input_finished()
        frames = np.array([bank.get_frame(i) for i in range(bank.num_frames_ready)])
        scores, lengths = session.run(None, {
            "x": frames[None, :, :], "x_lens": np.array([len(frames)], dtype=np.int64)
        })
        return _characters(scores[0, :lengths[0]].argmax(axis=1), tokens)

    return decode


def recognize(src):
    """Stream bounded windows with context on each side. Count decoded samples for EOF."""
    decode = _recognizer()
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", src, "-vn",
           "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"]
    step = WINDOW_SEC * RATE * 2
    margin = CONTEXT_SEC * RATE * 2
    events = []
    offset = 0
    count = 0
    left = b""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            chunk = proc.stdout.read(step + margin)
            while chunk:
                current = chunk[:step]
                count += len(current)
                prefix_ms = len(left) * 500 // RATE
                for frame_ms, char in decode(left + chunk):
                    pos = frame_ms - prefix_ms
                    if 0 <= pos < WINDOW_SEC * 1000:
                        events.append((offset + pos + DISPLAY_OFFSET_MS, char))
                left = current[-margin:]
                chunk = chunk[step:] + proc.stdout.read(step)
                offset += WINDOW_SEC * 1000
                if offset % 120000 == 0:
                    print(f"  本地已处理 {offset // 60000} 分钟", flush=True)
        finally:
            proc.stdout.close()
        if proc.wait() or not count:
            raise ValueError("ffmpeg 无法解码音频")
    duration = count * 500 // RATE
    return [(ms, ch) for ms, ch in events if ms < duration], duration
