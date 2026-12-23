"""Match Qwen cues to local Chinese character positions, then schedule a single SRT track."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import math
import re
from typing import NamedTuple
import unicodedata


class Cue(NamedTuple):
    start: int  # milliseconds throughout
    end: int
    text: str


def normalized(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def is_chinese(text):
    return bool(re.search(r"[\u3400-\u9fff]", text))


def _response(text):
    return len(text) <= 5 and re.fullmatch(r"(?:[嗯啊噢哦呃哈对是吧的好哎呀哟嘿呵诶唉行哇]|明白)+", text)


def _step(cue, size):
    average = (cue.end - cue.start) / max(1, size)
    if 85 <= average <= 320:
        return min(300, max(100, average))
    return 180


def _interruptions(cues, texts):
    latest = 0
    for i, (cue, text) in enumerate(zip(cues, texts)):
        if _response(text) or cue.start < latest - 500:
            yield i
        latest = max(latest, cue.start)


def _match(cues, texts, times, heard, interruptions):
    """Sparse weighted LCS. A prefix-max tree avoids comparing the full transcript squared."""
    positions = defaultdict(list)
    for j, char in enumerate(heard):
        positions[char].append(j)

    tree = [(0, -1)] * (len(heard) + 1)
    history = []

    def prefix_best(stop):
        best = (0, -1)
        while stop:
            best = max(best, tree[stop])
            stop -= stop & -stop
        return best

    def update(index, candidate):
        while index < len(tree) and tree[index] < candidate:
            tree[index] = candidate
            index += index & -index

    for i, (cue, text) in enumerate(zip(cues, texts)):
        if i in interruptions:
            continue
        step = _step(cue, len(text))
        for k, char in enumerate(text):
            target = cue.start + k * step
            matches = positions[char]
            left = bisect_left(matches, bisect_left(times, target - 4400))
            right = bisect_left(matches, bisect_left(times, target + 4400))
            # Traverse backwards so one written character can only match once.
            for j in reversed(matches[left:right]):
                score, parent = prefix_best(j)
                reward = 1 - 0.00016 * abs(times[j] - target)
                update(j + 1, (score + reward, len(history)))
                history.append((parent, i, k, j))

    aligned = [{} for _ in cues]
    used = set()
    _, node = prefix_best(len(heard))
    while node != -1:
        node, i, k, j = history[node]
        aligned[i][k] = j
        used.add(j)

    # An overlapping response may occur inside the preceding speaker's sentence.
    for i in sorted(interruptions):
        text = texts[i]
        if not text:
            continue
        start = cues[i].start
        radius = 480 if len(text) == 1 else 1300
        nearby = range(bisect_left(times, start - radius), bisect_right(times, start + radius))
        candidates = (j for j in nearby if heard.startswith(text, j)
                      and used.isdisjoint(range(j, j + len(text))))
        offset = min(candidates, key=lambda j: abs(times[j] - start), default=None)
        if offset is not None:
            aligned[i] = {k: offset + k for k in range(len(text))}
            used.update(aligned[i].values())
    return aligned


def _locate(cue, size, matches, times, duration):
    """Estimate only the missing edges. Never replace the source wording."""
    if not matches:
        return cue
    indices = sorted(matches)
    step = _step(cue, size)
    first, last = indices[0], indices[-1]
    start = times[matches[first]] - first * step
    if first and matches[first] >= first:
        candidate = times[matches[first] - first]
        if abs(candidate - start) < max(220, first * step * 0.7):
            start = candidate
    if len(indices) == 1 and size > 1 and abs(start - cue.start) > 850:
        return cue
    if size >= 5 and first == 0 and 1 in matches:
        second = times[matches[1]]
        if second - start > 1150 and abs(cue.start - second) < abs(cue.start - start):
            start = max(cue.start, second - 450)

    end_index = matches[last]
    next_time = times[end_index + 1] if end_index + 1 < len(times) else duration
    end = min(next_time, times[end_index] + 160) + (size - 1 - last) * step
    if size > 3 and end - start < size * 65:
        return cue
    return Cue(round(max(0, start)), round(min(duration, max(end, start + 80))), cue.text)


def _monotone(values, weights):
    """Weighted isotonic regression by merging adjacent blocks that run backwards."""
    blocks = []
    for value, weight in zip(values, weights):
        total, count = value * weight, 1
        while blocks and blocks[-1][0] * weight > total * blocks[-1][1]:
            old_total, old_weight, old_count = blocks.pop()
            total += old_total
            weight += old_weight
            count += old_count
        blocks.append((total, weight, count))
    return [round(total / weight) for total, weight, count in blocks for _ in range(count)]


def _schedule(rows, duration, min_ms, max_ms, cps, local):
    """Fit starts and ends jointly so an interjection cannot cut a cue to negative length."""
    if not rows:
        return []
    if duration < len(rows):
        raise ValueError("音频过短，无法为每条字幕分配至少 1 毫秒")
    targets, weights, widths = [], [], []
    for cue, text, matched in rows:
        weight = 12 if matched else 7
        if _response(text):
            weight = 1
        elif len(text) <= 3:
            weight = 4
        width = max(min_ms, math.ceil(len(text) * 1000 / cps)) if local else min_ms
        widths.append(min(width, max_ms))
        end = max(cue.start + 1, cue.end) + (140 if matched else 0)
        targets.extend([cue.start, min(end, cue.start + max_ms)])
        weights.extend([2 * weight, weight])

    def fit(lengths):
        offsets = []
        total = 0
        for length in lengths:
            offsets.extend([total, total + length])
            total += length
        shifted = [t - offset for t, offset in zip(targets, offsets)]
        fitted = _monotone(shifted, weights)
        return [min(duration - total, max(0, t)) + off for t, off in zip(fitted, offsets)]

    # Relax reading-time targets only around congested runs of speech.
    if sum(widths) > duration:
        widths = [min(w, duration // len(rows)) for w in widths]
    bounds = fit(widths)
    congested = [i for i, (_, text, _) in enumerate(rows)
                 if abs(bounds[2 * i] - targets[2 * i]) > 1500 and not _response(text)]
    if congested:
        for i in congested:
            for j in range(max(0, i - 4), min(len(rows), i + 5)):
                widths[j] = min(widths[j], 160)
        bounds = fit(widths)
    return _finish(rows, bounds, duration, max_ms)


def _finish(rows, bounds, duration, max_ms):
    result = []
    for i, (cue, _, _) in enumerate(rows):
        start, end = bounds[2 * i:2 * i + 2]
        if i + 1 < len(rows) and bounds[2 * i + 2] - end < 165:
            end = bounds[2 * i + 2]
        end = min(end, start + max_ms)
        if not 0 <= start < end <= duration or (result and result[-1].end > start):
            raise ValueError(f"第 {i + 1} 条字幕时间异常")
        result.append(Cue(start, end, cue.text))
    return result


def retime(cues, duration, events=(), *, min_ms=400, max_ms=7000, cps=9):
    texts = [normalized(cue.text) for cue in cues]
    times = [ms for ms, _ in events]
    heard = "".join(char for _, char in events)
    interruptions = set(_interruptions(cues, texts))
    matches = _match(cues, texts, times, heard, interruptions) if events else [{} for _ in cues]
    matched = sum(map(len, matches))
    if events and matched < 0.2 * sum(map(len, texts)):
        raise ValueError("本地定位与原稿匹配过少，请检查音频和字幕是否对应")
    rows = []
    keys = []
    last_main = 0
    for i, (cue, text, mapping) in enumerate(zip(cues, texts, matches)):
        located = _locate(cue, len(text), mapping, times, duration)
        found = located is not cue
        if not found and (cue.end <= cue.start or (_response(text) and cue.end - cue.start > 600)):
            located = Cue(cue.start, cue.start + max(1, len(text)) * 180, cue.text)
        # Keep main speech in transcript order even when only one side was matched.
        # Interjections may move to the nearer boundary of a long utterance.
        order = located.start
        if events:
            order = located.start + located.end
            if i not in interruptions:
                last_main = max(last_main, order)
                order = last_main
        keys.append(order)
        rows.append((located, text, found))
    rows = [rows[i] for i in sorted(range(len(rows)), key=keys.__getitem__)]
    result = _schedule(rows, duration, min_ms, max_ms, cps, bool(events))
    return result, sum(not found for _, _, found in rows)
