"""FFmpeg editing module: hook audio preview extraction, selection duration validation,
frame-accurate trim/speed/concat assembly (with >40-segment batching & VideoToolbox fallback),
and ffprobe output verification.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.asr import get_media_duration

MAX_SEGMENTS_PER_PASS = 40
SHORT_SENTENCE_SEC = 0.8
LONG_SENTENCE_SEC = 8.0
VERIFY_TOLERANCE_SEC = 1.0
DEFAULT_SILENCE_DB = -36.0
DEFAULT_MIN_SILENCE_SEC = 0.45
DEFAULT_KEEP_BREATH_SEC = 0.16
DEFAULT_ZOOM_FACTOR = 1.08

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS (or H:MM:SS when >= 1 hour)."""
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def check_ffmpeg_available() -> dict[str, Any]:
    """Check whether ffmpeg and ffprobe are available on PATH."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    version_line = ""
    if ffmpeg_path:
        proc = subprocess.run([ffmpeg_path, "-version"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            version_line = proc.stdout.splitlines()[0]
    return {
        "ok": bool(ffmpeg_path and ffprobe_path),
        "ffmpeg": ffmpeg_path or "",
        "ffprobe": ffprobe_path or "",
        "version": version_line,
    }


def cut_hook_audio(
    video_path: str | Path,
    start: float,
    end: float,
    out_wav: str | Path,
) -> Path:
    """Fast-extract original audio for a hook preview into a WAV file."""
    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_clamped = max(0.0, float(start))
    dur = max(0.1, float(end) - start_clamped)

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_clamped:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-vn",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"截取钩子试听音频失败:\n{proc.stderr[-800:]}")
    return out_path


def validate_selection(
    sentences: list[dict[str, Any]],
    indices: list[int],
    speed: float = 1.1,
) -> dict[str, Any]:
    """Calculate total duration (0.1s precision) and flag overly short (<0.8s) or long (>8s) sentences."""
    sent_map = {int(s["index"]): s for s in sentences}
    spd = max(0.5, float(speed))

    raw_total = 0.0
    too_short: list[dict[str, Any]] = []
    too_long: list[dict[str, Any]] = []
    valid_count = 0

    for idx in indices:
        s = sent_map.get(int(idx))
        if not s:
            continue
        dur = max(0.0, float(s["end"]) - float(s["start"]))
        raw_total += dur
        valid_count += 1
        item = {
            "index": int(idx),
            "duration": round(dur, 2),
            "text": str(s.get("text", "")),
        }
        if dur < SHORT_SENTENCE_SEC:
            too_short.append(item)
        elif dur > LONG_SENTENCE_SEC:
            too_long.append(item)

    final_total = round(raw_total / spd, 1)
    warnings: list[str] = []
    if too_short:
        ids = ", ".join(f"#{x['index']}({x['duration']}s)" for x in too_short[:6])
        suffix = f" 等共 {len(too_short)} 句" if len(too_short) > 6 else ""
        warnings.append(f"存在过短句子（<{SHORT_SENTENCE_SEC}s，可能偏碎或含残音）：{ids}{suffix}")
    if too_long:
        ids = ", ".join(f"#{x['index']}({x['duration']}s)" for x in too_long[:6])
        suffix = f" 等共 {len(too_long)} 句" if len(too_long) > 6 else ""
        warnings.append(f"存在过长句子（>{LONG_SENTENCE_SEC}s，建议确认是否有拖沓/停顿）：{ids}{suffix}")

    return {
        "selected_count": valid_count,
        "raw_duration": round(raw_total, 1),
        "final_duration": final_total,
        "speed": spd,
        "too_short": too_short,
        "too_long": too_long,
        "warnings": warnings,
    }


def _build_atempo_chain(speed: float) -> str:
    """Build valid FFmpeg atempo filter chain for any positive speed factor."""
    spd = float(speed)
    if abs(spd - 1.0) < 1e-4:
        return "anull"
    filters: list[str] = []
    while spd > 2.0:
        filters.append("atempo=2.0")
        spd /= 2.0
    while spd < 0.5:
        filters.append("atempo=0.5")
        spd /= 0.5
    filters.append(f"atempo={spd:.6f}")
    return ",".join(filters)


def _normalize_segments(
    segments: list[Any],
    media_duration: Optional[float] = None,
    merge_gap_sec: float = 0.45,
    pad_start_sec: float = 0.06,
    pad_end_sec: float = 0.12,
    forbidden_gaps: Optional[list[tuple[float, float]]] = None,
) -> list[tuple[float, float]]:
    """Normalize [(start, end)] or [{"start": ..., "end": ...}], preserve natural
    short breath pauses (<=0.45s) between consecutive sentences, and add subtle
    safe speech padding (60ms lead-in, 120ms tail) so jump cuts never clip syllables.

    When forbidden_gaps (explicitly cut intra-sentence fillers/repeats) are provided,
    never merges across them and clamps padding so cut audio never bleeds back in.
    """
    raw: list[tuple[float, float]] = []
    for seg in segments:
        if isinstance(seg, dict):
            s, e = float(seg["start"]), float(seg["end"])
        else:
            s, e = float(seg[0]), float(seg[1])
        s = max(0.0, s)
        if media_duration is not None and media_duration > 0:
            e = min(media_duration, e)
        if e - s > 0.04:
            raw.append((s, e))

    if not raw:
        return []

    fgaps = [(float(gs), float(ge)) for gs, ge in (forbidden_gaps or []) if ge > gs]

    def _crosses_forbidden(prev_e: float, cur_s: float) -> bool:
        for gs, ge in fgaps:
            # Forbidden cut sits between prev_e and cur_s
            if gs >= prev_e - 0.03 and ge <= cur_s + 0.03:
                return True
            if gs < cur_s and ge > prev_e:
                return True
        return False

    # Step 1: Merge consecutive sentences separated by tiny natural breath pauses
    merged: list[tuple[float, float]] = [raw[0]]
    for s, e in raw[1:]:
        prev_s, prev_e = merged[-1]
        if (
            prev_s <= s <= prev_e + merge_gap_sec
            and e >= prev_e
            and not _crosses_forbidden(prev_e, s)
        ):
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    # Step 2: Apply subtle safe boundary padding without overlapping adjacent blocks or forbidden cuts
    padded: list[tuple[float, float]] = []
    for i, (s, e) in enumerate(merged):
        ps = max(0.0, s - pad_start_sec)
        pe = e + pad_end_sec
        if media_duration is not None and media_duration > 0:
            pe = min(media_duration, pe)

        # Clamp padding against any explicitly deleted intra-sentence interval
        for gs, ge in fgaps:
            if ge <= s + 0.02 and ps < ge:
                ps = min(s, ge)
            if gs >= e - 0.02 and pe > gs:
                pe = max(e, gs)

        # Prevent overlap with previous block if chronologically adjacent
        if i > 0:
            prev_s, prev_e = padded[-1]
            if prev_s < s and ps < prev_e:
                mid = (prev_e + s) / 2.0
                padded[-1] = (prev_s, min(prev_e, mid))
                ps = max(ps, mid)

        if pe - ps > 0.04:
            padded.append((round(ps, 3), round(pe, 3)))

    return padded


def _probe_video_fps(video_path: str | Path) -> Optional[str]:
    """Probe average/nominal frame rate string (e.g. '30/1') for consistent chunk encoding."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        return None
    rate = proc.stdout.strip()
    if "/" in rate:
        num_s, den_s = rate.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0 and 1.0 <= (num / den) <= 120.0:
                return rate
        except ValueError:
            return None
    return None


def _probe_video_dimensions(video_path: str | Path) -> Optional[tuple[int, int]]:
    """Probe source video (width, height) for lossless-aspect jump-cut center zoom."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    if "x" not in raw:
        return None
    try:
        w_s, h_s = raw.split("x", 1)
        w, h = int(w_s), int(h_s)
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        return None
    return None


def detect_silences_in_range(
    video_path: str | Path,
    start: float,
    end: float,
    noise_db: float = DEFAULT_SILENCE_DB,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
) -> list[tuple[float, float]]:
    """Detect internal dead silences within [start, end] using FFmpeg silencedetect.

    Returns absolute timeline intervals [(sil_start, sil_end), ...].
    """
    dur = end - start
    if dur < min_silence_sec + 0.5:
        return []

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_sec:.2f}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        return []

    silences: list[tuple[float, float]] = []
    cur_start: Optional[float] = None
    for line in proc.stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and cur_start is not None:
            rel_end = float(m_end.group(1))
            abs_s = start + cur_start
            abs_e = min(end, start + rel_end)
            if abs_e - abs_s >= min_silence_sec:
                silences.append((round(abs_s, 3), round(abs_e, 3)))
            cur_start = None
    return silences


def tighten_internal_silences(
    video_path: str | Path,
    blocks: list[tuple[float, float]],
    noise_db: float = DEFAULT_SILENCE_DB,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    keep_breath_sec: float = DEFAULT_KEEP_BREATH_SEC,
) -> tuple[list[tuple[float, float]], float]:
    """Trim overly long internal pauses (>min_silence_sec) down to crisp keep_breath_sec
    natural breaths without clipping speech edges.

    Returns (tightened_segments, total_silence_saved_sec).
    """
    half_breath = max(0.04, keep_breath_sec / 2.0)
    min_piece_sec = 0.25
    edge_guard_sec = 0.15

    result: list[tuple[float, float]] = []
    saved_total = 0.0

    for blk_s, blk_e in blocks:
        silences = detect_silences_in_range(
            video_path,
            blk_s,
            blk_e,
            noise_db=noise_db,
            min_silence_sec=min_silence_sec,
        )
        if not silences:
            result.append((blk_s, blk_e))
            continue

        cuts: list[tuple[float, float]] = []
        for sil_s, sil_e in silences:
            # Never cut too close to block start/end
            if sil_s < blk_s + edge_guard_sec or sil_e > blk_e - edge_guard_sec:
                continue
            cut_s = sil_s + half_breath
            cut_e = sil_e - half_breath
            if cut_e - cut_s >= 0.12:
                cuts.append((round(cut_s, 3), round(cut_e, 3)))

        if not cuts:
            result.append((blk_s, blk_e))
            continue

        sub_pieces: list[tuple[float, float]] = []
        cursor = blk_s
        for cut_s, cut_e in cuts:
            if cut_s - cursor >= min_piece_sec and blk_e - cut_e >= min_piece_sec:
                sub_pieces.append((round(cursor, 3), round(cut_s, 3)))
                saved_total += cut_e - cut_s
                cursor = cut_e
        if blk_e - cursor >= 0.05:
            sub_pieces.append((round(cursor, 3), round(blk_e, 3)))

        result.extend(sub_pieces if sub_pieces else [(blk_s, blk_e)])

    return result, round(saved_total, 2)


def assign_jump_cut_zooms(
    segments: list[tuple[float, float]],
    speed: float = 1.1,
    zoom_factor: float = DEFAULT_ZOOM_FACTOR,
    min_gap_for_zoom: float = 1.5,
    min_hold_sec: float = 3.0,
) -> list[float]:
    """Assign calm, restrained 1.00 <-> zoom_factor alternation on major jump cuts.

    Only toggles zoom when the skipped source gap >= min_gap_for_zoom (or jumps
    non-chronologically, e.g. hook -> body) AND the current framing has held for
    at least min_hold_sec of output time, preventing frantic ping-ponging.
    """
    if not segments:
        return []
    zooms: list[float] = [1.0]
    cur_zoom = 1.0
    hold_dur = (segments[0][1] - segments[0][0]) / max(0.5, speed)

    for prev_seg, cur_seg in zip(segments, segments[1:]):
        gap = cur_seg[0] - prev_seg[1]
        is_major_jump = (gap >= min_gap_for_zoom) or (gap < -0.1)
        if is_major_jump and hold_dur >= min_hold_sec:
            cur_zoom = zoom_factor if abs(cur_zoom - 1.0) < 1e-3 else 1.0
            hold_dur = 0.0
        zooms.append(cur_zoom)
        hold_dur += (cur_seg[1] - cur_seg[0]) / max(0.5, speed)

    return zooms


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _split_subtitle_lines(text: str, max_chars: int = 18) -> list[str]:
    """Split a spoken sentence into clean short-video subtitle cues (<=max_chars)."""
    cleaned = text.strip()
    if not cleaned:
        return []

    # Split primarily on Chinese/ASCII punctuation while preserving semantic clauses
    raw_clauses = [
        c.strip("，,。！？!?;；、 ")
        for c in re.split(r"[，,。！？!?;；]+", cleaned)
        if c.strip("，,。！？!?;；、 ")
    ]
    if not raw_clauses:
        return [cleaned]

    cues: list[str] = []
    for clause in raw_clauses:
        if len(clause) <= max_chars:
            # Merge very short adjacent clauses when combined length fits cleanly
            if cues and len(cues[-1]) + len(clause) + 1 <= max_chars and len(clause) <= 6:
                cues[-1] = f"{cues[-1]} {clause}"
            else:
                cues.append(clause)
        else:
            # Split long unpunctuated clause evenly
            n_parts = max(2, (len(clause) + max_chars - 1) // max_chars)
            part_len = (len(clause) + n_parts - 1) // n_parts
            for i in range(0, len(clause), part_len):
                piece = clause[i : i + part_len].strip()
                if piece:
                    cues.append(piece)
    return cues


def _load_cjk_font(size: int, bold: bool = True) -> Any:
    """Load crisp macOS CJK font for typewriter transition cards with safe fallback."""
    candidates: list[tuple[str, int]] = (
        [
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),  # W6 SemiBold
            ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
            ("/System/Library/Fonts/PingFang.ttc", 0),
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
        ]
        if bold
        else [
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),  # W3 Light/Regular
            ("/System/Library/Fonts/STHeiti Light.ttc", 0),
            ("/System/Library/Fonts/PingFang.ttc", 0),
        ]
    )
    for path_str, idx in candidates:
        if Path(path_str).exists():
            try:
                return ImageFont.truetype(path_str, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path_str, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


def _wrap_transition_title(title: str, max_chars_per_line: int) -> list[str]:
    """Wrap transition title neatly into 1-2 balanced lines without splitting Chinese words."""
    txt = title.strip()
    if not txt:
        return [""]
    if len(txt) <= max_chars_per_line:
        return [txt]

    # Prefer natural punctuation boundaries near midpoint
    mid = len(txt) // 2
    for offset in range(0, min(5, mid)):
        for cand in (mid - offset, mid + offset):
            if 2 <= cand < len(txt) - 1 and txt[cand - 1] in " ·、，：:/|-":
                return [txt[:cand].strip(), txt[cand:].strip()]

    # Use jieba word segmentation (installed with FunASR) to avoid splitting 2-char Chinese words
    try:
        import jieba  # type: ignore

        words = [w for w in jieba.lcut(txt) if w]
        if len(words) >= 2:
            best_idx = 1
            best_diff = 10**9
            acc = 0
            for i in range(1, len(words)):
                acc += len(words[i - 1])
                left_len = acc
                right_len = len(txt) - acc
                if left_len <= max_chars_per_line and right_len <= max_chars_per_line:
                    diff = abs(left_len - right_len)
                    if diff < best_diff:
                        best_diff = diff
                        best_idx = i
            left = "".join(words[:best_idx]).strip()
            right = "".join(words[best_idx:]).strip()
            if left and right:
                return [left, right]
    except Exception:
        pass

    return [txt[:mid].strip(), txt[mid:].strip()]


def _synthesize_typewriter_wav(
    out_wav: Path,
    duration_sec: float,
    char_reveal_times: list[float],
    with_sound: bool = True,
    sample_rate: int = 48000,
) -> Path:
    """Generate a restrained, cinema-grade tactile keyclick WAV synced to char reveals."""
    total_samples = max(1, int(round(duration_sec * sample_rate)))
    mono = np.zeros(total_samples, dtype=np.float32)

    if with_sound and char_reveal_times:
        rng = np.random.default_rng(seed=42)
        click_len = int(0.018 * sample_rate)  # 18ms crisp mechanical click
        t = np.linspace(0.0, 0.018, click_len, endpoint=False, dtype=np.float32)
        # Fast exponential envelope + muted woody resonance (~1.6kHz + subtle transient)
        env = np.exp(-t * 280.0).astype(np.float32)
        base_click = (
            0.55 * np.sin(2.0 * math.pi * 1650.0 * t)
            + 0.25 * np.sin(2.0 * math.pi * 3200.0 * t)
            + 0.20 * rng.standard_normal(click_len).astype(np.float32)
        ) * env * 0.14  # Restrained volume (~ -20 dBFS)

        for idx, t_sec in enumerate(char_reveal_times):
            start_samp = int(round(t_sec * sample_rate))
            if 0 <= start_samp < total_samples:
                end_samp = min(total_samples, start_samp + click_len)
                # Slight organic velocity variation per keystroke
                gain = 0.85 + 0.25 * ((idx * 37) % 10) / 10.0
                mono[start_samp:end_samp] += base_click[: end_samp - start_samp] * gain

    mono = np.clip(mono, -0.95, 0.95)
    pcm16 = (mono * 32767.0).astype(np.int16)
    stereo = np.repeat(pcm16[:, None], 2, axis=1).reshape(-1)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())
    return out_wav


def render_typewriter_transition_clip(
    title: str,
    out_mp4: str | Path,
    width: int = 1080,
    height: int = 1920,
    fps: float = 25.0,
    duration: float = 2.0,
    tag: str = "",
    with_sound: bool = True,
    preferred_encoder: str = "h264_videotoolbox",
    target_fps_str: Optional[str] = None,
) -> tuple[Path, str]:
    """Render a restrained cinema black-screen + typewriter subtitle transition MP4 clip.

    Matches exact target width/height/fps/timescale/audio format so it splices cleanly
    into both FFmpeg concat pipelines and Jianying Pro non-destructive drafts.
    """
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.8, min(6.0, float(duration)))
    fps_val = max(15.0, min(60.0, float(fps)))
    total_frames = max(1, int(round(dur * fps_val)))

    is_portrait = height > width
    max_chars_line = 10 if is_portrait else 16
    lines = _wrap_transition_title(title, max_chars_per_line=max_chars_line)
    flat_text = "\n".join(lines)
    visible_chars = [ch for ch in flat_text if ch != "\n"]
    n_chars = max(1, len(visible_chars))

    # Timing: subtle 0.15s lead-in -> char-by-char reveal -> hold -> 0.22s fade-out
    lead_in = 0.15
    fade_out = 0.22
    typing_budget = max(0.40, min(dur - lead_in - fade_out - 0.35, n_chars * 0.085))
    char_step = typing_budget / max(1, n_chars)
    char_reveal_times = [lead_in + i * char_step for i in range(n_chars)]

    title_font_size = max(28, int(round((width * 0.062) if is_portrait else (height * 0.060))))
    tag_font_size = max(16, int(round(title_font_size * 0.42)))
    title_font = _load_cjk_font(title_font_size, bold=True)
    tag_font = _load_cjk_font(tag_font_size, bold=False)

    bg_rgb = (11, 11, 13)
    text_rgb = (245, 240, 232)    # Warm ivory
    tag_rgb = (152, 144, 133)     # Muted warm gray
    cursor_rgb = (232, 106, 74)   # Restrained coral accent
    line_rgb = (68, 64, 60)

    # Pre-measure full layout so characters type cleanly in fixed positions without jitter
    measure_img = Image.new("RGB", (width, height), bg_rgb)
    mdraw = ImageDraw.Draw(measure_img)
    line_heights: list[int] = []
    line_widths: list[int] = []
    for ln in lines:
        bbox = mdraw.textbbox((0, 0), ln or "国", font=title_font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])

    line_gap = int(title_font_size * 0.42)
    block_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)
    center_y = height // 2
    start_y = center_y - block_h // 2 + (int(tag_font_size * 0.8) if tag else 0)

    # Cache unique keyframe images by (revealed_count, cursor_on, fade_bucket) for speed
    frame_cache: dict[tuple[int, bool, int], bytes] = {}

    def _render_frame_bytes(revealed: int, cursor_on: bool, alpha: float) -> bytes:
        alpha_bucket = max(0, min(20, int(round(alpha * 20))))
        cache_key = (revealed, cursor_on, alpha_bucket)
        if cache_key in frame_cache:
            return frame_cache[cache_key]

        a = alpha_bucket / 20.0
        img = Image.new("RGB", (width, height), bg_rgb)
        draw = ImageDraw.Draw(img)

        def _blend(col: tuple[int, int, int]) -> tuple[int, int, int]:
            return (
                int(bg_rgb[0] + (col[0] - bg_rgb[0]) * a),
                int(bg_rgb[1] + (col[1] - bg_rgb[1]) * a),
                int(bg_rgb[2] + (col[2] - bg_rgb[2]) * a),
            )

        # Optional eyebrow tag (e.g. "PART 01") + hairline divider
        if tag:
            tag_str = tag.upper()
            tb = draw.textbbox((0, 0), tag_str, font=tag_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tag_y = start_y - th - int(title_font_size * 0.65)
            draw.text(((width - tw) // 2, tag_y), tag_str, font=tag_font, fill=_blend(tag_rgb))
            bar_w = max(36, int(width * 0.045))
            bar_y = tag_y + th + int(title_font_size * 0.24)
            draw.line(
                [((width - bar_w) // 2, bar_y), ((width + bar_w) // 2, bar_y)],
                fill=_blend(line_rgb),
                width=max(2, width // 540),
            )

        # Render typed lines up to `revealed` characters
        rem = revealed
        cur_y = start_y
        cursor_pos: Optional[tuple[int, int, int]] = None
        for ln, lw, lh in zip(lines, line_widths, line_heights):
            line_x = (width - lw) // 2
            if rem <= 0:
                if cursor_pos is None:
                    cursor_pos = (line_x, cur_y, lh)
            else:
                sub = ln[:rem]
                draw.text((line_x, cur_y), sub, font=title_font, fill=_blend(text_rgb))
                sub_b = draw.textbbox((0, 0), sub, font=title_font)
                sub_w = sub_b[2] - sub_b[0]
                cursor_pos = (line_x + sub_w + max(4, title_font_size // 12), cur_y, lh)
                rem -= len(sub)
            cur_y += lh + line_gap

        if cursor_on and cursor_pos is not None:
            cx, cy, ch = cursor_pos
            cw = max(4, title_font_size // 11)
            draw.rectangle(
                [cx, cy + int(ch * 0.06), cx + cw, cy + int(ch * 0.96)],
                fill=_blend(cursor_rgb),
            )

        raw_bytes = img.tobytes()
        frame_cache[cache_key] = raw_bytes
        return raw_bytes

    tmp_wav_dir = Path(tempfile.mkdtemp(prefix="slicer_trans_"))
    wav_path = tmp_wav_dir / "typewriter.wav"
    try:
        _synthesize_typewriter_wav(
            wav_path,
            duration_sec=dur,
            char_reveal_times=char_reveal_times,
            with_sound=with_sound,
        )

        # Pre-generate raw RGB frame sequence
        all_frames = bytearray()
        for f_idx in range(total_frames):
            t_sec = f_idx / fps_val
            if t_sec < lead_in:
                revealed = 0
            else:
                revealed = min(n_chars, int((t_sec - lead_in) / max(1e-4, char_step)) + 1)
            # Blink cursor at ~2.5Hz during hold, stay solid while actively typing
            is_typing = lead_in <= t_sec <= (lead_in + typing_budget)
            cursor_on = True if is_typing else (int((t_sec - lead_in) * 5.0) % 2 == 0)
            if t_sec > dur - fade_out:
                alpha = max(0.0, (dur - t_sec) / max(1e-4, fade_out))
            else:
                alpha = 1.0
            all_frames.extend(_render_frame_bytes(revealed, cursor_on, alpha))

        encoders_to_try = (
            ["h264_videotoolbox", "libx264"]
            if preferred_encoder == "h264_videotoolbox"
            else ["libx264"]
        )
        last_err = ""
        fps_arg = target_fps_str or f"{fps_val:.3f}"
        for encoder in encoders_to_try:
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                fps_arg,
                "-i",
                "pipe:0",
                "-i",
                str(wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
                "-r",
                fps_arg,
            ]
            if encoder == "h264_videotoolbox":
                cmd += ["-c:v", "h264_videotoolbox", "-b:v", "6000k"]
            else:
                cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "22"]
            cmd += [
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            proc = subprocess.run(
                cmd,
                input=bytes(all_frames),
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                return out_path, encoder
            last_err = proc.stderr.decode("utf-8", errors="ignore")[-800:]
        raise RuntimeError(f"渲染黑屏打字机转场失败:\n{last_err}")
    finally:
        shutil.rmtree(tmp_wav_dir, ignore_errors=True)


def plan_timeline_with_transitions(
    video_path: str | Path,
    segments: list[Any],
    speed: float = 1.1,
    merge_gap_sec: float = 0.45,
    pad_start_sec: float = 0.06,
    pad_end_sec: float = 0.12,
    forbidden_gaps: Optional[list[tuple[float, float]]] = None,
    tighten_silence: bool = True,
    silence_db: float = DEFAULT_SILENCE_DB,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    keep_breath_sec: float = DEFAULT_KEEP_BREATH_SEC,
    enable_jump_cut_zoom: bool = True,
    zoom_factor: float = DEFAULT_ZOOM_FACTOR,
    script_items: Optional[list[dict[str, Any]]] = None,
    transitions: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Build unified ordered timeline items mixing speech clips and chapter transitions.

    Ensures speech blocks NEVER merge across a transition boundary and computes exact
    output timeline timestamps for every item so FFmpeg MP4, Jianying Pro drafts,
    FCPXML, and .srt subtitles stay 100% synchronized.
    """
    vpath = Path(video_path)
    media_dur = get_media_duration(vpath)

    # Index enabled transitions by target sentence index (before_index)
    active_tr_map: dict[int, dict[str, Any]] = {}
    for tr in transitions or []:
        if not tr.get("enabled", True):
            continue
        title = str(tr.get("title") or "").strip()
        if not title:
            continue
        try:
            b_idx = int(tr["before_index"])
        except (KeyError, TypeError, ValueError):
            continue
        active_tr_map[b_idx] = {
            "before_index": b_idx,
            "tag": str(tr.get("tag") or "").strip(),
            "title": title,
            "duration": max(0.8, min(6.0, float(tr.get("duration", 2.0)))),
            "with_sound": bool(tr.get("with_sound", True)),
        }

    # Group raw segments into chapter buckets split at active_tr_map boundaries.
    # Each raw segment may optionally carry {"start": s, "end": e, "sent_index": idx}.
    buckets: list[dict[str, Any]] = [{"transition": None, "raw_segs": []}]
    seen_tr_indices: set[int] = set()

    # If caller passed plain (s, e) tuples + script_items, infer sent_index per segment
    sent_bounds: list[tuple[int, float, float]] = []
    for item in script_items or []:
        if "index" in item:
            sent_bounds.append((int(item["index"]), float(item["start"]), float(item["end"])))

    def _infer_sent_index(seg_obj: Any) -> Optional[int]:
        if isinstance(seg_obj, dict) and seg_obj.get("sent_index") is not None:
            return int(seg_obj["sent_index"])
        s_val = float(seg_obj["start"]) if isinstance(seg_obj, dict) else float(seg_obj[0])
        e_val = float(seg_obj["end"]) if isinstance(seg_obj, dict) else float(seg_obj[1])
        mid = (s_val + e_val) / 2.0
        for idx, st, ed in sent_bounds:
            if st - 0.05 <= mid <= ed + 0.05:
                return idx
        return None

    for seg in segments:
        s_idx = _infer_sent_index(seg)
        if s_idx is not None and s_idx in active_tr_map and s_idx not in seen_tr_indices:
            seen_tr_indices.add(s_idx)
            if buckets[-1]["raw_segs"]:
                buckets.append({"transition": active_tr_map[s_idx], "raw_segs": []})
            else:
                buckets[-1]["transition"] = active_tr_map[s_idx]
        buckets[-1]["raw_segs"].append(seg)

    # Normalize & tighten silences strictly INSIDE each chapter bucket
    timeline_items: list[dict[str, Any]] = []
    all_speech_segs: list[tuple[float, float]] = []
    total_silence_saved = 0.0

    for bucket in buckets:
        norm_segs = _normalize_segments(
            bucket["raw_segs"],
            media_duration=media_dur,
            merge_gap_sec=merge_gap_sec,
            pad_start_sec=pad_start_sec,
            pad_end_sec=pad_end_sec,
            forbidden_gaps=forbidden_gaps,
        )
        if not norm_segs:
            continue
        if tighten_silence:
            norm_segs, saved = tighten_internal_silences(
                vpath,
                norm_segs,
                noise_db=silence_db,
                min_silence_sec=min_silence_sec,
                keep_breath_sec=keep_breath_sec,
            )
            total_silence_saved += saved

        if bucket["transition"] is not None:
            timeline_items.append({"kind": "transition", **bucket["transition"]})

        for s, e in norm_segs:
            all_speech_segs.append((s, e))
            timeline_items.append({"kind": "speech", "src_start": s, "src_end": e})

    zooms = (
        assign_jump_cut_zooms(all_speech_segs, speed=speed, zoom_factor=zoom_factor)
        if enable_jump_cut_zoom
        else [1.0] * len(all_speech_segs)
    )
    zoom_cut_count = sum(1 for a, b in zip(zooms, zooms[1:]) if abs(a - b) > 1e-3)

    # Attach zoom & exact output timeline coordinates [out_start, out_end] to every item
    spd = max(0.5, float(speed))
    speech_i = 0
    out_cursor = 0.0
    transition_count = 0
    for item in timeline_items:
        if item["kind"] == "speech":
            item["zoom"] = zooms[speech_i]
            speech_i += 1
            out_dur = max(0.0, (item["src_end"] - item["src_start"]) / spd)
        else:
            transition_count += 1
            out_dur = float(item["duration"])
        item["out_start"] = out_cursor
        item["out_end"] = out_cursor + out_dur
        out_cursor += out_dur

    return {
        "items": timeline_items,
        "speech_segments": all_speech_segs,
        "total_duration": out_cursor,
        "silence_saved_sec": round(total_silence_saved, 2),
        "zoom_cut_count": zoom_cut_count,
        "transition_count": transition_count,
        "media_duration": media_dur,
    }


def export_synced_srt(
    script_items: list[dict[str, Any]],
    rendered_segments: list[tuple[float, float]],
    speed: float,
    out_srt: str | Path,
    timeline_items: Optional[list[dict[str, Any]]] = None,
) -> Path:
    """Export an accurately time-synced .srt subtitle file matching the final rendered MP4
    (accounting for breath padding, internal silence tightening, chapter transitions, and speed).
    """
    spd = max(0.5, float(speed))
    # Build exact output timeline spans for each rendered speech segment
    timeline: list[dict[str, float]] = []
    if timeline_items is not None:
        for it in timeline_items:
            if it.get("kind") == "speech":
                timeline.append(
                    {
                        "src_s": float(it["src_start"]),
                        "src_e": float(it["src_end"]),
                        "out_s": float(it["out_start"]),
                        "out_e": float(it["out_end"]),
                    }
                )
    else:
        out_cursor = 0.0
        for src_s, src_e in rendered_segments:
            out_dur = max(0.0, (src_e - src_s) / spd)
            timeline.append(
                {
                    "src_s": src_s,
                    "src_e": src_e,
                    "out_s": out_cursor,
                    "out_e": out_cursor + out_dur,
                }
            )
            out_cursor += out_dur

    cues: list[tuple[float, float, str]] = []
    search_start = 0

    for item in script_items:
        s_start = float(item["start"])
        s_end = float(item["end"])
        text = str(item.get("text", "")).strip()
        if not text or s_end <= s_start:
            continue

        # Find all rendered sub-segments corresponding to this sentence in playback order
        matched_spans: list[tuple[float, float]] = []
        first_match_idx: Optional[int] = None
        for idx in range(search_start, len(timeline)):
            seg = timeline[idx]
            ov_s = max(s_start, seg["src_s"])
            ov_e = min(s_end, seg["src_e"])
            if ov_e - ov_s > 0.03:
                if first_match_idx is None:
                    first_match_idx = idx
                o_s = seg["out_s"] + (ov_s - seg["src_s"]) / spd
                o_e = seg["out_s"] + (ov_e - seg["src_s"]) / spd
                matched_spans.append((o_s, o_e))
            elif first_match_idx is not None:
                # Stop once we've moved past this sentence's contiguous rendered window
                break

        if not matched_spans:
            # Fallback search from beginning in case hook/body ordering shifted
            for idx, seg in enumerate(timeline):
                ov_s = max(s_start, seg["src_s"])
                ov_e = min(s_end, seg["src_e"])
                if ov_e - ov_s > 0.03:
                    o_s = seg["out_s"] + (ov_s - seg["src_s"]) / spd
                    o_e = seg["out_s"] + (ov_e - seg["src_s"]) / spd
                    matched_spans.append((o_s, o_e))
        elif first_match_idx is not None:
            search_start = first_match_idx

        if not matched_spans:
            continue

        total_out_s = matched_spans[0][0]
        total_out_e = matched_spans[-1][1]
        if total_out_e - total_out_s < 0.12:
            continue

        lines = _split_subtitle_lines(text, max_chars=18)
        if not lines:
            continue
        total_chars = max(1, sum(len(ln) for ln in lines))
        t_cur = total_out_s
        total_span = total_out_e - total_out_s
        for ln in lines:
            ln_dur = total_span * (len(ln) / total_chars)
            cues.append((t_cur, t_cur + ln_dur, ln))
            t_cur += ln_dur

    # Enforce monotonic non-overlapping cues
    srt_blocks: list[str] = []
    prev_end = 0.0
    for idx, (st, ed, txt) in enumerate(cues, start=1):
        st = max(prev_end, st)
        ed = max(st + 0.15, ed)
        prev_end = ed
        srt_blocks.append(
            f"{idx}\n{_format_srt_time(st)} --> {_format_srt_time(ed)}\n{txt}\n"
        )

    out_path = Path(out_srt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(srt_blocks), encoding="utf-8")
    return out_path


def _build_filter_complex(
    segments: list[tuple[float, float]],
    speed: float,
    zooms: Optional[list[float]] = None,
    video_dims: Optional[tuple[int, int]] = None,
) -> str:
    """Build exact trim/atrim + setpts/asetpts + optional jump-cut zoom + speed + micro-fade + concat graph."""
    lines: list[str] = []
    concat_inputs: list[str] = []
    atempo = _build_atempo_chain(speed)
    spd = float(speed)
    fade_sec = 0.015

    for i, (s, e) in enumerate(segments):
        seg_dur_after = max(0.05, (e - s) / spd)
        if seg_dur_after >= 0.08:
            fade_out_st = max(0.0, seg_dur_after - fade_sec)
            fade_chain = f",afade=t=in:st=0:d={fade_sec:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_sec:.3f}"
        else:
            fade_chain = ""

        z = zooms[i] if (zooms and i < len(zooms)) else 1.0
        if video_dims and z > 1.005:
            w, h = video_dims
            zoom_chain = (
                f",crop=iw/{z:.4f}:ih/{z:.4f}:(iw-iw/{z:.4f})/2:(ih-ih/{z:.4f})/2,"
                f"scale={w}:{h}:flags=lanczos,setsar=1"
            )
        else:
            zoom_chain = ",setsar=1"

        if abs(spd - 1.0) < 1e-4:
            v_expr = f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS{zoom_chain}[v{i}]"
            a_expr = f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS{fade_chain}[a{i}]"
        else:
            v_expr = f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=(PTS-STARTPTS)/{spd:.6f}{zoom_chain}[v{i}]"
            a_expr = (
                f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
                f"{atempo}{fade_chain}[a{i}]"
            )
        lines.append(v_expr)
        lines.append(a_expr)
        concat_inputs.append(f"[v{i}][a{i}]")

    n = len(segments)
    lines.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[outv][outa]")
    return ";\n".join(lines)


def _render_single_pass(
    video_path: Path,
    segments: list[tuple[float, float]],
    out_mp4: Path,
    speed: float,
    preferred_encoder: str = "h264_videotoolbox",
    target_fps: Optional[str] = None,
    zooms: Optional[list[float]] = None,
    video_dims: Optional[tuple[int, int]] = None,
) -> str:
    """Render up to MAX_SEGMENTS_PER_PASS segments in one FFmpeg invocation.

    Tries h264_videotoolbox (6000k) first, automatically falling back to
    libx264 (-preset fast -crf 22) if VideoToolbox fails.
    Returns the actual video encoder name used.
    """
    filter_graph = _build_filter_complex(
        segments, speed, zooms=zooms, video_dims=video_dims
    )
    encoders_to_try = (
        ["h264_videotoolbox", "libx264"]
        if preferred_encoder == "h264_videotoolbox"
        else ["libx264"]
    )

    last_err = ""
    for encoder in encoders_to_try:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-filter_complex",
            filter_graph,
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
        ]
        if target_fps:
            cmd += ["-r", target_fps]

        if encoder == "h264_videotoolbox":
            cmd += ["-c:v", "h264_videotoolbox", "-b:v", "6000k"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "22"]

        cmd += [
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]

        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            return encoder
        last_err = proc.stderr[-1200:]

    raise RuntimeError(f"FFmpeg 渲染失败（已尝试 {', '.join(encoders_to_try)}）:\n{last_err}")


def verify_output_video(
    out_mp4: str | Path,
    expected_duration: float,
    tolerance_sec: float = VERIFY_TOLERANCE_SEC,
) -> dict[str, Any]:
    """Verify rendered MP4 via ffprobe: file existence, audio/video streams, and duration accuracy."""
    path = Path(out_mp4)
    if not path.exists() or path.stat().st_size == 0:
        return {
            "ok": False,
            "out_mp4": str(path.resolve()),
            "file_size_mb": 0.0,
            "has_video": False,
            "has_audio": False,
            "actual_duration": 0.0,
            "expected_duration": round(expected_duration, 2),
            "diff_sec": round(expected_duration, 2),
            "duration_ok": False,
            "warnings": ["输出视频文件不存在或大小为 0。"],
        }

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 校验成品失败: {proc.stderr.strip()}")

    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    actual_dur = float(info.get("format", {}).get("duration", 0.0))
    diff_sec = abs(actual_dur - expected_duration)
    duration_ok = diff_sec <= tolerance_sec

    warnings: list[str] = []
    if not has_video:
        warnings.append("校验失败：成品缺少视频流。")
    if not has_audio:
        warnings.append("校验失败：成品缺少音频流。")
    if not duration_ok:
        warnings.append(
            f"时长误差超限：实际 {actual_dur:.2f}s，预期 {expected_duration:.2f}s（误差 {diff_sec:.2f}s > ±{tolerance_sec:.1f}s）。"
        )

    return {
        "ok": bool(has_video and has_audio and duration_ok),
        "out_mp4": str(path.resolve()),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "has_video": has_video,
        "has_audio": has_audio,
        "actual_duration": round(actual_dur, 2),
        "expected_duration": round(expected_duration, 2),
        "diff_sec": round(diff_sec, 2),
        "duration_ok": duration_ok,
        "warnings": warnings,
    }


def assemble_video(
    video_path: str | Path,
    segments: list[Any],
    out_mp4: str | Path,
    speed: float = 1.1,
    max_segments_per_pass: int = MAX_SEGMENTS_PER_PASS,
    merge_gap_sec: float = 0.45,
    pad_start_sec: float = 0.06,
    pad_end_sec: float = 0.12,
    forbidden_gaps: Optional[list[tuple[float, float]]] = None,
    tighten_silence: bool = True,
    silence_db: float = DEFAULT_SILENCE_DB,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    keep_breath_sec: float = DEFAULT_KEEP_BREATH_SEC,
    enable_jump_cut_zoom: bool = True,
    zoom_factor: float = DEFAULT_ZOOM_FACTOR,
    script_items: Optional[list[dict[str, Any]]] = None,
    transitions: Optional[list[dict[str, Any]]] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Any]:
    """Assemble selected video segments with exact trim/speed/concat, optional internal
    silence tightening, calm 100%<->108% jump-cut micro-zoom, black-screen typewriter
    chapter transitions, synced SRT subtitle export, and ffprobe verification.

    Automatically splits into temporary sub-renders + lossless concat demuxer merge
    when segment count exceeds max_segments_per_pass (default 40) or when transitions are inserted.
    """
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"源视频不存在: {vpath}")

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def report(msg: str, pct: float) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    report("正在规划时间轴、静音收紧与章节转场...", 0.12)
    plan = plan_timeline_with_transitions(
        video_path=vpath,
        segments=segments,
        speed=speed,
        merge_gap_sec=merge_gap_sec,
        pad_start_sec=pad_start_sec,
        pad_end_sec=pad_end_sec,
        forbidden_gaps=forbidden_gaps,
        tighten_silence=tighten_silence,
        silence_db=silence_db,
        min_silence_sec=min_silence_sec,
        keep_breath_sec=keep_breath_sec,
        enable_jump_cut_zoom=enable_jump_cut_zoom,
        zoom_factor=zoom_factor,
        script_items=script_items,
        transitions=transitions,
    )
    timeline_items = plan["items"]
    clean_segs = plan["speech_segments"]
    if not clean_segs:
        raise ValueError("没有可拼接的有效视频片段，请至少勾选 1 个句子。")

    expected_duration = plan["total_duration"]
    silence_saved_sec = plan["silence_saved_sec"]
    zoom_cut_count = plan["zoom_cut_count"]
    transition_count = plan["transition_count"]

    target_fps = _probe_video_fps(vpath)
    video_dims = _probe_video_dimensions(vpath) or (1080, 1920)
    fps_val = 30.0
    if target_fps and "/" in target_fps:
        n_s, d_s = target_fps.split("/", 1)
        try:
            fps_val = float(n_s) / float(d_s)
        except Exception:
            fps_val = 30.0

    # Fast single-pass path when no transitions and <= max_segments_per_pass
    if transition_count == 0 and len(clean_segs) <= max_segments_per_pass:
        zooms = [it["zoom"] for it in timeline_items if it["kind"] == "speech"]
        report(f"正在精确裁帧变速渲染（共 {len(clean_segs)} 段，倍速 {speed}×）...", 0.35)
        encoder_used = _render_single_pass(
            video_path=vpath,
            segments=clean_segs,
            out_mp4=out_path,
            speed=speed,
            preferred_encoder="h264_videotoolbox",
            target_fps=target_fps,
            zooms=zooms,
            video_dims=video_dims if enable_jump_cut_zoom else None,
        )
        batched = False
        batch_count = 1
    else:
        # Group consecutive speech items into batches (<=max_segments_per_pass) interleaved with transitions
        render_units: list[dict[str, Any]] = []
        for it in timeline_items:
            if it["kind"] == "transition":
                render_units.append({"kind": "transition", "item": it})
            else:
                if (
                    render_units
                    and render_units[-1]["kind"] == "speech_batch"
                    and len(render_units[-1]["segs"]) < max_segments_per_pass
                ):
                    render_units[-1]["segs"].append((it["src_start"], it["src_end"]))
                    render_units[-1]["zooms"].append(it["zoom"])
                else:
                    render_units.append(
                        {
                            "kind": "speech_batch",
                            "segs": [(it["src_start"], it["src_end"])],
                            "zooms": [it["zoom"]],
                        }
                    )

        batched = True
        batch_count = len(render_units)
        tmp_dir = Path(tempfile.mkdtemp(prefix="slicer_batches_", dir=str(out_path.parent)))
        encoder_used = "h264_videotoolbox"
        part_files: list[Path] = []
        try:
            for u_idx, unit in enumerate(render_units):
                pct = 0.20 + 0.62 * (u_idx / max(1, batch_count))
                part_mp4 = tmp_dir / f"part_{u_idx:03d}.mp4"
                if unit["kind"] == "transition":
                    tr = unit["item"]
                    report(f"正在渲染黑屏打字机转场：{tr['title']}...", pct)
                    _, used = render_typewriter_transition_clip(
                        title=tr["title"],
                        out_mp4=part_mp4,
                        width=video_dims[0],
                        height=video_dims[1],
                        fps=fps_val,
                        duration=tr["duration"],
                        tag=tr.get("tag", ""),
                        with_sound=tr.get("with_sound", True),
                        preferred_encoder=encoder_used,
                        target_fps_str=target_fps,
                    )
                else:
                    report(f"正在渲染正片片段 {u_idx + 1}/{batch_count}...", pct)
                    used = _render_single_pass(
                        video_path=vpath,
                        segments=unit["segs"],
                        out_mp4=part_mp4,
                        speed=speed,
                        preferred_encoder=encoder_used,
                        target_fps=target_fps,
                        zooms=unit["zooms"],
                        video_dims=video_dims if enable_jump_cut_zoom else None,
                    )
                # Lock encoder after first unit so concat demuxer -c copy stays 100% compatible
                encoder_used = used
                part_files.append(part_mp4)

            report("正在使用 FFmpeg concat demuxer 无损合并正片与转场...", 0.85)
            concat_list = tmp_dir / "concat_list.txt"
            list_lines = []
            for pf in part_files:
                escaped = str(pf.resolve()).replace("'", "'\\''")
                list_lines.append(f"file '{escaped}'")
            concat_list.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

            merge_cmd = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            proc = subprocess.run(
                merge_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"无损合并分段视频失败:\n{proc.stderr[-1000:]}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    srt_path_str = ""
    if script_items:
        report("正在同步导出精确对齐的 .srt 字幕文件...", 0.90)
        srt_file = export_synced_srt(
            script_items=script_items,
            rendered_segments=clean_segs,
            speed=speed,
            out_srt=out_path.with_suffix(".srt"),
            timeline_items=timeline_items,
        )
        srt_path_str = str(srt_file.resolve())

    report("正在使用 ffprobe 校验成品完整性与时长误差...", 0.95)
    verification = verify_output_video(out_path, expected_duration=expected_duration)
    verification["encoder_used"] = encoder_used
    verification["segment_count"] = len(clean_segs)
    verification["batched"] = batched
    verification["batch_count"] = batch_count
    verification["silence_saved_sec"] = silence_saved_sec
    verification["zoom_cut_count"] = zoom_cut_count
    verification["transition_count"] = transition_count
    verification["srt_path"] = srt_path_str
    report("渲染与校验完成！", 1.0)
    return verification
