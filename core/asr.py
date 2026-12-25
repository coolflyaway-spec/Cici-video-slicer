"""ASR module: audio extraction, long-audio chunking, FunASR transcription,
sentence splitting, minimal index generation, and run caching.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

LONG_AUDIO_THRESHOLD_SEC = 90 * 60  # 90 minutes
CHUNK_DURATION_SEC = 20 * 60        # 20 minutes per chunk for >90 min videos (low RAM + smooth progress)
SENTENCE_END_PUNCT = set("。！？；!?;…\n")
STRONG_END_TUPLE = ("。", "！", "？", "!", "?", "；", ";", "…")
SECONDARY_PUNCT = set("，,")
ALL_PUNCT_RE = re.compile(r"[\s，。！？；：、,.!?;:\-\"'‘’“”（）()【】\[\]《》<>·~`]+")

_ASR_MODEL: Any = None


def clean_path_input(raw_path: str) -> str:
    """Strip whitespace and accidental shell quotes from a pasted local path."""
    cleaned = raw_path.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return os.path.expanduser(cleaned)


def load_glossary(glossary_path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Load hotwords and post-ASR replacement rules from glossary.json."""
    path = Path(glossary_path)
    if not path.exists():
        return [], {}
    data = json.loads(path.read_text(encoding="utf-8"))
    hotwords = [str(w).strip() for w in data.get("hotwords", []) if str(w).strip()]
    replace_map = {
        str(k): str(v)
        for k, v in data.get("replace_map", {}).items()
        if str(k).strip()
    }
    return hotwords, replace_map


def apply_replace_map(text: str, replace_map: dict[str, str]) -> str:
    """Apply glossary post-corrections safely to mixed Chinese/English text."""
    if not text or not replace_map:
        return text
    result = text
    # Sort longer keys first to prevent partial shadowing
    for src in sorted(replace_map.keys(), key=len, reverse=True):
        dst = replace_map[src]
        if re.fullmatch(r"[A-Za-z0-9_ ]+", src):
            pattern = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(src)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            result = pattern.sub(dst, result)
        else:
            result = result.replace(src, dst)
    return result


def get_media_duration(media_path: str | Path) -> float:
    """Return media duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 获取时长失败: {proc.stderr.strip()}")
    try:
        return float(proc.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"无法解析媒体时长: {proc.stdout!r}") from exc


def extract_audio_16k_wav(video_path: str | Path, out_wav: str | Path) -> Path:
    """Extract 16kHz mono PCM WAV audio from a local video file."""
    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-err_detect",
        "ignore_err",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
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
        raise RuntimeError(f"FFmpeg 抽取音频失败:\n{proc.stderr[-1000:]}")
    return out_path


def split_audio_if_needed(
    wav_path: str | Path,
    chunks_dir: str | Path,
    threshold_sec: float = LONG_AUDIO_THRESHOLD_SEC,
    chunk_sec: float = CHUNK_DURATION_SEC,
) -> list[tuple[Path, float]]:
    """Split audio into chunks if duration exceeds threshold_sec (default 90 min).

    Returns a list of (chunk_wav_path, offset_seconds).
    """
    wav = Path(wav_path)
    total_duration = get_media_duration(wav)
    if total_duration <= threshold_sec:
        return [(wav, 0.0)]

    out_dir = Path(chunks_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[tuple[Path, float]] = []
    offset = 0.0
    idx = 0
    while offset < total_duration - 0.5:
        chunk_path = out_dir / f"chunk_{idx:03d}.wav"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{offset:.3f}",
            "-t",
            f"{chunk_sec:.3f}",
            "-i",
            str(wav),
            "-c",
            "copy",
            str(chunk_path),
        ]
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"音频分段失败 (chunk {idx}):\n{proc.stderr[-800:]}")
        actual_dur = get_media_duration(chunk_path)
        if actual_dur <= 0.05:
            break
        chunks.append((chunk_path, offset))
        offset += actual_dur
        idx += 1

    return chunks


def load_funasr_model() -> Any:
    """Lazy-load and cache the local FunASR Paraformer + VAD + Punctuation pipeline."""
    global _ASR_MODEL
    if _ASR_MODEL is not None:
        return _ASR_MODEL

    import torch

    # PyTorch 2.x oneDNN/MKLDNN on macOS arm64 throws 'could not create a primitive'
    # on long depthwise Conv1d layers inside FunASR (fsmn-vad / paraformer-zh).
    torch.backends.mkldnn.enabled = False

    from funasr import AutoModel  # Lazy import so UI/tests stay fast without GPU/torch init

    kwargs = {
        "model": "paraformer-zh",
        "vad_model": "fsmn-vad",
        "punc_model": "ct-punc",
        "device": "cpu",
        "disable_update": True,
    }
    try:
        _ASR_MODEL = AutoModel(**kwargs)
    except TypeError:
        kwargs.pop("disable_update", None)
        _ASR_MODEL = AutoModel(**kwargs)
    return _ASR_MODEL


def _tokenize_with_spans(text: str) -> list[tuple[str, bool]]:
    """Split text into [(piece, is_token)] where CJK chars & ASCII words are tokens,
    and punctuation/spaces are non-tokens.
    """
    pieces: list[tuple[str, bool]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isascii() and (ch.isalnum() or ch in ("'",)):
            j = i + 1
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] in ("'", ".", "%")):
                # Stop before trailing sentence period
                if text[j] == "." and (j + 1 >= n or not text[j + 1].isdigit()):
                    break
                j += 1
            pieces.append((text[i:j], True))
            i = j
        elif ALL_PUNCT_RE.fullmatch(ch):
            pieces.append((ch, False))
            i += 1
        else:
            # CJK or other spoken character
            pieces.append((ch, True))
            i += 1
    return pieces


def _split_piece_stream_to_sentences(
    text: str,
    timestamps_ms: list[list[float]],
    offset_sec: float = 0.0,
    fallback_start_sec: Optional[float] = None,
    fallback_end_sec: Optional[float] = None,
    max_comma_split_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Align punctuated text against FunASR token-level timestamps and split by punctuation."""
    text = text.strip()
    if not text:
        return []

    pieces = _tokenize_with_spans(text)
    token_indices = [idx for idx, (_, is_tok) in enumerate(pieces) if is_tok]

    # Map each token position to a timestamp pair [start_ms, end_ms]
    piece_ts: dict[int, tuple[float, float]] = {}
    if timestamps_ms and token_indices:
        ts_len = len(timestamps_ms)
        tok_len = len(token_indices)
        for pos, piece_idx in enumerate(token_indices):
            if tok_len == ts_len:
                ts_idx = pos
            elif tok_len == 1:
                ts_idx = 0
            else:
                ts_idx = min(ts_len - 1, round(pos * (ts_len - 1) / (tok_len - 1)))
            start_ms, end_ms = timestamps_ms[ts_idx][0], timestamps_ms[ts_idx][1]
            piece_ts[piece_idx] = (start_ms / 1000.0 + offset_sec, end_ms / 1000.0 + offset_sec)

    raw_units: list[dict[str, Any]] = []
    buf_chars: list[str] = []
    buf_tokens: list[dict[str, Any]] = []
    cur_start: Optional[float] = None
    cur_end: Optional[float] = None

    def flush_unit() -> None:
        nonlocal buf_chars, buf_tokens, cur_start, cur_end
        sentence_text = "".join(buf_chars).strip()
        if sentence_text and not ALL_PUNCT_RE.fullmatch(sentence_text):
            raw_units.append(
                {
                    "text": sentence_text,
                    "start": cur_start,
                    "end": cur_end,
                    "tokens": list(buf_tokens),
                }
            )
        buf_chars = []
        buf_tokens = []
        cur_start = None
        cur_end = None

    for idx, (piece, is_tok) in enumerate(pieces):
        buf_chars.append(piece)
        if is_tok and idx in piece_ts:
            st, ed = piece_ts[idx]
            if cur_start is None:
                cur_start = st
            cur_end = max(cur_end, ed) if cur_end is not None else ed
            buf_tokens.append(
                {
                    "t": piece,
                    "s": round(st, 3),
                    "e": round(max(st + 0.02, ed), 3),
                }
            )
        elif is_tok:
            buf_tokens.append({"t": piece, "s": None, "e": None})
        elif piece in SENTENCE_END_PUNCT or piece in SECONDARY_PUNCT:
            # Mark punctuation boundary on preceding token so intra-sentence cutter knows safe pauses
            if buf_tokens:
                buf_tokens[-1]["p"] = piece

        if not is_tok and piece in SENTENCE_END_PUNCT:
            flush_unit()
        elif (
            not is_tok
            and piece in SECONDARY_PUNCT
            and cur_start is not None
            and cur_end is not None
            and (cur_end - cur_start) >= max_comma_split_sec
        ):
            # Guard against unpunctuated marathon sentences
            flush_unit()

    flush_unit()

    # Fallback proportional timestamps if token timestamps were absent
    if raw_units and any(u["start"] is None or u["end"] is None for u in raw_units):
        base_start = fallback_start_sec if fallback_start_sec is not None else offset_sec
        base_end = (
            fallback_end_sec
            if fallback_end_sec is not None
            else (base_start + max(1.0, len(text) * 0.25))
        )
        total_chars = max(1, sum(len(u["text"]) for u in raw_units))
        cursor = base_start
        span = max(0.2, base_end - base_start)
        for u in raw_units:
            dur = span * (len(u["text"]) / total_chars)
            if u["start"] is None:
                u["start"] = cursor
            if u["end"] is None:
                u["end"] = cursor + dur
            # Backfill missing token timestamps proportionally
            toks = u.get("tokens") or []
            if toks and any(t["s"] is None or t["e"] is None for t in toks):
                t_step = (u["end"] - u["start"]) / max(1, len(toks))
                for ti, tk in enumerate(toks):
                    if tk["s"] is None:
                        tk["s"] = round(u["start"] + ti * t_step, 3)
                    if tk["e"] is None:
                        tk["e"] = round(u["start"] + (ti + 1) * t_step, 3)
            cursor += dur

    return raw_units


def parse_funasr_result_to_sentences(
    asr_result: Any,
    offset_sec: float = 0.0,
    replace_map: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    """Convert raw FunASR output into normalized sentence dicts."""
    if not asr_result:
        return []
    items = asr_result if isinstance(asr_result, list) else [asr_result]
    parsed: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item, dict):
            continue

        sentence_info = item.get("sentence_info")
        if isinstance(sentence_info, list) and sentence_info:
            for sent in sentence_info:
                s_text = str(sent.get("text", "")).strip()
                if not s_text:
                    continue
                s_start = sent.get("start")
                s_end = sent.get("end")
                fb_start = (float(s_start) / 1000.0 + offset_sec) if s_start is not None else None
                fb_end = (float(s_end) / 1000.0 + offset_sec) if s_end is not None else None
                ts_list = sent.get("timestamp") or []

                # Split further if a single sentence_info block holds multiple sentence endings
                sub_units = _split_piece_stream_to_sentences(
                    s_text,
                    ts_list,
                    offset_sec=offset_sec,
                    fallback_start_sec=fb_start,
                    fallback_end_sec=fb_end,
                )
                parsed.extend(sub_units)
        else:
            text = str(item.get("text", "")).strip()
            ts_list = item.get("timestamp") or []
            if text:
                sub_units = _split_piece_stream_to_sentences(
                    text,
                    ts_list,
                    offset_sec=offset_sec,
                )
                parsed.extend(sub_units)

    cleaned: list[dict[str, Any]] = []
    for u in parsed:
        txt = apply_replace_map(str(u["text"]).strip(), replace_map or {})
        if not txt or ALL_PUNCT_RE.fullmatch(txt):
            continue
        start = max(0.0, round(float(u["start"]), 2))
        end = round(float(u["end"]), 2)
        if end <= start:
            end = round(start + 0.2, 2)
        toks_out = []
        for tk in u.get("tokens") or []:
            if tk.get("s") is None or tk.get("e") is None:
                continue
            entry: dict[str, Any] = {
                "t": apply_replace_map(str(tk["t"]), replace_map or {}),
                "s": max(0.0, round(float(tk["s"]), 3)),
                "e": max(0.0, round(float(tk["e"]), 3)),
            }
            if tk.get("p"):
                entry["p"] = str(tk["p"])
            toks_out.append(entry)
        item_dict: dict[str, Any] = {
            "index": len(cleaned),
            "start": start,
            "end": end,
            "text": txt,
        }
        if toks_out:
            item_dict["tokens"] = toks_out
        cleaned.append(item_dict)

    return merge_incomplete_clauses(cleaned)


def merge_incomplete_clauses(
    sentences: list[dict[str, Any]],
    max_gap_sec: float = 0.8,
    max_duration_sec: float = 16.0,
) -> list[dict[str, Any]]:
    """Merge comma-chopped FunASR sentence_info fragments into complete spoken sentences,
    while preserving exact token-level timestamps for surgical intra-sentence cutting.
    """
    if not sentences:
        return []

    merged: list[dict[str, Any]] = []
    buf: Optional[dict[str, Any]] = None

    for s in sentences:
        item: dict[str, Any] = {
            "start": round(float(s["start"]), 2),
            "end": round(float(s["end"]), 2),
            "text": str(s["text"]).strip(),
        }
        if s.get("tokens"):
            item["tokens"] = list(s["tokens"])
        if not item["text"]:
            continue
        if buf is None:
            buf = item
            continue

        gap = item["start"] - buf["end"]
        new_dur = item["end"] - buf["start"]
        prev_text = buf["text"].rstrip()
        prev_incomplete = not prev_text.endswith(STRONG_END_TUPLE)
        cur_is_tiny = (item["end"] - item["start"]) < 0.7 or len(item["text"]) <= 4

        should_merge = False
        if prev_incomplete and gap <= max_gap_sec and new_dur <= max_duration_sec:
            should_merge = True
        elif prev_incomplete and cur_is_tiny and gap <= 1.0 and new_dur <= max_duration_sec + 2.0:
            should_merge = True

        if should_merge:
            buf["end"] = max(buf["end"], item["end"])
            if (
                buf["text"]
                and item["text"]
                and buf["text"][-1].isascii()
                and buf["text"][-1].isalnum()
                and item["text"][0].isascii()
                and item["text"][0].isalnum()
            ):
                buf["text"] = f"{buf['text']} {item['text']}"
            else:
                buf["text"] = f"{buf['text']}{item['text']}"
            if "tokens" in buf or "tokens" in item:
                buf["tokens"] = list(buf.get("tokens") or []) + list(item.get("tokens") or [])
        else:
            merged.append(buf)
            buf = item

    if buf is not None:
        merged.append(buf)

    for idx, m in enumerate(merged):
        m["index"] = idx
    return merged


def upgrade_cached_run_if_fragmented(run_dir: str | Path) -> bool:
    """Upgrade legacy comma-fragmented sentences.json in-place (backing up raw clauses)."""
    rdir = Path(run_dir)
    sent_file = rdir / "sentences.json"
    if not sent_file.exists():
        return False
    sentences = json.loads(sent_file.read_text(encoding="utf-8"))
    if len(sentences) < 20:
        return False
    comma_ratio = sum(
        1 for s in sentences if str(s.get("text", "")).rstrip().endswith(("，", ","))
    ) / len(sentences)
    if comma_ratio < 0.45:
        return False

    raw_backup = rdir / "sentences_raw.json"
    if not raw_backup.exists():
        raw_backup.write_text(sent_file.read_text(encoding="utf-8"), encoding="utf-8")

    merged = merge_incomplete_clauses(sentences)
    meta_file = rdir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    save_sentences_and_index(
        merged,
        run_dir=rdir,
        video_path=meta.get("video_path", ""),
        duration=float(meta.get("duration", 0.0)),
    )
    return True


def build_index_text(sentences: list[dict[str, Any]]) -> str:
    """Build ultra-compact index text (index|text, no timestamps) for LLM input."""
    return "\n".join(f"{s['index']}|{s['text']}" for s in sentences)


def create_run_dir(video_path: str | Path, runs_root: str | Path) -> Path:
    """Create a unique per-run cache folder: runs/<video_stem>_<YYYYMMDD_HHMMSS>/."""
    stem = Path(video_path).stem
    safe_stem = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", stem).strip("_") or "video"
    safe_stem = safe_stem[:60]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(runs_root) / f"{safe_stem}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_sentences_and_index(
    sentences: list[dict[str, Any]],
    run_dir: str | Path,
    video_path: str | Path,
    duration: float = 0.0,
) -> tuple[Path, Path]:
    """Persist sentences.json, index.txt, and meta.json in run_dir."""
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)

    # Ensure strictly sequential indices while preserving optional token timestamps
    normalized = []
    for i, s in enumerate(sentences):
        rec: dict[str, Any] = {
            "index": i,
            "start": round(float(s["start"]), 2),
            "end": round(float(s["end"]), 2),
            "text": str(s["text"]).strip(),
        }
        if s.get("tokens"):
            rec["tokens"] = s["tokens"]
        normalized.append(rec)

    sentences_path = rdir / "sentences.json"
    sentences_path.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    index_path = rdir / "index.txt"
    index_path.write_text(build_index_text(normalized), encoding="utf-8")

    meta = {
        "run_id": rdir.name,
        "video_path": str(Path(video_path).resolve()) if str(video_path) else "",
        "video_name": Path(video_path).name if str(video_path) else rdir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration": round(float(duration), 2),
        "sentence_count": len(normalized),
    }
    (rdir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sentences_path, index_path


def list_cached_runs(runs_root: str | Path) -> list[dict[str, Any]]:
    """List all cached runs containing sentences.json, newest first."""
    root = Path(runs_root)
    if not root.exists():
        return []

    records: list[dict[str, Any]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        sent_file = child / "sentences.json"
        if not sent_file.exists():
            continue
        meta_file = child / "meta.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        else:
            meta = {}

        if "sentence_count" not in meta:
            try:
                sents = json.loads(sent_file.read_text(encoding="utf-8"))
                meta["sentence_count"] = len(sents)
            except Exception:
                meta["sentence_count"] = 0

        records.append(
            {
                "run_id": child.name,
                "run_dir": str(child.resolve()),
                "video_path": meta.get("video_path", ""),
                "video_name": meta.get("video_name", child.name),
                "created_at": meta.get("created_at", ""),
                "duration": meta.get("duration", 0.0),
                "sentence_count": meta.get("sentence_count", 0),
                "mtime": sent_file.stat().st_mtime,
            }
        )

    records.sort(key=lambda r: r["mtime"], reverse=True)
    return records


def load_cached_run(run_dir: str | Path) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Load sentences.json, index.txt, and meta.json from a cached run directory."""
    rdir = Path(run_dir)
    sent_file = rdir / "sentences.json"
    if not sent_file.exists():
        raise FileNotFoundError(f"未找到转写缓存文件: {sent_file}")

    # Auto-upgrade legacy comma-fragmented caches on first load
    upgrade_cached_run_if_fragmented(rdir)

    sentences = json.loads(sent_file.read_text(encoding="utf-8"))
    index_file = rdir / "index.txt"
    if index_file.exists():
        index_text = index_file.read_text(encoding="utf-8")
    else:
        index_text = build_index_text(sentences)
        index_file.write_text(index_text, encoding="utf-8")

    meta_file = rdir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    meta.setdefault("run_id", rdir.name)
    meta.setdefault("run_dir", str(rdir.resolve()))
    return sentences, index_text, meta


def find_latest_cache_for_video(
    video_path: str | Path,
    runs_root: str | Path,
) -> Optional[dict[str, Any]]:
    """Return the most recent cached run matching video_path, if any."""
    cleaned = clean_path_input(str(video_path))
    if not cleaned:
        return None
    target = str(Path(cleaned).resolve())
    for rec in list_cached_runs(runs_root):
        if rec.get("video_path") and str(Path(rec["video_path"]).resolve()) == target:
            return rec
    return None


def transcribe_video(
    video_path: str | Path,
    runs_root: str | Path,
    glossary_path: str | Path,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Any]:
    """End-to-end local ASR pipeline:
    1. Extract 16kHz mono WAV via FFmpeg.
    2. Split audio into chunks if > 90 minutes.
    3. Run FunASR (paraformer-zh + fsmn-vad + ct-punc) with hotwords.
    4. Merge timestamps, apply glossary replace_map, split sentences.
    5. Save sentences.json + index.txt + meta.json into runs/<run_id>/.
    """
    cleaned = clean_path_input(str(video_path))
    vpath = Path(cleaned)
    if not vpath.exists() or not vpath.is_file():
        raise FileNotFoundError(f"找不到本地视频文件: {cleaned}")

    def report(msg: str, pct: float) -> None:
        print(f"[ASR {int(pct * 100):3d}%] {msg}", flush=True)
        if progress_callback:
            progress_callback(msg, pct)

    report("正在读取热词与词典配置...", 0.05)
    hotwords, replace_map = load_glossary(glossary_path)
    hotword_str = " ".join(hotwords)

    run_dir = create_run_dir(vpath, runs_root)
    duration = get_media_duration(vpath)

    report("正在用 FFmpeg 抽取 16kHz 单声道音频...", 0.15)
    wav_path = extract_audio_16k_wav(vpath, run_dir / "audio_16k.wav")

    report("正在检查音频时长并按需分段...", 0.25)
    chunks = split_audio_if_needed(wav_path, run_dir / "audio_chunks")

    report("正在加载本地 FunASR 模型（首次运行需下载模型）...", 0.35)
    model = load_funasr_model()

    all_sentences: list[dict[str, Any]] = []
    total_chunks = len(chunks)
    for i, (chunk_wav, offset_sec) in enumerate(chunks):
        pct = 0.40 + 0.50 * (i / max(1, total_chunks))
        report(f"正在转写音频片段 {i + 1}/{total_chunks}...", pct)

        gen_kwargs: dict[str, Any] = {
            "input": str(chunk_wav),
            "batch_size_s": 300,
            "sentence_timestamp": True,
        }
        if hotword_str:
            gen_kwargs["hotword"] = hotword_str

        try:
            raw_res = model.generate(**gen_kwargs)
        except TypeError:
            # Fallback for FunASR versions without sentence_timestamp kwarg
            gen_kwargs.pop("sentence_timestamp", None)
            raw_res = model.generate(**gen_kwargs)

        chunk_sents = parse_funasr_result_to_sentences(
            raw_res,
            offset_sec=offset_sec,
            replace_map=replace_map,
        )
        all_sentences.extend(chunk_sents)

    # Re-index globally after merging chunks
    for idx, sent in enumerate(all_sentences):
        sent["index"] = idx

    report("正在生成 sentences.json 与极简索引 index.txt...", 0.95)
    sentences_path, index_path = save_sentences_and_index(
        all_sentences,
        run_dir=run_dir,
        video_path=vpath,
        duration=duration,
    )
    index_text = index_path.read_text(encoding="utf-8")

    report(f"转写完成，共识别 {len(all_sentences)} 句。", 1.0)
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir.resolve()),
        "video_path": str(vpath.resolve()),
        "duration": duration,
        "sentences": all_sentences,
        "index_text": index_text,
        "sentences_path": str(sentences_path),
        "index_path": str(index_path),
    }
