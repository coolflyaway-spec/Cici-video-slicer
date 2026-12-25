"""Comprehensive mock + real FFmpeg + Streamlit AppTest smoke test for Local AI Video Slicer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.asr import (
    apply_replace_map,
    build_index_text,
    extract_audio_16k_wav,
    list_cached_runs,
    load_cached_run,
    load_glossary,
    merge_incomplete_clauses,
    parse_funasr_result_to_sentences,
    save_sentences_and_index,
    split_audio_if_needed,
)
from core.editor import (
    assemble_video,
    check_ffmpeg_available,
    cut_hook_audio,
    render_typewriter_transition_clip,
    validate_selection,
)
from core.jianying import export_jianying_project
from core.llm import (
    SYSTEM_PROMPT,
    analyze_segments,
    build_script_rows,
    build_transitions_from_modules,
    generate_chapter_transitions,
    generate_hooks_and_script,
    refine_intra_sentence_cuts,
    repair_continuity_indices,
)


class _MockOpenAIClient:
    """Minimal mock mimicking openai.OpenAI().chat.completions.create()."""

    def __init__(self, payloads: list[dict]):
        self._payloads = list(payloads)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs.get("response_format") == {"type": "json_object"}, "必须开启 json_object"
        payload = self._payloads.pop(0)
        msg = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_synthetic_video(out_mp4: Path, duration_sec: int = 16) -> Path:
    """Generate a real synthetic test MP4 (video + sine audio) using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=640x360:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}:sample_rate=48000",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"合成测试视频失败: {proc.stderr}"
    return out_mp4


def test_glossary_and_asr(tmp: Path) -> list[dict]:
    hotwords, replace_map = load_glossary(PROJECT_ROOT / "glossary.json")
    assert "美债" in hotwords and "沃勒" in hotwords
    assert apply_replace_map("今天大红和雪豹看寨，小娜和into一起跌，monitor不变。", replace_map) == (
        "今天大黄和血包看债，小纳和Intel一起跌，monitor不变。"
    )

    mock_funasr = [
        {
            "text": "今天看寨和美债收益率很关键。因为沃勒释放了流动性信号，所以小娜和into都有波动！",
            "timestamp": [[i * 250, (i + 1) * 250] for i in range(34)],
        }
    ]
    sents = parse_funasr_result_to_sentences(mock_funasr, offset_sec=10.0, replace_map=replace_map)
    assert len(sents) == 2, f"Expected 2 sentences, got {sents}"
    assert sents[0]["start"] >= 10.0
    assert "看债" in sents[0]["text"]
    assert "小纳" in sents[1]["text"] and "Intel" in sents[1]["text"]
    assert sents[0].get("tokens") and len(sents[0]["tokens"]) >= 10, "应保留字级时间戳 tokens"

    # Verify comma-fragment merging keeps complete sentences intact
    fragmented = [
        {"index": 0, "start": 10.0, "end": 12.0, "text": "今天比较关键的位置，"},
        {"index": 1, "start": 12.1, "end": 14.5, "text": "就是三五七零这个区间。"},
        {"index": 2, "start": 16.0, "end": 18.0, "text": "然后我们再看纳指。"},
    ]
    merged_sents = merge_incomplete_clauses(fragmented)
    assert len(merged_sents) == 2
    assert merged_sents[0]["text"] == "今天比较关键的位置，就是三五七零这个区间。"
    assert merged_sents[0]["start"] == 10.0 and merged_sents[0]["end"] == 14.5

    # Build a richer 10-sentence synthetic transcript for downstream tests
    rich_sentences = [
        {"index": 0, "start": 0.2, "end": 0.6, "text": "大家好。"},  # <0.8s (triggers short warning)
        {"index": 1, "start": 0.8, "end": 2.4, "text": "今天重点聊聊美债和纳指的流动性拐点。"},
        {"index": 2, "start": 2.4, "end": 4.2, "text": "因为沃勒昨天释放了鹰派预期，所以美债收益率快速冲高。"},
        {"index": 3, "start": 4.5, "end": 6.2, "text": "但是大家千万不要盲目追空纳指。"},
        {"index": 4, "start": 6.4, "end": 8.0, "text": "保证金和套现压力一旦释放，反弹往往非常剧烈。"},
        {"index": 5, "start": 8.2, "end": 9.8, "text": "标普关键支撑位如果有效破位，我们再减仓。"},
        {"index": 6, "start": 10.0, "end": 11.8, "text": "非农和CPI数据落地前，控制好仓位就是核心策略。"},
        {"index": 7, "start": 12.0, "end": 13.5, "text": "记住，交易拼的不是预测，而是风控赔率。"},
    ]

    runs_root = tmp / "runs"
    run_dir = runs_root / "demo_20261224_120000"
    sent_path, idx_path = save_sentences_and_index(
        rich_sentences, run_dir=run_dir, video_path=tmp / "demo.mp4", duration=16.0
    )
    assert sent_path.exists() and idx_path.exists()
    idx_text = idx_path.read_text(encoding="utf-8")
    assert "0|大家好。" in idx_text
    assert "0.8" not in idx_text, "index.txt 不应包含时间戳"

    cached = list_cached_runs(runs_root)
    assert len(cached) == 1 and cached[0]["sentence_count"] == len(rich_sentences)
    loaded_s, loaded_idx, meta = load_cached_run(run_dir)
    assert len(loaded_s) == len(rich_sentences) and loaded_idx == idx_text and meta["duration"] == 16.0
    print("[PASS] glossary + asr parsing + index separation + cache")
    return rich_sentences


def test_llm_engine(sentences: list[dict]) -> None:
    for gate in ("口误门禁", "关联词门禁", "近义重复门禁", "财经合规与去水门禁", "严禁篡改原话"):
        assert gate in SYSTEM_PROMPT, f"System Prompt 缺少门禁: {gate}"

    index_text = build_index_text(sentences)
    mock_client = _MockOpenAIClient(
        [
            # 1) Mode A Step 1
            {
                "segments": [
                    {
                        "id": "seg_1",
                        "title": "美债冲高与纳指应对逻辑",
                        "summary": "解析沃勒讲话引发的美债收益率变化及不盲目追空的原因。",
                        "indices": [1, 2, 3, 4, 999],  # 999 invalid should be stripped
                    },
                    {
                        "id": "seg_2",
                        "title": "非农CPI前的仓位风控策略",
                        "summary": "标普关键位观察与数据落地前的仓位纪律。",
                        "indices": [5, 6, 7],
                    },
                ]
            },
            # 2) Mode A Step 2 (Pass 1 script)
            {
                "hooks": [
                    {
                        "id": "hook_1",
                        "type": "反常识",
                        "reason": "直接打破盲目追空惯性，反常识吸睛",
                        "recommended": True,
                        "indices": [3, 4],
                    },
                    {
                        "id": "hook_2",
                        "type": "结论前置",
                        "reason": "直接给出交易风控核心结论",
                        "recommended": False,
                        "indices": [6, 7],
                    },
                    {
                        "id": "hook_3",
                        "type": "悬念留白",
                        "reason": "抛出美债流动性拐点悬念",
                        "recommended": False,
                        "indices": [1, 2],
                    },
                ],
                "body_indices": [1, 2, 3, 4, 5, 6, 7],
                "groups": [
                    {"module": "宏观背景", "indices": [1, 2]},
                    {"module": "核心逻辑", "indices": [3, 4]},
                    {"module": "风控策略", "indices": [5, 6, 7]},
                ],
            },
            # 2b) Mode A Step 2 (Pass 2 semantic dedup drops #5 as redundant)
            {
                "kept_indices": [1, 2, 3, 4, 6, 7],
                "dropped": [{"index": 5, "reason": "与#6仓位策略语义重复"}],
            },
            # 3) Mode B Extract
            {
                "segments": [
                    {
                        "id": "ext_1",
                        "title": "非农与CPI仓位纪律",
                        "summary": "原汁原味提取风控相关段落。",
                        "indices": [5, 6, 7],
                    }
                ]
            },
        ]
    )

    segs_a = analyze_segments(index_text, topic="美债与纳指", mode="creative", client=mock_client)
    assert len(segs_a) == 2 and 999 not in segs_a[0]["indices"]

    plan = generate_hooks_and_script(
        index_text,
        chosen_indices=[1, 2, 3, 4, 5, 6, 7],
        target_sec=60,
        sentences=sentences,
        client=mock_client,
    )
    assert len(plan["hooks"]) == 3
    assert sum(1 for h in plan["hooks"] if h["recommended"]) == 1
    assert 5 not in plan["body_indices"] and len(plan["dedup_dropped"]) == 1
    assert plan["dedup_dropped"][0]["index"] == 5

    # Verify hook indices do NOT duplicate into body rows
    rows_a = build_script_rows(
        sentences=sentences,
        mode="creative",
        selected_hook=plan["hooks"][0],  # indices [3, 4]
        body_indices=plan["body_indices"],
        groups=plan["groups"],
    )
    row_indices = [r["index"] for r in rows_a]
    assert row_indices[:2] == [3, 4]
    assert len(row_indices) == len(set(row_indices)), "钩子与正文不应重复"

    segs_b = analyze_segments(index_text, topic="仓位风控", mode="extract", client=mock_client)
    assert len(segs_b) == 1
    rows_b = build_script_rows(sentences=sentences, mode="extract", selected_segments=segs_b)
    assert [r["index"] for r in rows_b] == [5, 6, 7]

    # Verify deterministic continuity repair bridges 1-sentence logic hole & closes dangling head/tail
    repaired = repair_continuity_indices([1, 3], sentences)
    assert repaired == [1, 2, 3], f"Expected [1, 2, 3] because #3 starts with 但是, got {repaired}"

    # Verify Plan A intra-sentence surgical cutting on the exact real-world repeated phrase case
    real_case_text = "因为接下来从明天晚上开始啊，从明天晚上开始会有很长一段时间啊，流动性不好。"
    mock_funasr_real = [
        {
            "text": real_case_text,
            "timestamp": [[i * 200, (i + 1) * 200] for i in range(34)],
        }
    ]
    parsed_real = parse_funasr_result_to_sentences(mock_funasr_real, offset_sec=10.0)
    assert len(parsed_real) == 1 and len(parsed_real[0]["tokens"]) == 34
    toks = parsed_real[0]["tokens"]
    # Find index of first '啊' (tok 12) and second '啊' (tok 28)
    assert toks[12]["t"] == "啊" and toks[13]["t"] == "从" and toks[28]["t"] == "啊"

    intra_mock_client = _MockOpenAIClient(
        [
            {
                "edits": [
                    {
                        "index": 0,
                        "cuts": [
                            {"start_tok": 0, "end_tok": 12, "reason": "句内重复重启（从明天晚上开始）"},
                            {"start_tok": 28, "end_tok": 28, "reason": "停顿处语气词啊"},
                        ],
                    }
                ]
            }
        ]
    )
    cuts = refine_intra_sentence_cuts(parsed_real, client=intra_mock_client)
    assert 0 in cuts
    c0 = cuts[0]
    assert c0["cleaned_text"].startswith("从明天晚上开始会有很长一段时间")
    assert "因为接下来从明天晚上开始啊" not in c0["cleaned_text"]
    assert "~~因为接下来从明天晚上开始啊，~~" in c0["preview_text"]
    assert len(c0["keep_spans"]) == 2 and len(c0["cut_spans"]) == 2
    assert c0["saved_sec"] > 2.5

    # Verify chapter transition auto-generation (AI + module fallback)
    mod_trs = build_transitions_from_modules(rows_a)
    assert len(mod_trs) >= 2 and mod_trs[0]["tag"] == "PART 01"
    tr_mock = _MockOpenAIClient(
        [
            {
                "transitions": [
                    {"before_index": rows_a[2]["index"], "tag": "PART 01", "title": "宏观背景与美债逻辑"},
                    {"before_index": rows_a[-1]["index"], "tag": "PART 02", "title": "交易风控与仓位赔率"},
                ]
            }
        ]
    )
    ai_trs = generate_chapter_transitions(rows_a, topic="美债与风控", client=tr_mock)
    assert len(ai_trs) == 2 and ai_trs[0]["title"] == "宏观背景与美债逻辑"
    print("[PASS] llm dual modes + 4 gates + continuity + intra-sentence + chapter transitions")


def test_ffmpeg_editor(tmp: Path, sentences: list[dict]) -> None:
    ff = check_ffmpeg_available()
    assert ff["ok"], f"FFmpeg 不可用: {ff}"

    src_mp4 = _make_synthetic_video(tmp / "synthetic_live.mp4", duration_sec=16)

    # Test audio extraction & chunking logic (force threshold=6s to test split + offset)
    wav16k = extract_audio_16k_wav(src_mp4, tmp / "audio_16k.wav")
    assert wav16k.exists() and wav16k.stat().st_size > 0
    chunks = split_audio_if_needed(wav16k, tmp / "chunks", threshold_sec=6.0, chunk_sec=6.0)
    assert len(chunks) >= 3 and chunks[0][1] == 0.0 and chunks[1][1] > 5.5

    # Test hook audio preview extraction
    hook_wav = cut_hook_audio(src_mp4, 4.5, 8.0, tmp / "hook_1.wav")
    assert hook_wav.exists() and hook_wav.stat().st_size > 0

    # Test validate_selection (0.1s precision + short sentence warning)
    val = validate_selection(sentences, [0, 1, 2, 3], speed=1.1)
    assert val["selected_count"] == 4
    assert len(val["too_short"]) == 1 and val["too_short"][0]["index"] == 0
    assert val["warnings"]

    # Test single-pass assemble_video (1.1x speed + jump-cut zoom + synced SRT export)
    out_single = tmp / "out_single.mp4"
    segs_single = [(0.8, 4.2), (6.4, 9.8), (12.0, 15.0)]
    script_items = [
        {"index": 1, "start": 0.8, "end": 4.2, "text": "今天重点聊聊美债和纳指的流动性拐点，因为沃勒释放了鹰派预期。"},
        {"index": 4, "start": 6.4, "end": 9.8, "text": "保证金和套现压力一旦释放，反弹往往非常剧烈。"},
        {"index": 7, "start": 12.0, "end": 15.0, "text": "记住，交易拼的不是预测，而是风控赔率。"},
    ]
    res_single = assemble_video(
        src_mp4,
        segs_single,
        out_single,
        speed=1.1,
        tighten_silence=True,
        enable_jump_cut_zoom=True,
        script_items=script_items,
    )
    assert res_single["ok"], f"单次拼接校验失败: {res_single}"
    assert res_single["has_video"] and res_single["has_audio"]
    assert res_single["diff_sec"] <= 1.0
    assert res_single["zoom_cut_count"] >= 1, f"Expected jump-cut zoom toggle, got {res_single}"
    srt_path = Path(res_single["srt_path"])
    assert srt_path.exists() and "-->" in srt_path.read_text(encoding="utf-8")
    print(
        f"[PASS] editor single-pass + zoom({res_single['zoom_cut_count']}) + SRT "
        f"({res_single['encoder_used']}, actual={res_single['actual_duration']}s vs expected={res_single['expected_duration']}s)"
    )

    # Test real internal silence tightening on a synthetic video with an explicit 1.6s silence gap
    sil_mp4 = tmp / "with_silence.mp4"
    sil_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=6:size=640x360:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6:sample_rate=48000",
        "-af",
        "volume=enable='between(t,2.0,3.6)':volume=0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(sil_mp4),
    ]
    proc = subprocess.run(sil_cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"合成含静音视频失败: {proc.stderr}"
    res_sil = assemble_video(
        sil_mp4,
        [(0.2, 5.8)],
        tmp / "out_tightened.mp4",
        speed=1.0,
        tighten_silence=True,
        enable_jump_cut_zoom=False,
    )
    assert res_sil["ok"] and res_sil["silence_saved_sec"] >= 1.1, f"静音收紧未生效: {res_sil}"
    print(
        f"[PASS] editor internal silence tightening (saved={res_sil['silence_saved_sec']}s, "
        f"actual={res_sil['actual_duration']}s)"
    )

    # Verify forbidden_gaps strictly prevent re-merging or padding back into deleted intra-sentence audio
    from core.editor import _normalize_segments

    norm_with_forbidden = _normalize_segments(
        [(1.0, 2.0), (2.25, 4.0)],  # gap=0.25s < merge_gap_sec(0.45s), would merge without forbidden_gaps!
        media_duration=10.0,
        forbidden_gaps=[(2.0, 2.25)],
    )
    assert len(norm_with_forbidden) == 2, f"不应跨禁合并区合并: {norm_with_forbidden}"
    assert norm_with_forbidden[0][1] <= 2.0 and norm_with_forbidden[1][0] >= 2.25, (
        f"留白不应回渗进被删区间: {norm_with_forbidden}"
    )
    print("[PASS] editor forbidden_gaps anti-bleed-back guard")

    # Test non-destructive Jianying Pro draft + FCPXML + black-screen typewriter transitions + synced subtitle track
    sample_transitions = [
        {"enabled": True, "before_index": 4, "tag": "PART 01", "title": "保证金与套现压力分析", "duration": 1.6, "with_sound": True},
        {"enabled": True, "before_index": 7, "tag": "PART 02", "title": "风控赔率核心结论", "duration": 1.6, "with_sound": True},
    ]
    segs_with_idx = [
        {"start": 0.8, "end": 4.2, "sent_index": 1},
        {"start": 6.4, "end": 9.8, "sent_index": 4},
        {"start": 12.0, "end": 15.0, "sent_index": 7},
    ]

    # Direct typewriter clip render check
    tr_clip, _ = render_typewriter_transition_clip(
        title="节前流动性收缩的交易节奏",
        out_mp4=tmp / "trans_sample.mp4",
        width=640,
        height=360,
        fps=30.0,
        duration=1.6,
        tag="PART 01",
        with_sound=True,
    )
    assert tr_clip.exists() and tr_clip.stat().st_size > 0

    # FFmpeg MP4 assemble WITH black-screen typewriter transitions
    res_with_tr = assemble_video(
        src_mp4,
        segs_with_idx,
        tmp / "out_with_transitions.mp4",
        speed=1.1,
        tighten_silence=True,
        enable_jump_cut_zoom=True,
        script_items=script_items,
        transitions=sample_transitions,
    )
    assert res_with_tr["ok"] and res_with_tr["transition_count"] == 2, f"转场拼接失败: {res_with_tr}"
    print(
        f"[PASS] editor MP4 with 2 typewriter transitions "
        f"(actual={res_with_tr['actual_duration']}s vs expected={res_with_tr['expected_duration']}s)"
    )

    jy_out = export_jianying_project(
        video_path=src_mp4,
        segments=segs_with_idx,
        out_dir=tmp / "jy_exports",
        draft_name="smoke_draft",
        speed=1.1,
        tighten_silence=True,
        enable_jump_cut_zoom=True,
        script_items=script_items,
        transitions=sample_transitions,
    )
    assert jy_out["ok"] and jy_out["clip_count"] == 3 and jy_out["transition_count"] == 2 and jy_out["subtitle_count"] >= 3
    ddir = Path(jy_out["draft_dir"])
    assert (ddir / "draft_content.json").exists()
    assert (ddir / "draft_info.json").exists()
    assert (ddir / "draft_meta_info.json").exists()
    assert (ddir / "Resources" / "transition_01.mp4").exists()
    assert (ddir / "Resources" / "transition_02.mp4").exists()
    assert Path(jy_out["fcpxml_path"]).exists()
    assert Path(jy_out["srt_path"]).exists()
    dc = json.loads((ddir / "draft_content.json").read_text(encoding="utf-8"))
    # Verify full source duration is referenced + 2 transition video materials = 3 video materials total
    assert dc["materials"]["videos"][0]["duration"] >= 15_500_000
    assert len(dc["materials"]["videos"]) == 3
    assert len(dc["tracks"]) == 2
    assert len(dc["tracks"][0]["segments"]) == 5  # 3 speech + 2 transitions
    print(
        f"[PASS] Jianying Pro draft + FCPXML + 2 typewriter transitions + native subtitle track "
        f"({jy_out['clip_count']} clips + {jy_out['transition_count']} transitions, {jy_out['subtitle_count']} subs)"
    )

    # Test >MAX_SEGMENTS_PER_PASS batched rendering + lossless concat demuxer merge
    out_batched = tmp / "out_batched.mp4"
    segs_many = [(i * 1.5, i * 1.5 + 0.8) for i in range(10)]  # 10 non-contiguous segments (0.7s gaps)
    res_batched = assemble_video(
        src_mp4,
        segs_many,
        out_batched,
        speed=1.2,
        max_segments_per_pass=4,  # Force 3 batches
    )
    assert res_batched["ok"] and res_batched["batched"] and res_batched["batch_count"] == 3, (
        f"分段合并校验失败: {res_batched}"
    )
    print(
        f"[PASS] editor batched concat render ({res_batched['batch_count']} batches, "
        f"encoder={res_batched['encoder_used']}, actual={res_batched['actual_duration']}s "
        f"vs expected={res_batched['expected_duration']}s)"
    )


def test_streamlit_ui() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit 启动报错: {at.exception}"
    assert len(at.title) == 1
    assert "Local AI Video Slicer" in at.title[0].value
    assert at.sidebar.slider[0].max == 600, f"目标时长上限应为 600s, got {at.sidebar.slider[0].max}"
    print("[PASS] Streamlit AppTest headless boot (max=600s) & zero exceptions")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="local_slicer_test_") as td:
        tmp = Path(td)
        sentences = test_glossary_and_asr(tmp)
        test_llm_engine(sentences)
        test_ffmpeg_editor(tmp, sentences)
    test_streamlit_ui()
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
