"""Local AI Video Slicer — Streamlit 4-step interactive workbench."""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.asr import (
    clean_path_input,
    find_latest_cache_for_video,
    list_cached_runs,
    load_cached_run,
    transcribe_video,
)
from core.editor import (
    assemble_video,
    check_ffmpeg_available,
    cut_hook_audio,
    format_mmss,
    validate_selection,
)
from core.jianying import (
    detect_jianying_draft_root,
    export_jianying_project,
)
from core.llm import (
    analyze_segments,
    build_script_rows,
    build_transitions_from_modules,
    deduplicate_script_indices,
    generate_chapter_transitions,
    generate_hooks_and_script,
    refine_intra_sentence_cuts,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
GLOSSARY_PATH = PROJECT_ROOT / "glossary.json"

SPEED_OPTIONS = {"1.0×": 1.0, "1.1×": 1.1, "1.2×": 1.2, "1.25×": 1.25}
MODE_LABEL_TO_KEY = {
    "一键出片（带钩子限制时长）": "creative",
    "干货提取（不限制时长）": "extract",
}


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "video_path": "",
        "run_id": "",
        "run_dir": "",
        "sentences": [],
        "index_text": "",
        "active_mode": "creative",
        "active_topic": "",
        "segments": [],
        "selected_seg_ids": [],
        "hooks": [],
        "hook_audio_paths": {},
        "body_indices": [],
        "groups": [],
        "dedup_dropped": [],
        "selected_hook_id": "",
        "script_rows": [],
        "script_df": None,
        "script_table_version": 0,
        "intra_cuts": {},
        "transitions_df": None,
        "transitions_version": 0,
        "jianying_result": None,
        "render_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_downstream(from_step: int) -> None:
    """Clear downstream step state whenever an upstream step is re-run."""
    if from_step <= 1:
        st.session_state["segments"] = []
        st.session_state["selected_seg_ids"] = []
    if from_step <= 2:
        st.session_state["hooks"] = []
        st.session_state["hook_audio_paths"] = {}
        st.session_state["body_indices"] = []
        st.session_state["groups"] = []
        st.session_state["dedup_dropped"] = []
        st.session_state["selected_hook_id"] = ""
    if from_step <= 3:
        st.session_state["script_rows"] = []
        st.session_state["script_df"] = None
        st.session_state["script_table_version"] += 1
        st.session_state["intra_cuts"] = {}
        st.session_state["transitions_df"] = None
        st.session_state["transitions_version"] += 1
    if from_step <= 4:
        st.session_state["jianying_result"] = None
        st.session_state["render_result"] = None


def _rows_to_editor_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert internal script rows into the Step 3 st.data_editor DataFrame."""
    records = []
    for r in rows:
        records.append(
            {
                "保留": bool(r["keep"]),
                "原始编号": int(r["index"]),
                "所属模块": str(r["module"]),
                "源时间": f"{format_mmss(r['start'])}–{format_mmss(r['end'])}",
                "时长(s)": round(float(r["duration"]), 2),
                "口播参考": str(r["text"]),
            }
        )
    return pd.DataFrame(records)


def _transitions_to_df(transitions: list[dict[str, Any]]) -> pd.DataFrame:
    records = []
    for tr in transitions:
        records.append(
            {
                "启用": bool(tr.get("enabled", True)),
                "插在句前(#)": int(tr["before_index"]),
                "章节角标": str(tr.get("tag", "")),
                "转场标题（黑屏打字机展示）": str(tr.get("title", "")),
                "时长(s)": float(tr.get("duration", 2.0)),
            }
        )
    return pd.DataFrame(records)


def _set_transitions(transitions: list[dict[str, Any]]) -> None:
    st.session_state["transitions_df"] = _transitions_to_df(transitions) if transitions else None
    st.session_state["transitions_version"] += 1


def _set_script_rows(rows: list[dict[str, Any]]) -> None:
    st.session_state["script_rows"] = rows
    st.session_state["script_df"] = _rows_to_editor_df(rows)
    st.session_state["script_table_version"] += 1
    st.session_state["intra_cuts"] = {}
    # Pre-populate default chapter transitions from distinct modules (user can polish with AI or edit freely)
    _set_transitions(build_transitions_from_modules(rows))
    st.session_state["jianying_result"] = None
    st.session_state["render_result"] = None


def _compute_segment_span(
    seg_indices: list[int], sent_map: dict[int, dict[str, Any]]
) -> tuple[float, float, float]:
    """Return (first_start, last_end, net_duration) for a segment's sentence indices."""
    valid = [sent_map[i] for i in seg_indices if i in sent_map]
    if not valid:
        return 0.0, 0.0, 0.0
    first_start = min(float(s["start"]) for s in valid)
    last_end = max(float(s["end"]) for s in valid)
    net_dur = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in valid)
    return first_start, last_end, net_dur


def _generate_hook_audios(
    video_path: str,
    run_dir: str,
    hooks: list[dict[str, Any]],
    sent_map: dict[int, dict[str, Any]],
) -> dict[str, str]:
    """Cut WAV preview files for all hook candidates."""
    audio_map: dict[str, str] = {}
    hook_dir = Path(run_dir) / "hooks_audio"
    hook_dir.mkdir(parents=True, exist_ok=True)
    for h in hooks:
        h_id = str(h["id"])
        valid_sents = [sent_map[i] for i in h.get("indices", []) if i in sent_map]
        if not valid_sents:
            continue
        start = min(float(s["start"]) for s in valid_sents)
        end = max(float(s["end"]) for s in valid_sents)
        out_wav = hook_dir / f"{h_id}.wav"
        try:
            cut_hook_audio(video_path, start, end, out_wav)
            audio_map[h_id] = str(out_wav)
        except Exception as exc:
            st.warning(f"生成钩子 {h_id} 试听音频失败：{exc}")
    return audio_map


def _open_in_finder(file_path: str) -> None:
    """Reveal output file in macOS Finder (or OS file explorer)."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", file_path])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(Path(file_path).parent)])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", file_path])
    except Exception as exc:
        st.warning(f"无法自动打开文件夹：{exc}")


def main() -> None:
    st.set_page_config(
        page_title="Local AI Video Slicer",
        page_icon="🎬",
        layout="wide",
    )
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    _init_session_state()

    st.title("🎬 本地 AI 直播切片工作台（Local AI Video Slicer）")
    st.caption(
        "全本地转写（FunASR）× DeepSeek 4 道门禁编剧 × FFmpeg 硬件加速精确裁切 · 数据全程留存本地"
    )

    # ── Sidebar: Task Settings ──────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ 任务设置")

        cached_runs = list_cached_runs(RUNS_DIR)
        cache_options = ["（不使用历史缓存，重新转写）"] + [
            f"{r['run_id']}（{r['sentence_count']}句）" for r in cached_runs
        ]
        selected_cache_label = st.selectbox(
            "历史转写缓存",
            options=cache_options,
            index=0,
            help="同一视频若已生成 sentences.json，可直接加载缓存跳过转写。",
        )
        selected_cache_record = None
        if selected_cache_label != cache_options[0]:
            cache_idx = cache_options.index(selected_cache_label) - 1
            selected_cache_record = cached_runs[cache_idx]

        default_video_input = (
            selected_cache_record["video_path"]
            if selected_cache_record and selected_cache_record.get("video_path")
            else st.session_state["video_path"]
        )
        video_path_raw = st.text_input(
            "本地视频绝对路径",
            value=default_video_input,
            placeholder="/Users/yourname/Videos/live_replay.mp4",
            help="直接粘贴本地视频绝对路径（支持拖入终端复制路径），避免大文件经浏览器上传卡死。",
        )
        video_path = clean_path_input(video_path_raw)

        # Auto-detect matching cache for pasted path
        auto_matched_cache = None
        use_auto_cache = False
        if not selected_cache_record and video_path:
            auto_matched_cache = find_latest_cache_for_video(video_path, RUNS_DIR)
            if auto_matched_cache:
                use_auto_cache = st.checkbox(
                    f"加载该视频历史转写缓存（{auto_matched_cache['run_id']}，{auto_matched_cache['sentence_count']}句）",
                    value=True,
                )

        mode_label = st.radio(
            "工作模式",
            options=list(MODE_LABEL_TO_KEY.keys()),
            index=0,
            horizontal=False,
            help="一键出片：按目标时长精剪，并生成 3 个开场钩子试听（把金句前置到前 3 秒）；干货提取：按原本说话顺序提取该主题全部去重干货，不造假钩子、不限制时长。",
        )
        mode_key = MODE_LABEL_TO_KEY[mode_label]

        topic = st.text_input(
            "切片主题",
            placeholder="例如：美债收益率、美联储流动性与纳指破位判断",
            help="输入你想重点切出的主题方向；留空则自动挑选全片最高价值干货。",
        )

        target_sec = st.slider(
            "目标成片时长（秒）",
            min_value=30,
            max_value=600,
            value=90,
            step=10,
            disabled=(mode_key == "extract"),
        )

        speed_label = st.radio(
            "成片倍速",
            options=list(SPEED_OPTIONS.keys()),
            index=1,  # Default 1.1×
            horizontal=True,
        )
        speed = SPEED_OPTIONS[speed_label]

        start_btn = st.button(
            "🚀 开始转写并筛选候选段落",
            type="primary",
            use_container_width=True,
        )

        st.divider()
        # Environment status indicators
        ffmpeg_info = check_ffmpeg_available()
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        key_ok = bool(api_key and api_key != "your_key_here")
        st.caption(
            f"FFmpeg: {'✅ 可用' if ffmpeg_info['ok'] else '❌ 未检测到'}  |  "
            f"DeepSeek Key: {'✅ 已配置' if key_ok else '⚠️ 请在 .env 填入'}"
        )

    # ── Handle Start Button (Transcribe or Load Cache + Step 1 LLM) ─────────
    if start_btn:
        cache_to_use = selected_cache_record or (auto_matched_cache if use_auto_cache else None)
        if not cache_to_use and (not video_path or not Path(video_path).exists()):
            st.error("请输入有效的本地视频绝对路径，或选择一个已有的历史转写缓存。")
        else:
            _reset_downstream(from_step=1)
            progress_bar = st.progress(0.0, text="正在准备任务...")
            try:
                if cache_to_use:
                    progress_bar.progress(0.25, text="正在加载历史转写缓存...")
                    sentences, index_text, meta = load_cached_run(cache_to_use["run_dir"])
                    resolved_video = video_path or meta.get("video_path", "")
                    st.session_state["video_path"] = resolved_video
                    st.session_state["run_id"] = cache_to_use["run_id"]
                    st.session_state["run_dir"] = cache_to_use["run_dir"]
                    st.session_state["sentences"] = sentences
                    st.session_state["index_text"] = index_text
                else:
                    def _asr_cb(msg: str, pct: float) -> None:
                        progress_bar.progress(min(0.65, pct * 0.65), text=msg)

                    asr_res = transcribe_video(
                        video_path=video_path,
                        runs_root=RUNS_DIR,
                        glossary_path=GLOSSARY_PATH,
                        progress_callback=_asr_cb,
                    )
                    st.session_state["video_path"] = asr_res["video_path"]
                    st.session_state["run_id"] = asr_res["run_id"]
                    st.session_state["run_dir"] = asr_res["run_dir"]
                    st.session_state["sentences"] = asr_res["sentences"]
                    st.session_state["index_text"] = asr_res["index_text"]

                progress_bar.progress(0.75, text="正在调用 DeepSeek 编剧引擎筛选候选段落（4 道门禁审校中）...")
                segments = analyze_segments(
                    index_text=st.session_state["index_text"],
                    topic=topic,
                    mode=mode_key,
                    sentences=st.session_state["sentences"],
                )
                st.session_state["active_mode"] = mode_key
                st.session_state["active_topic"] = topic
                st.session_state["segments"] = segments
                st.session_state["selected_seg_ids"] = [seg["id"] for seg in segments]
                progress_bar.progress(1.0, text=f"筛选完成，共找到 {len(segments)} 个候选段落！")
                st.success(
                    f"任务就绪（缓存目录：`runs/{st.session_state['run_id']}`，共 {len(st.session_state['sentences'])} 句），请在下方 Step 1 勾选候选段落。"
                )
            except Exception as exc:
                traceback.print_exc()
                progress_bar.empty()
                st.error(f"执行失败：{exc}")

    # ── Empty State ─────────────────────────────────────────────────────────
    if not st.session_state["segments"]:
        st.info(
            "👈 请在左侧边栏输入本地视频绝对路径（或选择历史转写缓存），设置模式与主题后，点击「开始转写并筛选候选段落」。"
        )
        return

    sentences: list[dict[str, Any]] = st.session_state["sentences"]
    sent_map = {int(s["index"]): s for s in sentences}
    active_mode: str = st.session_state["active_mode"]

    # Compact step progress indicator
    step_states = [
        "✅ Step 1 候选段落" if st.session_state["segments"] else "1. 候选段落",
        (
            "⏭️ Step 2 跳过钩子（干货提取）"
            if active_mode == "extract"
            else ("✅ Step 2 开场钩子" if st.session_state["hooks"] else "2. 开场钩子")
        ),
        "✅ Step 3 脚本微调" if st.session_state["script_df"] is not None else "3. 脚本微调",
        "✅ Step 4 成片预览" if st.session_state["render_result"] else "4. 成片预览",
    ]
    st.markdown("  →  ".join(f"**{s}**" for s in step_states))
    st.divider()

    # ── Main Area Step 1: Select Candidate Segments ─────────────────────────
    st.subheader("Step 1 · 勾选候选段落")
    chosen_segments: list[dict[str, Any]] = []
    for seg in st.session_state["segments"]:
        seg_id = seg["id"]
        s_start, s_end, net_dur = _compute_segment_span(seg["indices"], sent_map)
        label = (
            f"**{seg['title']}**（原视频 {format_mmss(s_start)}–{format_mmss(s_end)}，"
            f"净时长 {net_dur:.1f}s）— {seg['summary']}"
        )
        checked = st.checkbox(
            label,
            value=(seg_id in st.session_state["selected_seg_ids"]),
            key=f"seg_chk_{st.session_state['run_id']}_{seg_id}",
        )
        if checked:
            chosen_segments.append(seg)

    st.session_state["selected_seg_ids"] = [s["id"] for s in chosen_segments]

    step1_btn_label = (
        "✨ 生成开场钩子与精剪方案"
        if active_mode == "creative"
        else "📋 确认段落并进入脚本微调表"
    )
    if st.button(step1_btn_label, type="primary"):
        if not chosen_segments:
            st.warning("请至少勾选 1 个候选段落。")
        elif active_mode == "extract":
            _reset_downstream(from_step=2)
            with st.spinner("正在执行二轮语义去重审校，剔除重复车轱辘话..."):
                chosen_indices = sorted(
                    {int(idx) for seg in chosen_segments for idx in seg["indices"]}
                )
                try:
                    dedup_res = deduplicate_script_indices(
                        index_text=st.session_state["index_text"],
                        candidate_indices=chosen_indices,
                        sentences=sentences,
                        topic=st.session_state["active_topic"],
                    )
                    kept_set = set(dedup_res["kept_indices"])
                    st.session_state["dedup_dropped"] = dedup_res["dropped"]
                    pruned_segments = [
                        {
                            **seg,
                            "indices": [i for i in seg["indices"] if int(i) in kept_set],
                        }
                        for seg in chosen_segments
                    ]
                    pruned_segments = [s for s in pruned_segments if s["indices"]]
                except Exception:
                    pruned_segments = chosen_segments
                    st.session_state["dedup_dropped"] = []

            rows = build_script_rows(
                sentences=sentences,
                mode="extract",
                selected_segments=pruned_segments,
            )
            _set_script_rows(rows)
            dropped_n = len(st.session_state["dedup_dropped"])
            st.success(
                f"已提取 {len(rows)} 句精简口播（二轮去重自动剔除 {dropped_n} 句重复/水话），直接进入 Step 3 脚本微调。"
            )
        else:
            _reset_downstream(from_step=2)
            chosen_indices = sorted(
                {int(idx) for seg in chosen_segments for idx in seg["indices"]}
            )
            with st.spinner("正在调用 DeepSeek 生成 3 个开场钩子 + 二轮深度去重精剪方案..."):
                try:
                    plan = generate_hooks_and_script(
                        index_text=st.session_state["index_text"],
                        chosen_indices=chosen_indices,
                        target_sec=target_sec,
                        topic=st.session_state["active_topic"],
                        sentences=sentences,
                        enable_second_pass_dedup=True,
                    )
                    hooks = plan["hooks"]
                    st.session_state["hooks"] = hooks
                    st.session_state["body_indices"] = plan["body_indices"]
                    st.session_state["groups"] = plan["groups"]
                    st.session_state["dedup_dropped"] = plan.get("dedup_dropped", [])

                    # Pre-cut WAV clips for hook auditioning
                    if st.session_state["video_path"] and Path(st.session_state["video_path"]).exists():
                        st.session_state["hook_audio_paths"] = _generate_hook_audios(
                            video_path=st.session_state["video_path"],
                            run_dir=st.session_state["run_dir"],
                            hooks=hooks,
                            sent_map=sent_map,
                        )
                    else:
                        st.warning("未找到源视频文件，已跳过钩子原声试听文件截取。")

                    rec_hook = next((h for h in hooks if h.get("recommended")), hooks[0])
                    st.session_state["selected_hook_id"] = rec_hook["id"]

                    rows = build_script_rows(
                        sentences=sentences,
                        mode="creative",
                        selected_hook=rec_hook,
                        body_indices=plan["body_indices"],
                        groups=plan["groups"],
                    )
                    _set_script_rows(rows)
                except Exception as exc:
                    st.error(f"生成开场钩子与精剪方案失败：{exc}")

    # ── Main Area Step 2: Audition & Choose Opening Hook (Mode A only) ──────
    if active_mode == "creative" and st.session_state["hooks"]:
        st.divider()
        st.subheader("Step 2 · 试听并勾选开场钩子")
        hooks: list[dict[str, Any]] = st.session_state["hooks"]
        audio_paths: dict[str, str] = st.session_state["hook_audio_paths"]

        cols = st.columns(len(hooks))
        for col, hook in zip(cols, hooks):
            h_id = hook["id"]
            h_indices = hook.get("indices", [])
            h_start, h_end, h_dur = _compute_segment_span(h_indices, sent_map)
            h_text = "".join(sent_map[i]["text"] for i in h_indices if i in sent_map)

            with col:
                with st.container(border=True):
                    badge = "🌟 AI 推荐 · " if hook.get("recommended") else ""
                    st.markdown(f"#### {badge}{hook.get('type', '开场钩子')}")
                    st.caption(
                        f"原视频 {format_mmss(h_start)}–{format_mmss(h_end)}（{h_dur:.1f}s · 编号 {h_indices}）"
                    )
                    st.markdown(f"**推荐理由**：{hook.get('reason', '—')}")
                    st.markdown(f"> {h_text}")

                    wav_path = audio_paths.get(h_id)
                    if wav_path and Path(wav_path).exists():
                        st.audio(Path(wav_path).read_bytes(), format="audio/wav")
                    else:
                        st.caption("（暂无原声试听音频）")

        radio_labels = [
            f"{'🌟 ' if h.get('recommended') else ''}方案 {idx + 1}：{h.get('type')}（编号 {h.get('indices')}）"
            for idx, h in enumerate(hooks)
        ]
        hook_ids = [h["id"] for h in hooks]
        cur_idx = (
            hook_ids.index(st.session_state["selected_hook_id"])
            if st.session_state["selected_hook_id"] in hook_ids
            else 0
        )

        chosen_radio = st.radio(
            "选择最终采用的开场钩子：",
            options=radio_labels,
            index=cur_idx,
            horizontal=True,
        )
        new_hook_id = hook_ids[radio_labels.index(chosen_radio)]
        if new_hook_id != st.session_state["selected_hook_id"]:
            st.session_state["selected_hook_id"] = new_hook_id
            chosen_hook = next(h for h in hooks if h["id"] == new_hook_id)
            rows = build_script_rows(
                sentences=sentences,
                mode="creative",
                selected_hook=chosen_hook,
                body_indices=st.session_state["body_indices"],
                groups=st.session_state["groups"],
            )
            _set_script_rows(rows)
            st.rerun()

    # ── Main Area Step 3: Editable Script Table ─────────────────────────────
    if st.session_state["script_df"] is not None:
        st.divider()
        st.subheader("Step 3 · 脚本微调表格")

        # Placeholder above the table, populated right after reading edited_df so metrics update with zero lag
        summary_box = st.container()

        editor_key = f"script_editor_{st.session_state['script_table_version']}"
        edited_df = st.data_editor(
            st.session_state["script_df"],
            key=editor_key,
            use_container_width=True,
            hide_index=True,
            row_height=82,
            num_rows="fixed",
            column_config={
                "保留": st.column_config.CheckboxColumn("保留", default=True, width="small"),
                "原始编号": st.column_config.NumberColumn("原始编号", disabled=True, width="small"),
                "所属模块": st.column_config.TextColumn("所属模块", disabled=True, width="medium"),
                "源时间": st.column_config.TextColumn("源时间", disabled=True, width="small"),
                "时长(s)": st.column_config.NumberColumn(
                    "时长(s)", format="%.2f", disabled=True, width="small"
                ),
                "口播参考": st.column_config.TextColumn("口播参考", disabled=True, width="large"),
            },
        )

        kept_df = edited_df[edited_df["保留"] == True]  # noqa: E712
        kept_indices = [int(x) for x in kept_df["原始编号"].tolist()]
        val_info = validate_selection(sentences, kept_indices, speed=speed)
        has_tokens = any(bool(s.get("tokens")) for s in sentences)
        intra_cuts: dict[int, dict[str, Any]] = st.session_state.get("intra_cuts", {})

        # ── Intra-sentence surgical cutter (Plan A: word-level filler & repeat removal) ──
        apply_intra_cuts = False
        if has_tokens:
            intra_col1, intra_col2 = st.columns([1.4, 2.6])
            with intra_col1:
                if st.button(
                    "✂️ AI 句内精抠（去“啊/嗯/呃”与句内重说）",
                    use_container_width=True,
                    help="基于字级时间戳精准定位句内重复重启（如同一句话开头说两遍）、卡壳和停顿处语气词。",
                ):
                    if not kept_indices:
                        st.warning("请至少保留 1 个句子再执行句内精抠。")
                    else:
                        with st.spinner("正在逐字定位句内重复重启、卡壳与停顿处语气词..."):
                            try:
                                kept_sents = [sent_map[i] for i in kept_indices if i in sent_map]
                                cuts = refine_intra_sentence_cuts(kept_sents)
                                st.session_state["intra_cuts"] = cuts
                                intra_cuts = cuts
                                if cuts:
                                    st.success(f"已完成句内精抠，共识别出 {len(cuts)} 句可精简杂质（见下方删除线预览）。")
                                else:
                                    st.info("当前选中句子已较干净，未发现需要句内删切的重复或语气词。")
                            except Exception as exc:
                                traceback.print_exc()
                                st.error(f"句内精抠失败：{exc}")
            with intra_col2:
                active_cuts = {i: intra_cuts[i] for i in kept_indices if i in intra_cuts}
                if active_cuts:
                    saved_raw = sum(c["saved_sec"] for c in active_cuts.values())
                    apply_intra_cuts = st.checkbox(
                        f"✅ 渲染时应用句内精抠（已优化 {len(active_cuts)} 句，预计额外剔除 {saved_raw:.1f}s 句内重复/语气词）",
                        value=True,
                    )
                else:
                    st.caption("点击左侧按钮，可对当前勾中的句子做字级“去重说 + 去语气词”手术级精修。")

            active_cuts = {i: intra_cuts[i] for i in kept_indices if i in intra_cuts}
            if active_cuts:
                with st.expander(
                    f"🔍 查看句内精抠对比预览（共 {len(active_cuts)} 句，删除线为将被抠掉的部分）",
                    expanded=True,
                ):
                    for idx_k in kept_indices:
                        if idx_k not in active_cuts:
                            continue
                        c = active_cuts[idx_k]
                        reasons_str = " / ".join(c.get("reasons", []))
                        st.markdown(
                            f"- `#{idx_k}`（省 {c['saved_sec']:.1f}s · *{reasons_str}*）：{c['preview_text']}"
                        )
        else:
            st.info(
                "💡 当前加载的是旧版转写缓存（不含字级时间戳）。如需使用「AI 句内精抠（去“啊/嗯/呃”与句内重说）」，"
                "请在左侧取消历史缓存重新转写一次即可自动采集字级时间戳（5 分钟片段仅需约 15–20 秒）。"
            )

        intra_saved_raw = (
            sum(intra_cuts[i]["saved_sec"] for i in kept_indices if i in intra_cuts)
            if apply_intra_cuts
            else 0.0
        )
        est_final_after_intra = max(0.0, round(val_info["final_duration"] - intra_saved_raw / speed, 1))

        with summary_box:
            # Count jump-cut transitions so the user can gauge flow smoothness at a glance
            jump_cuts = sum(
                1
                for prev_i, cur_i in zip(kept_indices, kept_indices[1:])
                if cur_i != prev_i + 1
            )
            intra_note = f"（含句内精抠省 {intra_saved_raw:.1f}s）" if intra_saved_raw > 0 else ""
            st.markdown(
                f"#### 📊 已选 **{val_info['selected_count']}** 句（跳剪 **{jump_cuts}** 处）  |  "
                f"预计成片时长 **{est_final_after_intra:.1f}s**（倍速 **{speed:.2g}×**，原声净时长 {val_info['raw_duration']:.1f}s{intra_note}）"
            )
            for warn in val_info["warnings"]:
                st.warning(f"⚠️ {warn}")

        dedup_dropped = st.session_state.get("dedup_dropped", [])
        if dedup_dropped:
            with st.expander(
                f"🧹 AI 二轮语义去重已自动剔除 {len(dedup_dropped)} 句重复/口水话（点击查看明细）",
                expanded=False,
            ):
                for item in dedup_dropped:
                    d_idx = int(item["index"])
                    d_txt = sent_map[d_idx]["text"] if d_idx in sent_map else ""
                    st.markdown(f"- `#{d_idx}` **{item.get('reason', '语义重复')}**：{d_txt}")

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            tighten_silence = st.checkbox(
                "✂️ 自动收紧句内长停顿（>0.45s 发呆空白压至 0.16s 干脆气口）",
                value=True,
                help="用 FFmpeg silencedetect 去掉主播看盘思考时的长沉默，显著提升短视频节奏紧凑度。",
            )
        with opt_col2:
            enable_jump_cut_zoom = st.checkbox(
                "🎥 跳剪自动微推（100% ↔ 108% 景别切换，缓解画面跳帧抽搐）",
                value=True,
                help="在大跨度跳剪处自动交替轻微景别推拉，视觉更自然克制。",
            )

        # ── Black-screen Typewriter Chapter Transitions ──────────────────────
        st.markdown("##### 🎞️ 章节黑屏打字机转场（每个主题后自动预告下一部分主题）")
        tr_btn_col1, tr_btn_col2, tr_btn_col3 = st.columns([1.4, 1.4, 1.2])
        with tr_btn_col1:
            if st.button(
                "✨ AI 自动生成转场主题",
                use_container_width=True,
                help="让 DeepSeek 按当前保留脚本自动划分主题，并生成克制电影感的黑屏打字机转场标题。",
            ):
                if len(kept_indices) < 2:
                    st.warning("至少保留 2 句才能生成主题转场。")
                else:
                    kept_row_objs = [
                        {
                            "index": int(r["原始编号"]),
                            "module": str(r["所属模块"]),
                            "text": str(r["口播参考"]),
                        }
                        for _, r in kept_df.iterrows()
                    ]
                    with st.spinner("正在调用 DeepSeek 自动划分章节并生成黑屏打字机转场主题..."):
                        try:
                            gen_trs = generate_chapter_transitions(
                                kept_row_objs,
                                topic=st.session_state.get("active_topic", ""),
                            )
                            _set_transitions(gen_trs)
                            st.success(f"已自动生成 {len(gen_trs)} 张黑屏打字机转场卡片，可在下方直接修改标题或开关。")
                        except Exception as exc:
                            traceback.print_exc()
                            st.error(f"生成转场主题失败：{exc}")
        with tr_btn_col2:
            if st.button(
                "⚡ 按当前「所属模块」快速生成",
                use_container_width=True,
                help="不调用 API，直接按表格中「所属模块」变化点生成转场卡片。",
            ):
                kept_row_objs = [
                    {
                        "index": int(r["原始编号"]),
                        "module": str(r["所属模块"]),
                        "text": str(r["口播参考"]),
                    }
                    for _, r in kept_df.iterrows()
                ]
                _set_transitions(build_transitions_from_modules(kept_row_objs))
        with tr_btn_col3:
            tr_with_sound = st.checkbox("🔊 打字机微音效", value=True)

        active_transitions: list[dict[str, Any]] = []
        if st.session_state["transitions_df"] is not None and len(st.session_state["transitions_df"]) > 0:
            edited_tr_df = st.data_editor(
                st.session_state["transitions_df"],
                key=f"transitions_editor_{st.session_state['transitions_version']}",
                use_container_width=True,
                hide_index=True,
                num_rows="dynamic",
                column_config={
                    "启用": st.column_config.CheckboxColumn("启用", default=True, width="small"),
                    "插在句前(#)": st.column_config.NumberColumn(
                        "插在句前(#)",
                        min_value=0,
                        step=1,
                        help="该转场卡片将插在这个原始句子编号之前，用来预告接下来的主题。",
                        width="small",
                    ),
                    "章节角标": st.column_config.TextColumn("章节角标", width="small"),
                    "转场标题（黑屏打字机展示）": st.column_config.TextColumn(
                        "转场标题（黑屏打字机展示）", width="large"
                    ),
                    "时长(s)": st.column_config.NumberColumn(
                        "时长(s)", min_value=0.8, max_value=5.0, step=0.2, format="%.1f", width="small"
                    ),
                },
            )
            for _, tr_r in edited_tr_df.iterrows():
                if not bool(tr_r.get("启用", True)):
                    continue
                if pd.isna(tr_r.get("插在句前(#)")) or not str(tr_r.get("转场标题（黑屏打字机展示）", "")).strip():
                    continue
                active_transitions.append(
                    {
                        "enabled": True,
                        "before_index": int(tr_r["插在句前(#)"]),
                        "tag": str(tr_r.get("章节角标") or "").strip(),
                        "title": str(tr_r["转场标题（黑屏打字机展示）"]).strip(),
                        "duration": float(tr_r.get("时长(s)") or 2.0),
                        "with_sound": tr_with_sound,
                    }
                )
        else:
            st.caption("（当前未添加转场卡片；点击「✨ AI 自动生成转场主题」即可在每个主题后自动插入黑屏打字机预告。）")

        detected_jy_root = detect_jianying_draft_root()
        jy_root_default = str(detected_jy_root) if detected_jy_root else ""
        jy_root_input = st.text_input(
            "剪映专业版草稿目录（留空则仅导出到 runs/ 目录，填入后一键同步进剪映草稿箱）",
            value=jy_root_default,
            placeholder="/Users/你的用户名/Movies/JianyingPro/User Data/Projects/com.lveditor.draft",
        )

        def _collect_export_payload() -> tuple[list[dict[str, Any]], list[tuple[float, float]], list[dict[str, Any]]]:
            r_segs: list[dict[str, Any]] = []
            f_gaps: list[tuple[float, float]] = []
            s_items: list[dict[str, Any]] = []
            for i in kept_indices:
                if i not in sent_map:
                    continue
                if apply_intra_cuts and i in intra_cuts:
                    c = intra_cuts[i]
                    k_spans = c["keep_spans"]
                    for ks, ke in k_spans:
                        r_segs.append({"start": float(ks), "end": float(ke), "sent_index": i})
                    f_gaps.extend(c["cut_spans"])
                    s_items.append(
                        {
                            "index": i,
                            "start": float(k_spans[0][0]),
                            "end": float(k_spans[-1][1]),
                            "text": str(c["cleaned_text"]),
                        }
                    )
                else:
                    s_obj = sent_map[i]
                    r_segs.append(
                        {
                            "start": float(s_obj["start"]),
                            "end": float(s_obj["end"]),
                            "sent_index": i,
                        }
                    )
                    s_items.append(
                        {
                            "index": i,
                            "start": float(s_obj["start"]),
                            "end": float(s_obj["end"]),
                            "text": str(s_obj["text"]),
                        }
                    )
            return r_segs, f_gaps, s_items

        act_col1, act_col2 = st.columns(2)
        with act_col1:
            export_jy_btn = st.button(
                "✂️ 导出剪映可编辑草稿（秒出 · 支持拖拉还原原片）",
                type="primary",
                use_container_width=True,
            )
        with act_col2:
            render_mp4_btn = st.button(
                "🎬 渲染 MP4 预览成片（同步导出 .srt 字幕）",
                use_container_width=True,
            )

        if export_jy_btn:
            if not kept_indices:
                st.error("请至少保留 1 个句子再导出。")
            elif not st.session_state["video_path"] or not Path(st.session_state["video_path"]).exists():
                st.error(f"找不到源视频文件：{st.session_state['video_path']}")
            else:
                render_segments, forbidden_gaps, script_items = _collect_export_payload()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                draft_name = f"AI切片_{Path(st.session_state['video_path']).stem[:24]}_{ts}"
                with st.spinner("正在生成剪映专业版可编辑草稿（含黑屏打字机转场）、FCPXML 与同步字幕..."):
                    try:
                        jy_res = export_jianying_project(
                            video_path=st.session_state["video_path"],
                            segments=render_segments,
                            out_dir=Path(st.session_state["run_dir"]) / "jianying_exports",
                            draft_name=draft_name,
                            speed=speed,
                            forbidden_gaps=forbidden_gaps,
                            tighten_silence=tighten_silence,
                            min_silence_sec=0.65,
                            enable_jump_cut_zoom=enable_jump_cut_zoom,
                            script_items=script_items,
                            transitions=active_transitions,
                            sync_to_jianying_root=jy_root_input.strip() or None,
                        )
                        st.session_state["jianying_result"] = jy_res
                    except Exception as exc:
                        traceback.print_exc()
                        st.error(f"导出剪映草稿失败：{exc}")

        if render_mp4_btn:
            if not kept_indices:
                st.error("请至少保留 1 个句子再渲染。")
            elif not st.session_state["video_path"] or not Path(st.session_state["video_path"]).exists():
                st.error(f"找不到源视频文件：{st.session_state['video_path']}")
            else:
                render_segments, forbidden_gaps, script_items = _collect_export_payload()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_mp4 = Path(st.session_state["run_dir"]) / f"slice_{ts}.mp4"
                render_bar = st.progress(0.0, text="正在准备 FFmpeg 渲染...")
                try:
                    def _render_cb(msg: str, pct: float) -> None:
                        render_bar.progress(min(1.0, max(0.0, pct)), text=msg)

                    res = assemble_video(
                        video_path=st.session_state["video_path"],
                        segments=render_segments,
                        out_mp4=out_mp4,
                        speed=speed,
                        forbidden_gaps=forbidden_gaps,
                        tighten_silence=tighten_silence,
                        enable_jump_cut_zoom=enable_jump_cut_zoom,
                        script_items=script_items,
                        transitions=active_transitions,
                        progress_callback=_render_cb,
                    )
                    st.session_state["render_result"] = res
                except Exception as exc:
                    traceback.print_exc()
                    render_bar.empty()
                    st.error(f"渲染成片失败：{exc}")

    # ── Main Area Step 4: Editable Jianying Draft + MP4 Preview & Export ────
    if st.session_state["jianying_result"] or st.session_state["render_result"]:
        st.divider()
        st.subheader("Step 4 · 可编辑草稿与成片导出")

    if st.session_state["jianying_result"]:
        jy = st.session_state["jianying_result"]
        tr_note = f" + **{jy.get('transition_count', 0)} 张黑屏打字机转场**" if jy.get("transition_count", 0) > 0 else ""
        st.success(
            f"✅ 剪映可编辑时间轴已导出：**{jy['clip_count']} 段独立无损切片**{tr_note} + "
            f"**{jy['subtitle_count']} 条可编辑字幕** · 预计时长 **{jy['timeline_duration']:.1f}s** · "
            f"静音收紧省时 {jy['silence_saved_sec']:.1f}s · 硬切微推 {jy['zoom_cut_count']} 处"
        )
        if jy.get("synced_draft_dir"):
            st.info(
                f"🚀 已自动同步到剪映专业版草稿箱：`{jy['synced_draft_dir']}`。"
                "重新打开（或刷新）剪映专业版，即可在首页草稿列表顶部看到该项目，**鼠标左右拖动任意片段边缘即可无损拉出更多原片或截短**！"
            )
        jy_c1, jy_c2 = st.columns(2)
        with jy_c1:
            st.markdown("**剪映原生草稿文件夹**")
            st.code(jy["draft_dir"], language="text")
            if st.button("📂 在 Finder 中打开剪映草稿目录", use_container_width=True):
                _open_in_finder(jy["draft_dir"])
        with jy_c2:
            st.markdown("**通用 FCPXML 时间轴（剪映「文件 → 导入 → 导入项目」兜底兼容）**")
            st.code(jy["fcpxml_path"], language="text")
            if jy.get("srt_path") and Path(jy["srt_path"]).exists():
                st.download_button(
                    label="📥 下载同步字幕 (.srt)",
                    data=Path(jy["srt_path"]).read_bytes(),
                    file_name=Path(jy["srt_path"]).name,
                    mime="text/plain",
                    key="dl_srt_jy",
                    use_container_width=True,
                )

    if st.session_state["render_result"]:
        res = st.session_state["render_result"]
        out_mp4 = res["out_mp4"]
        srt_path = res.get("srt_path", "")

        polish_notes = []
        if res.get("silence_saved_sec", 0.0) > 0:
            polish_notes.append(f"静音收紧省时 {res['silence_saved_sec']:.1f}s")
        if res.get("zoom_cut_count", 0) > 0:
            polish_notes.append(f"硬切微推 {res['zoom_cut_count']} 处")
        polish_str = f" · {' / '.join(polish_notes)}" if polish_notes else ""

        if res.get("ok"):
            st.success(
                f"✅ ffprobe 校验通过 · 编码器：`{res.get('encoder_used')}` · "
                f"实际时长：{res['actual_duration']:.2f}s（预期 {res['expected_duration']:.2f}s，误差 {res['diff_sec']:.2f}s）· "
                f"大小：{res['file_size_mb']:.2f} MB{polish_str}"
            )
        else:
            st.warning(
                f"⚠️ 渲染已完成，但 ffprobe 校验存在提醒：" + "；".join(res.get("warnings", []))
            )

        if res.get("batched"):
            st.caption(
                f"已自动启用分段无损合并模式（共 {res['segment_count']} 段，分为 {res['batch_count']} 批临时渲染后 concat 合并）。"
            )

        col_vid, col_info = st.columns([2, 1])
        with col_vid:
            if Path(out_mp4).exists():
                st.video(out_mp4)
        with col_info:
            st.markdown("**成片绝对路径 (.mp4)**")
            st.code(out_mp4, language="text")
            if st.button("📂 在 Finder 中打开所在文件夹", use_container_width=True):
                _open_in_finder(out_mp4)
            if srt_path and Path(srt_path).exists():
                st.markdown("**同步字幕文件 (.srt)**")
                st.code(srt_path, language="text")
                st.download_button(
                    label="📥 下载同步字幕 (.srt)",
                    data=Path(srt_path).read_bytes(),
                    file_name=Path(srt_path).name,
                    mime="text/plain",
                    use_container_width=True,
                )
            st.caption(
                "提示：可直接把成片与 .srt 字幕一起拖入剪映进行精修，或在 Finder 按 `⌘ + Shift + G` 粘贴路径直达文件。"
            )


if __name__ == "__main__":
    main()
