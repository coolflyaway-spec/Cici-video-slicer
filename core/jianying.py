"""Non-destructive NLE timeline exporter for Jianying Pro (剪映专业版 macOS) and FCPXML.

Exports every kept segment as an independent editable clip referencing the FULL
original video file (source_timerange + target_timerange), so users can drag clip
edges left/right inside Jianying Pro to reveal more original footage or trim tighter
without re-rendering. Includes synced editable subtitle track, speed, and 100%/108% zoom.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

from core.asr import get_media_duration
from core.editor import (
    DEFAULT_KEEP_BREATH_SEC,
    DEFAULT_MIN_SILENCE_SEC,
    DEFAULT_SILENCE_DB,
    DEFAULT_ZOOM_FACTOR,
    _probe_video_dimensions,
    _probe_video_fps,
    _split_subtitle_lines,
    export_synced_srt,
    plan_timeline_with_transitions,
    render_typewriter_transition_clip,
)

SEC_TO_US = 1_000_000

# Standard macOS Jianying Pro draft box locations
DEFAULT_MAC_JIANYING_DRAFTS = [
    Path.home() / "Movies" / "JianyingPro" / "User Data" / "Projects" / "com.lveditor.draft",
    Path.home() / "Movies" / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft",
]


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _parse_fps_float(fps_str: Optional[str], default: float = 30.0) -> float:
    if not fps_str:
        return default
    if "/" in fps_str:
        n_s, d_s = fps_str.split("/", 1)
        try:
            n, d = float(n_s), float(d_s)
            if d > 0 and 1.0 <= n / d <= 120.0:
                return round(n / d, 3)
        except ValueError:
            return default
    try:
        val = float(fps_str)
        return val if 1.0 <= val <= 120.0 else default
    except ValueError:
        return default


def detect_jianying_draft_root() -> Optional[Path]:
    """Return existing macOS Jianying Pro draft folder if present."""
    for p in DEFAULT_MAC_JIANYING_DRAFTS:
        if p.exists() and p.is_dir():
            return p
    return None


def _build_subtitle_cues(
    script_items: list[dict[str, Any]],
    rendered_segments: list[tuple[float, float]],
    speed: float,
    timeline_items: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Map script_items onto exact output timeline cues [(out_s, out_e, text)],
    accounting for any inserted chapter transition cards.
    """
    spd = max(0.5, float(speed))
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

    raw_cues: list[tuple[float, float, str]] = []
    search_start = 0

    for item in script_items:
        s_start = float(item["start"])
        s_end = float(item["end"])
        text = str(item.get("text", "")).strip()
        if not text or s_end <= s_start:
            continue

        matched: list[tuple[float, float]] = []
        first_idx: Optional[int] = None
        for idx in range(search_start, len(timeline)):
            seg = timeline[idx]
            ov_s = max(s_start, seg["src_s"])
            ov_e = min(s_end, seg["src_e"])
            if ov_e - ov_s > 0.03:
                if first_idx is None:
                    first_idx = idx
                matched.append(
                    (
                        seg["out_s"] + (ov_s - seg["src_s"]) / spd,
                        seg["out_s"] + (ov_e - seg["src_s"]) / spd,
                    )
                )
            elif first_idx is not None:
                break

        if not matched:
            for seg in timeline:
                ov_s = max(s_start, seg["src_s"])
                ov_e = min(s_end, seg["src_e"])
                if ov_e - ov_s > 0.03:
                    matched.append(
                        (
                            seg["out_s"] + (ov_s - seg["src_s"]) / spd,
                            seg["out_s"] + (ov_e - seg["src_s"]) / spd,
                        )
                    )
        elif first_idx is not None:
            search_start = first_idx

        if not matched:
            continue

        total_s, total_e = matched[0][0], matched[-1][1]
        if total_e - total_s < 0.12:
            continue

        lines = _split_subtitle_lines(text, max_chars=18)
        if not lines:
            continue
        total_chars = max(1, sum(len(ln) for ln in lines))
        t_cur = total_s
        span = total_e - total_s
        for ln in lines:
            dur = span * (len(ln) / total_chars)
            raw_cues.append((t_cur, t_cur + dur, ln))
            t_cur += dur

    # Enforce monotonic non-overlapping cues
    cues: list[dict[str, Any]] = []
    prev_end = 0.0
    for st, ed, txt in raw_cues:
        st = max(prev_end, st)
        ed = max(st + 0.15, ed)
        prev_end = ed
        cues.append({"start": st, "end": ed, "text": txt})
    return cues


def _clone_or_copy_file(src: Path, dst: Path) -> Path:
    """Fast APFS copy-on-write clone on macOS (0 extra disk space), falling back to copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    proc = subprocess.run(
        ["cp", "-c", str(src), str(dst)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and dst.exists():
        return dst
    shutil.copy2(src, dst)
    return dst


def _make_video_material(
    mat_id: str,
    file_name: str,
    resolved_media_path: str,
    duration_us: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    return {
        "audio_fade": None,
        "category_id": "",
        "category_name": "local",
        "check_flag": 63487,
        "crop": {
            "lower_left_x": 0.0,
            "lower_left_y": 1.0,
            "lower_right_x": 1.0,
            "lower_right_y": 1.0,
            "upper_left_x": 0.0,
            "upper_left_y": 0.0,
            "upper_right_x": 1.0,
            "upper_right_y": 0.0,
        },
        "crop_ratio": "free",
        "crop_scale": 1.0,
        "duration": duration_us,
        "extra_type_option": 0,
        "formula_id": "",
        "freeze": None,
        "has_audio": True,
        "height": height,
        "id": mat_id,
        "intensifies_audio_path": "",
        "intensifies_path": "",
        "is_ai_generate_content": False,
        "is_copyright": False,
        "is_text_edit_overdub": False,
        "is_unified_beauty_mode": False,
        "local_id": "",
        "local_material_id": mat_id,
        "material_id": mat_id,
        "material_name": file_name,
        "material_url": "",
        "matting": {
            "flag": 0,
            "has_use_quick_brush": False,
            "has_use_quick_eraser": False,
            "interactiveTime": [],
            "path": "",
            "strokes": [],
        },
        "media_path": "",
        "object_locked": None,
        "origin_material_id": "",
        "path": resolved_media_path,
        "picture_from": "none",
        "picture_set_category_id": "",
        "picture_set_category_name": "",
        "request_id": "",
        "reverse_intensifies_path": "",
        "reverse_path": "",
        "smart_motion": None,
        "source": 0,
        "source_platform": 0,
        "stable": {
            "matrix_path": "",
            "stable_level": 0,
            "time_range": {"duration": 0, "start": 0},
        },
        "team_id": "",
        "type": "video",
        "video_algorithm": {
            "algorithms": [],
            "deflicker": None,
            "motion_blur_config": None,
            "noise_reduction": None,
            "path": "",
            "quality_enhance": None,
            "time_range": None,
        },
        "width": width,
    }


def _build_jianying_draft_json(
    video_path: Path,
    video_duration_sec: float,
    width: int,
    height: int,
    fps: float,
    timeline_items: list[dict[str, Any]],
    speed: float,
    subtitle_cues: list[dict[str, Any]],
    embed_video_path: Optional[Path] = None,
    transition_media_paths: Optional[dict[int, Path]] = None,
) -> dict[str, Any]:
    """Construct Jianying Pro macOS compatible draft_content.json / draft_info.json
    supporting both speech clips (full source handles) and black-screen typewriter transitions.
    """
    draft_id = _uid()
    video_mat_id = _uid()
    src_dur_us = max(1, int(round(video_duration_sec * SEC_TO_US)))
    spd = max(0.5, float(speed))
    resolved_media_path = str((embed_video_path or video_path).resolve())

    videos_mat: list[dict[str, Any]] = [
        _make_video_material(
            mat_id=video_mat_id,
            file_name=video_path.name,
            resolved_media_path=resolved_media_path,
            duration_us=src_dur_us,
            width=width,
            height=height,
        )
    ]

    speeds_mat: list[dict[str, Any]] = []
    canvases_mat: list[dict[str, Any]] = []
    scm_mat: list[dict[str, Any]] = []
    vs_mat: list[dict[str, Any]] = []
    video_segments: list[dict[str, Any]] = []

    target_cursor_us = 0
    tr_counter = 0
    tr_paths = transition_media_paths or {}

    for item in timeline_items:
        speed_id = _uid()
        canvas_id = _uid()
        scm_id = _uid()
        vs_id = _uid()

        if item["kind"] == "transition":
            tr_path = tr_paths.get(tr_counter)
            tr_counter += 1
            if tr_path is None:
                continue
            tr_dur_us = max(40_000, int(round(float(item["duration"]) * SEC_TO_US)))
            tr_mat_id = _uid()
            videos_mat.append(
                _make_video_material(
                    mat_id=tr_mat_id,
                    file_name=tr_path.name,
                    resolved_media_path=str(tr_path.resolve()),
                    duration_us=tr_dur_us,
                    width=width,
                    height=height,
                )
            )
            seg_mat_id = tr_mat_id
            src_start_us = 0
            src_seg_dur_us = tr_dur_us
            tgt_dur_us = tr_dur_us
            seg_spd = 1.0
            z = 1.0
        else:
            s, e = float(item["src_start"]), float(item["src_end"])
            src_start_us = max(0, int(round(s * SEC_TO_US)))
            src_seg_dur_us = max(40_000, int(round((e - s) * SEC_TO_US)))
            if src_start_us + src_seg_dur_us > src_dur_us:
                src_seg_dur_us = max(40_000, src_dur_us - src_start_us)
            tgt_dur_us = max(40_000, int(round(src_seg_dur_us / spd)))
            seg_mat_id = video_mat_id
            seg_spd = spd
            z = float(item.get("zoom", 1.0))

        speeds_mat.append(
            {"curve_speed": None, "id": speed_id, "mode": 0, "speed": seg_spd, "type": "speed"}
        )
        canvases_mat.append(
            {
                "album_image": "",
                "blur": 0.0,
                "color": "",
                "id": canvas_id,
                "image": "",
                "image_id": "",
                "image_name": "",
                "source_platform": 0,
                "team_id": "",
                "type": "canvas_color",
            }
        )
        scm_mat.append(
            {
                "audio_channel_mapping": 0,
                "id": scm_id,
                "is_config_open": False,
                "type": "",
            }
        )
        vs_mat.append(
            {
                "choice": 0,
                "id": vs_id,
                "production_path": "",
                "time_range": None,
                "type": "vocal_separation",
            }
        )

        video_segments.append(
            {
                "caption_info": None,
                "cartoon": False,
                "clip": {
                    "alpha": 1.0,
                    "flip": {"horizontal": False, "vertical": False},
                    "rotation": 0.0,
                    "scale": {"x": z, "y": z},
                    "transform": {"x": 0.0, "y": 0.0},
                },
                "common_keyframes": [],
                "enable_adjust": True,
                "enable_color_correct_adjust": False,
                "enable_color_curves": True,
                "enable_color_match_adjust": False,
                "enable_color_wheels": True,
                "enable_lut": True,
                "enable_smart_color_adjust": False,
                "extra_material_refs": [speed_id, canvas_id, scm_id, vs_id],
                "group_id": "",
                "hdr_settings": {"intensity": 1.0, "mode": 1, "nits": 1000},
                "id": _uid(),
                "intensifies_audio": False,
                "is_placeholder": False,
                "is_tone_modify": False,
                "keyframe_refs": [],
                "last_nonzero_volume": 1.0,
                "material_id": seg_mat_id,
                "render_index": 0,
                "responsive_layout": {
                    "enable": False,
                    "horizontal_pos_layout": 0,
                    "size_layout": 0,
                    "target_follow": "",
                    "vertical_pos_layout": 0,
                },
                "reverse": False,
                "source_timerange": {
                    "duration": src_seg_dur_us,
                    "start": src_start_us,
                },
                "speed": seg_spd,
                "target_timerange": {
                    "duration": tgt_dur_us,
                    "start": target_cursor_us,
                },
                "template_id": "",
                "template_scene": "default",
                "track_attribute": 0,
                "track_render_index": 0,
                "uniform_scale": {"on": True, "value": 1.0},
                "visible": True,
                "volume": 1.0,
            }
        )
        target_cursor_us += tgt_dur_us

    # Build native editable text/subtitle track
    texts_mat: list[dict[str, Any]] = []
    text_segments: list[dict[str, Any]] = []
    for cue in subtitle_cues:
        txt = str(cue["text"]).strip()
        if not txt:
            continue
        t_start_us = max(0, int(round(cue["start"] * SEC_TO_US)))
        t_end_us = min(target_cursor_us, int(round(cue["end"] * SEC_TO_US)))
        t_dur_us = t_end_us - t_start_us
        if t_dur_us < 80_000:
            continue

        text_mat_id = _uid()
        content_obj = {
            "styles": [
                {
                    "fill": {
                        "alpha": 1.0,
                        "content": {
                            "render_type": "solid",
                            "solid": {"alpha": 1.0, "color": [1.0, 1.0, 1.0]},
                        },
                    },
                    "font": {"id": "", "path": ""},
                    "range": [0, len(txt)],
                    "size": 7.5,
                    "strokes": [
                        {
                            "content": {
                                "solid": {"alpha": 1.0, "color": [0.0, 0.0, 0.0]}
                            },
                            "width": 0.08,
                        }
                    ],
                }
            ],
            "text": txt,
        }
        texts_mat.append(
            {
                "add_type": 2,
                "alignment": 1,
                "background_alpha": 1.0,
                "background_color": "",
                "background_height": 0.14,
                "background_horizontal_offset": 0.0,
                "background_round_radius": 0.0,
                "background_style": 0,
                "background_vertical_offset": 0.0,
                "background_width": 0.14,
                "bold_width": 0.0,
                "border_alpha": 1.0,
                "border_color": "#000000",
                "border_width": 0.08,
                "check_flag": 7,
                "content": json.dumps(content_obj, ensure_ascii=False),
                "font_category_id": "",
                "font_category_name": "",
                "font_id": "",
                "font_name": "",
                "font_path": "",
                "font_resource_id": "",
                "font_size": 7.5,
                "font_source_platform": 0,
                "font_team_id": "",
                "font_title": "none",
                "font_url": "",
                "fonts": [],
                "force_apply_line_max_width": False,
                "global_alpha": 1.0,
                "group_id": "",
                "has_shadow": False,
                "id": text_mat_id,
                "initial_scale": 1.0,
                "is_rich_text": False,
                "italic_degree": 0,
                "ktv_color": "",
                "language": "",
                "layer_weight": 1,
                "letter_spacing": 0.0,
                "line_feed": 1,
                "line_max_width": 0.82,
                "line_spacing": 0.02,
                "name": "",
                "preset_category": "",
                "preset_category_id": "",
                "preset_has_set_alignment": False,
                "preset_id": "",
                "preset_index": 0,
                "preset_name": "",
                "recognize_task_id": "",
                "recognize_type": 0,
                "relevance_segment": [],
                "shadow_alpha": 0.9,
                "shadow_angle": -45.0,
                "shadow_color": "",
                "shadow_distance": 5.0,
                "shadow_point": {"x": 0.6363961030678928, "y": -0.6363961030678928},
                "shadow_smoothing": 0.45,
                "shape_clip_x": False,
                "shape_clip_y": False,
                "style_name": "",
                "sub_type": 0,
                "subtitle_keywords": None,
                "text_alpha": 1.0,
                "text_color": "#FFFFFF",
                "text_curve": None,
                "text_preset_resource_id": "",
                "text_size": 30,
                "text_to_audio_ids": [],
                "tts_auto_update": False,
                "type": "subtitle",
                "typesetting": 0,
                "underline": False,
                "underline_offset": 0.22,
                "underline_width": 0.05,
                "use_effect_default_color": True,
                "words": {"end_time": [], "start_time": [], "text": []},
            }
        )
        text_segments.append(
            {
                "caption_info": None,
                "cartoon": False,
                "clip": {
                    "alpha": 1.0,
                    "flip": {"horizontal": False, "vertical": False},
                    "rotation": 0.0,
                    "scale": {"x": 1.0, "y": 1.0},
                    "transform": {"x": 0.0, "y": -0.72},
                },
                "common_keyframes": [],
                "enable_adjust": False,
                "enable_color_correct_adjust": False,
                "enable_color_curves": True,
                "enable_color_match_adjust": False,
                "enable_color_wheels": True,
                "enable_lut": False,
                "enable_smart_color_adjust": False,
                "extra_material_refs": [],
                "group_id": "",
                "hdr_settings": None,
                "id": _uid(),
                "intensifies_audio": False,
                "is_placeholder": False,
                "is_tone_modify": False,
                "keyframe_refs": [],
                "last_nonzero_volume": 1.0,
                "material_id": text_mat_id,
                "render_index": 14000,
                "responsive_layout": {
                    "enable": False,
                    "horizontal_pos_layout": 0,
                    "size_layout": 0,
                    "target_follow": "",
                    "vertical_pos_layout": 0,
                },
                "reverse": False,
                "source_timerange": None,
                "speed": 1.0,
                "target_timerange": {
                    "duration": t_dur_us,
                    "start": t_start_us,
                },
                "template_id": "",
                "template_scene": "default",
                "track_attribute": 0,
                "track_render_index": 0,
                "uniform_scale": {"on": True, "value": 1.0},
                "visible": True,
                "volume": 1.0,
            }
        )

    tracks: list[dict[str, Any]] = [
        {
            "attribute": 0,
            "flag": 0,
            "id": _uid(),
            "is_default_name": True,
            "name": "",
            "segments": video_segments,
            "type": "video",
        }
    ]
    if text_segments:
        tracks.append(
            {
                "attribute": 0,
                "flag": 0,
                "id": _uid(),
                "is_default_name": True,
                "name": "",
                "segments": text_segments,
                "type": "text",
            }
        )

    return {
        "canvas_config": {"height": height, "ratio": "original", "width": width},
        "color_space": 0,
        "config": {
            "adjust_max_index": 1,
            "attachment_info": [],
            "combination_max_index": 1,
            "export_range": None,
            "extract_audio_last_index": 1,
            "lyrics_recognition_id": "",
            "lyrics_sync": True,
            "lyrics_taskinfo": [],
            "maintrack_adsorb": True,
            "material_save_mode": 0,
            "multi_language_current": "none",
            "multi_language_list": [],
            "multi_language_main": "none",
            "multi_language_mode": "none",
            "original_sound_last_index": 1,
            "record_audio_last_index": 1,
            "sticker_max_index": 1,
            "subtitle_keywords_config": None,
            "subtitle_recognition_id": "",
            "subtitle_sync": True,
            "subtitle_taskinfo": [],
            "system_font_list": [],
            "video_mute": False,
            "zoom_info_params": None,
        },
        "cover": None,
        "create_time": 0,
        "duration": target_cursor_us,
        "extra_info": None,
        "fps": fps,
        "free_render_index_mode_on": False,
        "group_container": None,
        "id": draft_id,
        "keyframe_graph_list": [],
        "keyframes": {
            "adjusts": [],
            "audios": [],
            "effects": [],
            "filters": [],
            "handwrites": [],
            "stickers": [],
            "texts": [],
            "videos": [],
        },
        "last_modified_platform": {
            "app_id": 3704,
            "app_source": "lv",
            "app_version": "5.9.0",
            "device_id": "",
            "hard_disk_id": "",
            "mac_address": "",
            "os": "mac",
            "os_version": "14.0",
        },
        "materials": {
            "ai_translates": [],
            "audio_balances": [],
            "audio_effects": [],
            "audio_fades": [],
            "audio_track_indexes": [],
            "audios": [],
            "beats": [],
            "canvases": canvases_mat,
            "chromas": [],
            "color_curves": [],
            "digital_humans": [],
            "drafts": [],
            "effects": [],
            "flowers": [],
            "green_screens": [],
            "handwrites": [],
            "hsl": [],
            "images": [],
            "log_color_wheels": [],
            "loudnesses": [],
            "manual_deformations": [],
            "masks": [],
            "material_animations": [],
            "material_colors": [],
            "multi_language_refs": [],
            "placeholders": [],
            "plugin_effects": [],
            "primary_color_wheels": [],
            "realtime_denoises": [],
            "shapes": [],
            "smart_crops": [],
            "smart_relights": [],
            "sound_channel_mappings": scm_mat,
            "speeds": speeds_mat,
            "stickers": [],
            "tail_leaders": [],
            "text_templates": [],
            "texts": texts_mat,
            "transitions": [],
            "video_effects": [],
            "video_trackings": [],
            "videos": videos_mat,
            "vocal_beautifys": [],
            "vocal_separations": vs_mat,
        },
        "mutable_config": None,
        "name": "",
        "new_version": "110.0.0",
        "platform": {
            "app_id": 3704,
            "app_source": "lv",
            "app_version": "5.9.0",
            "device_id": "",
            "hard_disk_id": "",
            "mac_address": "",
            "os": "mac",
            "os_version": "14.0",
        },
        "relationships": [],
        "render_index_track_mode_on": False,
        "retouch_cover": None,
        "source": "default",
        "static_cover_image_path": "",
        "tracks": tracks,
        "update_time": 0,
        "version": 360000,
    }


def _build_jianying_meta_info(
    draft_dir: Path,
    draft_name: str,
    draft_id: str,
    videos_mat: list[dict[str, Any]],
    duration_us: int,
    video_path: Path,
) -> dict[str, Any]:
    now_us = int(time.time() * SEC_TO_US)
    now_s = int(time.time())
    mat_entries = []
    for vm in videos_mat:
        mat_entries.append(
            {
                "create_time": now_s,
                "duration": int(vm["duration"]),
                "extra_info": vm["material_name"],
                "file_Path": vm["path"],
                "height": int(vm["height"]),
                "id": vm["id"],
                "import_time": now_s,
                "import_time_ms": now_s * 1000,
                "item_source": 1,
                "md5": "",
                "metetype": "video",
                "roughcut_time_range": {"duration": -1, "start": -1},
                "sub_time_range": {"duration": -1, "start": -1},
                "type": 0,
                "width": int(vm["width"]),
            }
        )
    return {
        "cloud_package_completed_time": "",
        "draft_cloud_capcut_purchase_info": "",
        "draft_cloud_last_action_download": False,
        "draft_cloud_materials": [],
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": "",
        "draft_deeplink_url": "",
        "draft_enterprise_info": {
            "draft_enterprise_extra": "",
            "draft_enterprise_id": "",
            "draft_enterprise_name": "",
            "enterprise_material": [],
        },
        "draft_fold_path": str(draft_dir.resolve()),
        "draft_id": draft_id,
        "draft_is_ai_packaging_used": False,
        "draft_is_ai_shorts": False,
        "draft_is_ai_translate": False,
        "draft_is_article_video_draft": False,
        "draft_is_from_deeplink": "false",
        "draft_is_invisible": False,
        "draft_materials": [{"type": 0, "value": mat_entries}],
        "draft_materials_copied_info": [],
        "draft_name": draft_name,
        "draft_new_version": "",
        "draft_removable_storage_device": "",
        "draft_root_path": str(draft_dir.parent.resolve()),
        "draft_segment_extra_info": [],
        "draft_timeline_materials_size_": video_path.stat().st_size if video_path.exists() else 0,
        "draft_type": "",
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_modified": 0,
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_duration": duration_us,
    }


def _rational_time(seconds: float, fps_num: int, fps_den: int) -> str:
    """Convert seconds to exact frame-aligned FCPXML rational time string."""
    frames = max(0, int(round(seconds * fps_num / fps_den)))
    if frames == 0:
        return "0s"
    frac = Fraction(frames * fps_den, fps_num)
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


def export_fcpxml(
    video_path: Path,
    video_duration_sec: float,
    width: int,
    height: int,
    fps: float,
    timeline_items: list[dict[str, Any]],
    speed: float,
    project_name: str,
    out_fcpxml: Path,
    transition_media_paths: Optional[dict[int, Path]] = None,
) -> Path:
    """Export standard Apple FCPXML v1.9 (compatible with Jianying Pro Import, FCP, DaVinci, Premiere)."""
    fps_int = max(1, int(round(fps)))
    fps_num, fps_den = fps_int, 1
    frame_dur = f"{fps_den}/{fps_num}s"
    spd = max(0.5, float(speed))
    asset_uri = video_path.resolve().as_uri()
    asset_dur = _rational_time(video_duration_sec, fps_num, fps_den)
    tr_paths = transition_media_paths or {}

    fcpxml = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{width}x{height}p{fps_int}",
        frameDuration=frame_dur,
        width=str(width),
        height=str(height),
    )
    asset = ET.SubElement(
        resources,
        "asset",
        id="r2",
        name=video_path.name,
        start="0s",
        duration=asset_dur,
        hasVideo="1",
        format="r1",
        hasAudio="1",
        audioSources="1",
        audioChannels="2",
        audioRate="48000",
    )
    ET.SubElement(asset, "media-rep", kind="original-media", src=asset_uri)

    # Register each rendered transition clip as its own FCPXML asset
    tr_asset_ids: dict[int, str] = {}
    tr_idx = 0
    for it in timeline_items:
        if it["kind"] == "transition":
            tp = tr_paths.get(tr_idx)
            if tp and tp.exists():
                rid = f"r_tr_{tr_idx + 1}"
                tr_asset_ids[tr_idx] = rid
                ta = ET.SubElement(
                    resources,
                    "asset",
                    id=rid,
                    name=tp.name,
                    start="0s",
                    duration=_rational_time(float(it["duration"]), fps_num, fps_den),
                    hasVideo="1",
                    format="r1",
                    hasAudio="1",
                    audioSources="1",
                    audioChannels="2",
                    audioRate="48000",
                )
                ET.SubElement(ta, "media-rep", kind="original-media", src=tp.resolve().as_uri())
            tr_idx += 1

    lib = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(lib, "event", name=project_name)
    project = ET.SubElement(event, "project", name=project_name)

    total_out_sec = sum(float(it["out_end"]) - float(it["out_start"]) for it in timeline_items)
    seq = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=_rational_time(total_out_sec, fps_num, fps_den),
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(seq, "spine")

    offset_sec = 0.0
    clip_no = 0
    tr_idx = 0
    for it in timeline_items:
        if it["kind"] == "transition":
            rid = tr_asset_ids.get(tr_idx)
            tr_idx += 1
            if not rid:
                continue
            out_dur = max(1.0 / fps_int, float(it["duration"]))
            ET.SubElement(
                spine,
                "asset-clip",
                ref=rid,
                name=f"Transition_{tr_idx:02d}_{it.get('title', '')}",
                offset=_rational_time(offset_sec, fps_num, fps_den),
                start="0s",
                duration=_rational_time(out_dur, fps_num, fps_den),
                format="r1",
                tcFormat="NDF",
            )
            offset_sec += out_dur
            continue

        clip_no += 1
        s, e = float(it["src_start"]), float(it["src_end"])
        src_dur = max(1.0 / fps_int, e - s)
        out_dur = max(1.0 / fps_int, src_dur / spd)
        clip = ET.SubElement(
            spine,
            "asset-clip",
            ref="r2",
            name=f"Clip_{clip_no:03d}",
            offset=_rational_time(offset_sec, fps_num, fps_den),
            start=_rational_time(s, fps_num, fps_den),
            duration=_rational_time(out_dur, fps_num, fps_den),
            format="r1",
            tcFormat="NDF",
        )
        z = float(it.get("zoom", 1.0))
        if abs(z - 1.0) > 1e-3:
            ET.SubElement(clip, "adjust-transform", scale=f"{z:.3f} {z:.3f}")
        if abs(spd - 1.0) > 1e-3:
            tmap = ET.SubElement(clip, "timeMap")
            ET.SubElement(tmap, "timept", time="0s", value="0s", interp="linear")
            ET.SubElement(
                tmap,
                "timept",
                time=_rational_time(out_dur, fps_num, fps_den),
                value=_rational_time(src_dur, fps_num, fps_den),
                interp="linear",
            )
        offset_sec += out_dur

    ET.indent(fcpxml, space="  ")
    out_fcpxml.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = ET.tostring(fcpxml, encoding="utf-8", xml_declaration=True)
    doctype = b'<!DOCTYPE fcpxml>\n'
    first_nl = xml_bytes.find(b"\n") + 1
    out_fcpxml.write_bytes(xml_bytes[:first_nl] + doctype + xml_bytes[first_nl:])
    return out_fcpxml


def export_jianying_project(
    video_path: str | Path,
    segments: list[Any],
    out_dir: str | Path,
    draft_name: str,
    speed: float = 1.0,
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
    sync_to_jianying_root: Optional[str | Path] = None,
    planned_jianying_root: Optional[str | Path] = None,
    embed_source_media: bool = True,
) -> dict[str, Any]:
    """Export a complete non-destructive Jianying Pro draft folder + FCPXML + SRT,
    including optional black-screen typewriter chapter transition cards.

    Every speech clip points to the original full video file inside Resources/ so users
    can drag handles left/right inside Jianying Pro without triggering Relink Media.
    """
    vpath = Path(video_path).resolve()
    if not vpath.exists():
        raise FileNotFoundError(f"源视频不存在: {vpath}")

    dims = _probe_video_dimensions(vpath) or (1080, 1920)
    width, height = dims
    fps_str = _probe_video_fps(vpath)
    fps = _parse_fps_float(fps_str, default=30.0)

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
    media_dur = plan["media_duration"]
    silence_saved_sec = plan["silence_saved_sec"]
    zoom_cut_count = plan["zoom_cut_count"]
    transition_count = plan["transition_count"]
    if not clean_segs:
        raise ValueError("没有可导出的有效片段。")

    subtitle_cues = (
        _build_subtitle_cues(script_items, clean_segs, speed=speed, timeline_items=timeline_items)
        if script_items
        else []
    )

    safe_name = "".join(c if (c.isalnum() or c in "-_ ") else "_" for c in draft_name).strip() or "AI切片草稿"
    draft_dir = Path(out_dir) / safe_name
    draft_dir.mkdir(parents=True, exist_ok=True)
    res_dir = draft_dir / "Resources"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Embed source video inside <draft_dir>/Resources/ so Jianying Pro sandbox reads it natively
    local_embedded_media: Optional[Path] = None
    if embed_source_media:
        local_embedded_media = _clone_or_copy_file(vpath, res_dir / vpath.name)

    # Render each black-screen typewriter transition clip directly into <draft_dir>/Resources/
    local_tr_paths: dict[int, Path] = {}
    tr_idx = 0
    tr_encoder = "h264_videotoolbox"
    for it in timeline_items:
        if it["kind"] == "transition":
            tr_file = res_dir / f"transition_{tr_idx + 1:02d}.mp4"
            _, tr_encoder = render_typewriter_transition_clip(
                title=it["title"],
                out_mp4=tr_file,
                width=width,
                height=height,
                fps=fps,
                duration=float(it["duration"]),
                tag=str(it.get("tag", "")),
                with_sound=bool(it.get("with_sound", True)),
                preferred_encoder=tr_encoder,
                target_fps_str=fps_str,
            )
            local_tr_paths[tr_idx] = tr_file
            tr_idx += 1

    def _write_draft_files(
        target_dir: Path,
        media_ref_path: Path,
        tr_ref_paths: dict[int, Path],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        d_json = _build_jianying_draft_json(
            video_path=vpath,
            video_duration_sec=media_dur,
            width=width,
            height=height,
            fps=fps,
            timeline_items=timeline_items,
            speed=speed,
            subtitle_cues=subtitle_cues,
            embed_video_path=media_ref_path,
            transition_media_paths=tr_ref_paths,
        )
        m_json = _build_jianying_meta_info(
            draft_dir=target_dir,
            draft_name=safe_name,
            draft_id=d_json["id"],
            videos_mat=d_json["materials"]["videos"],
            duration_us=d_json["duration"],
            video_path=vpath,
        )
        content_s = json.dumps(d_json, ensure_ascii=False, indent=2)
        (target_dir / "draft_content.json").write_text(content_s, encoding="utf-8")
        (target_dir / "draft_info.json").write_text(content_s, encoding="utf-8")
        (target_dir / "draft_meta_info.json").write_text(
            json.dumps(m_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for aux_name, aux_val in (
            ("draft_agency_config.json", {"marterials": None, "use_converter": False, "video_resolution": 720}),
            ("draft_biz_config.json", {}),
            ("draft_virtual_store.json", {"draft_materials": [], "draft_virtual_store": []}),
            ("attachment_pc_common.json", {}),
        ):
            (target_dir / aux_name).write_text(
                json.dumps(aux_val, ensure_ascii=False), encoding="utf-8"
            )
        return d_json, m_json

    # Determine where Jianying Pro will actually read this draft from
    if planned_jianying_root and embed_source_media:
        planned_dir = Path(os.path.expanduser(str(planned_jianying_root).strip())) / safe_name
        planned_media = planned_dir / "Resources" / vpath.name
        planned_trs = {k: planned_dir / "Resources" / p.name for k, p in local_tr_paths.items()}
        draft_json, _ = _write_draft_files(draft_dir, planned_media, planned_trs)
        meta_fix = json.loads((draft_dir / "draft_meta_info.json").read_text(encoding="utf-8"))
        meta_fix["draft_fold_path"] = str(planned_dir)
        meta_fix["draft_root_path"] = str(planned_dir.parent)
        (draft_dir / "draft_meta_info.json").write_text(
            json.dumps(meta_fix, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        draft_json, _ = _write_draft_files(draft_dir, local_embedded_media or vpath, local_tr_paths)

    total_dur_us = draft_json["duration"]

    # Export companion FCPXML (100% open standard backup for Jianying Pro Import / FCP / DaVinci)
    fcpxml_path = Path(out_dir) / f"{safe_name}.fcpxml"
    export_fcpxml(
        video_path=vpath,
        video_duration_sec=media_dur,
        width=width,
        height=height,
        fps=fps,
        timeline_items=timeline_items,
        speed=speed,
        project_name=safe_name,
        out_fcpxml=fcpxml_path,
        transition_media_paths=local_tr_paths,
    )

    # Export companion .srt
    srt_path_str = ""
    if script_items:
        srt_file = export_synced_srt(
            script_items=script_items,
            rendered_segments=clean_segs,
            speed=speed,
            out_srt=Path(out_dir) / f"{safe_name}.srt",
            timeline_items=timeline_items,
        )
        srt_path_str = str(srt_file.resolve())

    # Optionally sync straight into macOS Jianying Pro Drafts directory with self-contained Resources/
    synced_draft_dir = ""
    if sync_to_jianying_root:
        jy_root = Path(os.path.expanduser(str(sync_to_jianying_root).strip()))
        if jy_root.exists() and jy_root.is_dir():
            target_dir = jy_root / safe_name
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_res = target_dir / "Resources"
            target_res.mkdir(parents=True, exist_ok=True)
            synced_media = (
                _clone_or_copy_file(vpath, target_res / vpath.name)
                if embed_source_media
                else vpath
            )
            synced_trs: dict[int, Path] = {}
            for k, p in local_tr_paths.items():
                synced_trs[k] = _clone_or_copy_file(p, target_res / p.name)
            _write_draft_files(target_dir, synced_media, synced_trs)
            synced_draft_dir = str(target_dir.resolve())

    return {
        "ok": True,
        "draft_name": safe_name,
        "draft_dir": str(draft_dir.resolve()),
        "synced_draft_dir": synced_draft_dir,
        "fcpxml_path": str(fcpxml_path.resolve()),
        "srt_path": srt_path_str,
        "clip_count": len(clean_segs),
        "transition_count": transition_count,
        "subtitle_count": len(subtitle_cues),
        "timeline_duration": round(total_dur_us / SEC_TO_US, 2),
        "silence_saved_sec": silence_saved_sec,
        "zoom_cut_count": zoom_cut_count,
        "width": width,
        "height": height,
        "fps": fps,
    }
