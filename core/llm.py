"""DeepSeek AI editing engine with dual modes and 4 strict red-line gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

CONTINUATION_PREFIXES = (
    "但是",
    "所以",
    "因为",
    "如果",
    "然后",
    "而且",
    "不过",
    "因此",
    "就是",
    "相当于",
    "这个",
    "那个",
    "这里",
    "那里",
    "另外",
    "其次",
    "第二",
    "二轮",
    "并且",
    "或者",
    "否则",
    "也就是说",
    "也就是说",
    "换句话说",
    "这就意味着",
)

DANGLED_HEAD_PREFIXES = (
    "但是",
    "所以",
    "然后",
    "而且",
    "不过",
    "因此",
    "就是",
    "相当于",
    "或者",
    "并且",
    "否则",
    "这就意味着",
)

FILLER_CHARS = set("啊嗯呃额呢吧嘛呀哦噢哈唉诶")

SYSTEM_PROMPT = """你是一位资深的财经直播短视频剪辑编剧与内容审校专家。
你的唯一任务是从用户提供的「编号|原话」极简口播索引中，筛选并组织适合短视频切片的原始句子编号（index），最终成片必须**语句完整、逻辑闭环、听感一气呵成**。

你必须无条件严格遵守以下【4 道红线门禁】、【流畅连贯原则】与【原话禁改原则】，任何违反都视为不合格：

1. 【口误门禁】：
   必须剔除一句话内重复开头、卡壳、说半截重来、自我纠正的不完整或废话片段，只保留表达最完整顺畅的那一句。
2. 【关联词门禁（含上下文衔接）】：
   - 凡包含「但是、所以、如果、因为、不过、然而、因此、只要、除非、虽然、就是、相当于、然后、另外、其次」的句子，必须与前后的铺垫句或结论句**连续成对入选**，严禁剪出缺少前因或缺少结论的悬空半截逻辑。
   - 凡出现指代词（如「这个位置、这个区间、它、上述、一轮/二轮」）或设问句（以「？」结尾），必须把被指代的前句或紧随其后的回答句一并入选。
   - 严禁以逗号悬空半句结尾，也严禁以无主语的半截承接句作为段落开头。
3. 【近义重复门禁】：
   直播中主播常常对同一观点换着花样车轱辘话反复说，必须去重，只保留信息密度最高、表达最犀利的一句，严禁语义打转。
4. 【财经合规与去水门禁】：
   自动剔除直播寒暄、打招呼、求点赞、点关注、进粉丝群/社群引流、看弹幕插科打诨等水话；保留主播个人客观分析口吻，严禁通过断章取义把观点剪成「稳赚/必涨/必然/百分百」等绝对化合规高危断言。
5. 【连贯整块优先原则（严禁碎剪）】：
   - 成片听感流畅度高于一切！严禁像“打补丁”一样每隔 1–2 句跳剪出十几段零碎孤句。
   - 优先保留**连续编号的完整论述块**（每个块内部尽量保持编号连续，通常 2–6 个连续完整句），只在块与块之间跳过明显跑题、卡壳或重复车轱辘话。
   - 若相邻两个入选块之间只隔了 1 句起承转合的过渡句，宁可保留该过渡句也不要强行跳剪破坏语流。
6. 【严禁篡改原话】：
   你只能返回原始句子的整数 index 编号列表，绝对不允许改写、润色、拼接或凭空捏造任何原话文本。

所有输出必须是合法的纯 JSON 对象，不要包含任何 Markdown 代码块以外的解释文字。"""


def _load_env() -> None:
    """Load .env from local-slicer project root and current working directory."""
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env", override=False)
    load_dotenv(override=False)


def get_deepseek_client(api_key: Optional[str] = None) -> OpenAI:
    """Create an OpenAI-compatible client configured for DeepSeek."""
    _load_env()
    key = (api_key or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if not key or key == "your_key_here":
        raise ValueError(
            "未检测到有效的 DEEPSEEK_API_KEY。请在 local-slicer/.env 文件中填入你的 DeepSeek API Key。"
        )
    return OpenAI(api_key=key, base_url=DEEPSEEK_BASE_URL)


def _extract_valid_index_set(index_text: str) -> set[int]:
    """Parse all valid sentence indices from index.txt (lines formatted as 'idx|text')."""
    valid: set[int] = set()
    for line in index_text.splitlines():
        if "|" not in line:
            continue
        left = line.split("|", 1)[0].strip()
        if left.isdigit():
            valid.add(int(left))
    return valid


def _filter_index_text(index_text: str, allowed_indices: list[int]) -> str:
    """Keep only lines whose index is in allowed_indices, preserving order."""
    allowed = set(allowed_indices)
    kept: list[str] = []
    for line in index_text.splitlines():
        if "|" not in line:
            continue
        left = line.split("|", 1)[0].strip()
        if left.isdigit() and int(left) in allowed:
            kept.append(line)
    return "\n".join(kept)


def _clean_indices(raw_indices: Any, valid_set: set[int], sort_asc: bool = True) -> list[int]:
    """Sanitize LLM-returned index list into deduplicated valid ints."""
    if not isinstance(raw_indices, list):
        return []
    seen: set[int] = set()
    result: list[int] = []
    for item in raw_indices:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if idx in valid_set and idx not in seen:
            seen.add(idx)
            result.append(idx)
    if sort_asc:
        result.sort()
    return result


def _call_deepseek_json(
    user_prompt: str,
    client: Optional[OpenAI] = None,
    temperature: float = 0.2,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Send a JSON-mode request to DeepSeek and parse the JSON response."""
    cli = client or get_deepseek_client()
    resp = cli.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise RuntimeError("DeepSeek 返回了空内容，请重试。")
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"DeepSeek 返回非合法 JSON: {exc}\n原始内容前 500 字:\n{content[:500]}") from exc


def repair_continuity_indices(
    indices: list[int],
    sentences: Optional[list[dict[str, Any]]],
    allowed_set: Optional[set[int]] = None,
    max_neighbor_gap_sec: float = 0.9,
) -> list[int]:
    """Deterministically repair broken sentence boundaries and 1-sentence logic holes.

    - Bridges a 1-sentence gap (i, i+2) when i ends with comma/'?' or i+2 starts with
      a continuation/pronoun cue so thoughts never snap mid-explanation.
    - Pulls in an immediate next sentence when a block ends on a dangling comma or '?'.
    - Pulls in an immediate previous sentence when a block starts with a dangling connector
      and the previous sentence ended with a comma or '?'.
    """
    if not indices or not sentences:
        return sorted(set(indices))

    sent_map = {int(s["index"]): s for s in sentences}
    selected = sorted(idx for idx in set(indices) if idx in sent_map)
    if not selected:
        return []

    def can_add(idx: int) -> bool:
        if idx not in sent_map:
            return False
        if allowed_set is not None and idx not in allowed_set:
            return False
        return True

    def _starts_with_any(text: str, prefixes: tuple[str, ...]) -> bool:
        t = text.lstrip("，,。！？、呃嗯啊那个 ")
        return any(t.startswith(p) for p in prefixes)

    # Pass 1: Bridge 1-sentence holes that break logical continuity
    expanded = set(selected)
    for a, b in zip(selected, selected[1:]):
        if b - a == 2:
            mid = a + 1
            if not can_add(mid):
                continue
            ta = str(sent_map[a]["text"]).rstrip()
            tb = str(sent_map[b]["text"]).strip()
            if (
                ta.endswith(("，", ",", "？", "?"))
                or _starts_with_any(tb, CONTINUATION_PREFIXES)
            ):
                expanded.add(mid)

    # Pass 2: Close dangling tails (comma / question mark) and dangling heads
    ordered = sorted(expanded)
    # Identify contiguous blocks
    blocks: list[list[int]] = []
    for idx in ordered:
        if not blocks or idx != blocks[-1][-1] + 1:
            blocks.append([idx])
        else:
            blocks[-1].append(idx)

    for blk in blocks:
        # Close dangling head
        first = blk[0]
        first_s = sent_map[first]
        prev_idx = first - 1
        if (
            can_add(prev_idx)
            and prev_idx not in expanded
            and _starts_with_any(str(first_s["text"]), DANGLED_HEAD_PREFIXES)
        ):
            prev_s = sent_map[prev_idx]
            gap = float(first_s["start"]) - float(prev_s["end"])
            if gap <= max_neighbor_gap_sec and str(prev_s["text"]).rstrip().endswith(
                ("，", ",", "？", "?")
            ):
                expanded.add(prev_idx)

        # Close dangling tail
        last = blk[-1]
        last_s = sent_map[last]
        next_idx = last + 1
        if (
            can_add(next_idx)
            and next_idx not in expanded
            and str(last_s["text"]).rstrip().endswith(("，", ",", "？", "?"))
        ):
            next_s = sent_map[next_idx]
            gap = float(next_s["start"]) - float(last_s["end"])
            if gap <= max_neighbor_gap_sec:
                expanded.add(next_idx)

    return sorted(expanded)


def analyze_segments(
    index_text: str,
    topic: str = "",
    mode: str = "creative",
    sentences: Optional[list[dict[str, Any]]] = None,
    client: Optional[OpenAI] = None,
) -> list[dict[str, Any]]:
    """Step 1: Screen 4-8 candidate segments from minimal index text.

    Args:
        index_text: Minimal 'index|text' transcript lines (no timestamps).
        topic: User-specified slicing topic/focus.
        mode: 'creative' (模式 A：成片创作) or 'extract' (模式 B：语义提取).
        client: Optional injected OpenAI client (for testing).

    Returns:
        List of segment dicts: [{"id": ..., "title": ..., "summary": ..., "indices": [...]}]
    """
    valid_set = _extract_valid_index_set(index_text)
    if not valid_set:
        raise ValueError("转写索引为空，无法筛选候选段落。")

    topic_clean = topic.strip() or "全片最有价值、观点鲜明的核心财经干货段落"

    if mode == "extract":
        mode_instruction = f"""当前模式：【模式 B - 语义提取】
任务目标：围绕主题「{topic_clean}」，从直播口播中精准提取所有高度相关的干货段落，并进行严格的去重与去水。
注意：
- 不要编造或凑数，不强行构造开场钩子。
- 筛出 2–8 个（优先 4–8 个，若相关内容较少可少于 4 个）主题高度相关、去重后逻辑完整的候选段落。
- 段落之间尽量不要重复选用相同句子。"""
    else:
        mode_instruction = f"""当前模式：【模式 A - 成片创作】
任务目标：围绕主题「{topic_clean}」，从直播口播中筛选 4–8 个最适合剪成高完播财经短视频的候选段落。
注意：
- 每个段落应是**编号尽量连续的完整论述块**（自带起承转合，不要东拼西凑零碎单句），严格执行 4 道门禁与上下文衔接原则。
- indices 列表按时间先后升序排列，仅包含该段落保留的有效原始句子编号。"""

    user_prompt = f"""{mode_instruction}

请严格返回如下 JSON 结构：
{{
  "segments": [
    {{
      "id": "seg_1",
      "title": "6-16字精炼段落标题",
      "summary": "20-50字核心要点摘要",
      "indices": [12, 13, 15, 16]
    }}
  ]
}}

以下是直播口播极简索引（格式：编号|原话）：
{index_text}"""

    data = _call_deepseek_json(user_prompt, client=client, temperature=0.2)
    raw_segments = data.get("segments", [])
    if not isinstance(raw_segments, list):
        raise RuntimeError("DeepSeek 返回缺少 segments 数组。")

    cleaned_segments: list[dict[str, Any]] = []
    for i, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        indices = _clean_indices(seg.get("indices", []), valid_set, sort_asc=True)
        if sentences:
            indices = repair_continuity_indices(indices, sentences, allowed_set=valid_set)
        if not indices:
            continue
        cleaned_segments.append(
            {
                "id": str(seg.get("id") or f"seg_{i + 1}"),
                "title": str(seg.get("title") or f"候选段落 {i + 1}").strip(),
                "summary": str(seg.get("summary") or "").strip(),
                "indices": indices,
            }
        )

    if not cleaned_segments:
        raise RuntimeError("DeepSeek 未能从当前文本中筛选出有效候选段落，请调整主题或检查转写内容。")

    return cleaned_segments


def deduplicate_script_indices(
    index_text: str,
    candidate_indices: list[int],
    sentences: Optional[list[dict[str, Any]]] = None,
    topic: str = "",
    client: Optional[OpenAI] = None,
) -> dict[str, Any]:
    """Pass 2 semantic deduplication & filler-sentence audit on selected script indices.

    Specifically targets livestream "车轱辘话" (adjacent/nearby sentences repeating the
    same conclusion or price range) and pure filler/transition sentences, keeping only
    the single crispest, highest-density expression while preserving logical continuity.

    Returns:
        {
          "kept_indices": [int, ...],
          "dropped": [{"index": int, "reason": str}, ...]
        }
    """
    all_valid = _extract_valid_index_set(index_text)
    cand_clean = _clean_indices(candidate_indices, all_valid, sort_asc=True)
    if len(cand_clean) <= 3:
        return {"kept_indices": cand_clean, "dropped": []}

    cand_set = set(cand_clean)
    subset_text = _filter_index_text(index_text, cand_clean)
    topic_hint = topic.strip() or "核心财经观点"

    user_prompt = f"""当前任务：【二轮深度去重与去水审校（发布级精剪）】
切片主题：{topic_hint}

下方是一轮初筛出来的待剪句子清单（格式：编号|原话）。直播口播常见问题是**同一观点/同一价格区间反复车轱辘话换着说**、以及夹杂纯水话过渡句。

请你逐句严格审校，执行以下【发布级精剪标准】：
1. **跨句同义重复必删（最高优先级）**：
   - 若相邻或相近的 2–3 句话表达的是同一个核心意思（例如两句都在说关注同一个价格区间、都在重复同一种用法或结论），**只保留信息最全、口误最少、表达最干脆的那 1 句**，把其余重复句全部放入 `dropped`。
2. **纯口水与无效过渡句必删**：
   - 剔除纯粹暖场、重复引出话题、无信息增量的话（如「好说一下大黄吧，说一下大黄吧」「就看这个区间就可以」「就是用这种用法」等凑字数尾句）。
3. **逻辑不断裂底线**：
   - 删完之后，剩下的每一句读起来必须**上下文顺畅、主语清晰、关联词成对、设问有回答**。如果删掉某句会导致下一句没头没尾，则保留或把无用的一对一起删掉。
   - 只能返回下方清单中存在的原始整数编号，严禁篡改原话。

请严格返回如下 JSON 结构：
{{
  "kept_indices": [18, 20, 22, 24],
  "dropped": [
    {{"index": 19, "reason": "与#18语义重复（同区间反复强调）"}},
    {{"index": 21, "reason": "句内重复且信息密度低"}}
  ]
}}

待审校句子清单：
{subset_text}"""

    data = _call_deepseek_json(user_prompt, client=client, temperature=0.15)
    kept = _clean_indices(data.get("kept_indices", []), cand_set, sort_asc=True)
    if not kept:
        return {"kept_indices": cand_clean, "dropped": []}

    # Ensure no broken half-sentence head/tail slipped through after dedup
    if sentences:
        kept = repair_continuity_indices(kept, sentences, allowed_set=cand_set)

    kept_set = set(kept)
    reason_map: dict[int, str] = {}
    for item in data.get("dropped", []) if isinstance(data.get("dropped"), list) else []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        if idx in cand_set and idx not in kept_set:
            reason_map[idx] = str(item.get("reason") or "语义重复或低信息密度").strip()

    dropped = [
        {"index": idx, "reason": reason_map.get(idx, "二轮去重精简")}
        for idx in cand_clean
        if idx not in kept_set
    ]
    return {"kept_indices": kept, "dropped": dropped}


def generate_hooks_and_script(
    index_text: str,
    chosen_indices: list[int],
    target_sec: int = 90,
    topic: str = "",
    sentences: Optional[list[dict[str, Any]]] = None,
    enable_second_pass_dedup: bool = True,
    client: Optional[OpenAI] = None,
) -> dict[str, Any]:
    """Mode A Step 2: Generate 3 opening hooks + deduplicated body script + module groups.

    Args:
        index_text: Full minimal index text ('index|text').
        chosen_indices: Sentence indices from user-checked candidate segments.
        target_sec: Target final video duration in seconds (30-180s).
        topic: Optional slicing topic for editorial alignment.
        sentences: Optional full sentence metadata to estimate sentence count budget.
        client: Optional injected OpenAI client (for testing).

    Returns:
        {
          "hooks": [
            {"id": "hook_1", "type": "结论前置|反常识|悬念留白", "reason": "...",
             "recommended": bool, "indices": [int, ...]}
          ],
          "body_indices": [int, ...],
          "groups": [{"module": "...", "indices": [int, ...]}]
        }
    """
    all_valid = _extract_valid_index_set(index_text)
    chosen_clean = _clean_indices(chosen_indices, all_valid, sort_asc=True)
    if not chosen_clean:
        raise ValueError("未勾选任何有效句子，无法生成开场钩子与精剪方案。")

    chosen_set = set(chosen_clean)
    subset_index_text = _filter_index_text(index_text, chosen_clean)

    # Estimate rough sentence budget based on target duration (without leaking timestamps)
    avg_dur = 3.2
    if sentences:
        sent_map = {int(s["index"]): s for s in sentences}
        durs = [
            max(0.5, float(sent_map[i]["end"]) - float(sent_map[i]["start"]))
            for i in chosen_clean
            if i in sent_map
        ]
        if durs:
            avg_dur = max(1.2, sum(durs) / len(durs))
    est_sentence_budget = max(8, round(target_sec / avg_dur))
    topic_hint = topic.strip() or "核心财经观点精剪"

    user_prompt = f"""当前模式：【模式 A - 成片创作 · 生成开场钩子与精剪脚本】
切片主题：{topic_hint}
目标成片时长：约 {target_sec} 秒（参考句数预算：总计约 {est_sentence_budget} 句左右，请按信息密度与逻辑完整性合理控制长度，宁缺毋滥）。

请你基于用户勾选的以下候选句子，完成两项任务：
1. 生成 **3 个开场钩子候选（hooks）**：
   - 分别对应 3 种不同风格类型：`结论前置`、`反常识`、`悬念留白`。
   - 每条钩子必须是来自候选句子中的 **2–4 句严格连续原始编号**（如 `[20, 21]` 或 `[20, 21, 22]`，必须语意完整、有头有尾，绝不以残句或无主语承接句开头/结尾）。
   - 给出简明精准的 `reason`（推荐理由），并将最适合做本片开头的 1 条标记 `"recommended": true`，其余 2 条为 `false`。
2. 生成 **去重且上下连贯的主体精剪脚本（body_indices）** 与 **模块分组（groups）**：
   - 严格执行 4 道红线门禁 + **连贯整块优先原则**：正文应由 **2–4 个连续编号的完整论述块** 构成，块内部保持编号连续，绝不要频繁跳剪破坏语流！
   - 块与块之间过渡自然，每个块首句必须能独立成立（不能以「就是…/但是…/然后…/相当于…」突兀开场），尾句必须语意收束（不能以逗号悬空或未回答的问句收尾）。
   - `body_indices` 按原视频先后顺序升序排列，覆盖成片主体逻辑，且避免和开场钩子大段重复。
   - `groups` 将 `body_indices` 划分为 2–5 个清晰的逻辑模块（如「核心背景」「关键逻辑」「数据支撑」「交易应对」），每个模块给出 `module` 名称和对应的 `indices` 列表。

请严格返回如下 JSON 结构（所有 indices 必须且只能来自下方候选索引中的整数编号）：
{{
  "hooks": [
    {{
      "id": "hook_1",
      "type": "结论前置",
      "reason": "直接抛出核心判断，前3秒锁定交易员注意力",
      "recommended": true,
      "indices": [20, 21, 22]
    }},
    {{
      "id": "hook_2",
      "type": "反常识",
      "reason": "打破市场普遍预期，制造认知冲突",
      "recommended": false,
      "indices": [35, 36]
    }},
    {{
      "id": "hook_3",
      "type": "悬念留白",
      "reason": "抛出关键信号问题，拉高完播率",
      "recommended": false,
      "indices": [42, 43, 44]
    }}
  ],
  "body_indices": [10, 11, 14, 15, 23, 24, 30, 31],
  "groups": [
    {{"module": "核心背景", "indices": [10, 11, 14, 15]}},
    {{"module": "逻辑拆解", "indices": [23, 24]}},
    {{"module": "交易结论", "indices": [30, 31]}}
  ]
}}

以下是用户勾选段落的极简索引（格式：编号|原话）：
{subset_index_text}"""

    data = _call_deepseek_json(user_prompt, client=client, temperature=0.3)

    # 1. Sanitize hooks
    valid_types = ("结论前置", "反常识", "悬念留白")
    raw_hooks = data.get("hooks", [])
    hooks: list[dict[str, Any]] = []
    if isinstance(raw_hooks, list):
        for i, h in enumerate(raw_hooks[:3]):
            if not isinstance(h, dict):
                continue
            h_indices = _clean_indices(h.get("indices", []), chosen_set, sort_asc=True)
            if not h_indices:
                continue
            # Trim to at most 4 sentences
            h_indices = h_indices[:4]
            h_type = str(h.get("type", "")).strip()
            if h_type not in valid_types:
                h_type = valid_types[len(hooks) % len(valid_types)]
            hooks.append(
                {
                    "id": str(h.get("id") or f"hook_{len(hooks) + 1}"),
                    "type": h_type,
                    "reason": str(h.get("reason") or "").strip(),
                    "recommended": bool(h.get("recommended", False)),
                    "indices": h_indices,
                }
            )

    # Guarantee 3 hooks fallback if model returned fewer than 3
    if not hooks:
        fallback_slice = chosen_clean[: min(3, len(chosen_clean))]
        hooks.append(
            {
                "id": "hook_1",
                "type": "结论前置",
                "reason": "选取候选段开头连贯语句作为默认开场钩子",
                "recommended": True,
                "indices": fallback_slice,
            }
        )

    # Enforce exactly one recommended hook
    rec_indices = [i for i, h in enumerate(hooks) if h["recommended"]]
    if not rec_indices:
        hooks[0]["recommended"] = True
    elif len(rec_indices) > 1:
        keep = rec_indices[0]
        for i, h in enumerate(hooks):
            h["recommended"] = i == keep

    # 2. Sanitize body_indices & groups, then run deterministic continuity repair
    body_indices = _clean_indices(data.get("body_indices", []), chosen_set, sort_asc=True)
    raw_groups = data.get("groups", [])
    groups: list[dict[str, Any]] = []
    grouped_set: set[int] = set()

    if isinstance(raw_groups, list):
        for i, g in enumerate(raw_groups):
            if not isinstance(g, dict):
                continue
            g_indices = _clean_indices(g.get("indices", []), chosen_set, sort_asc=True)
            g_indices = [idx for idx in g_indices if idx not in grouped_set]
            if not g_indices:
                continue
            grouped_set.update(g_indices)
            groups.append(
                {
                    "module": str(g.get("module") or f"主体模块 {len(groups) + 1}").strip(),
                    "indices": g_indices,
                }
            )

    # Reconcile body_indices and groups cleanly
    if not body_indices and grouped_set:
        body_indices = sorted(grouped_set)
    elif not body_indices:
        body_indices = list(chosen_clean)

    # Repair any 1-sentence logic holes or dangling half-sentence heads/tails
    if sentences:
        repaired_body = repair_continuity_indices(
            body_indices, sentences, allowed_set=chosen_set
        )
        added_bridge = [idx for idx in repaired_body if idx not in grouped_set]
        if added_bridge and groups:
            # Attach each repaired bridge sentence to its nearest neighboring module
            for b_idx in added_bridge:
                best_g = min(
                    groups,
                    key=lambda g: min(abs(b_idx - x) for x in g["indices"]),
                )
                best_g["indices"] = sorted(set(best_g["indices"] + [b_idx]))
                grouped_set.add(b_idx)
        body_indices = repaired_body

    # Pass 2: Dedicated semantic deduplication audit on body_indices to eliminate livestream "车轱辘话"
    dedup_dropped: list[dict[str, Any]] = []
    if enable_second_pass_dedup and len(body_indices) > 4:
        try:
            dedup_res = deduplicate_script_indices(
                index_text=index_text,
                candidate_indices=body_indices,
                sentences=sentences,
                topic=topic,
                client=client,
            )
            body_indices = dedup_res["kept_indices"]
            dedup_dropped = dedup_res["dropped"]
            body_set = set(body_indices)
            # Prune dropped indices from groups
            pruned_groups: list[dict[str, Any]] = []
            grouped_set = set()
            for g in groups:
                rem = [idx for idx in g["indices"] if idx in body_set]
                if rem:
                    pruned_groups.append({"module": g["module"], "indices": rem})
                    grouped_set.update(rem)
            groups = pruned_groups
        except Exception:
            # Never fail whole script generation if Pass 2 encounters a transient issue
            dedup_dropped = []

    # Ensure every body index has a group label
    ungrouped = [idx for idx in body_indices if idx not in grouped_set]
    if ungrouped:
        groups.append({"module": "主体补充", "indices": ungrouped})

    return {
        "hooks": hooks,
        "body_indices": body_indices,
        "groups": groups,
        "dedup_dropped": dedup_dropped,
    }


def build_script_rows(
    sentences: list[dict[str, Any]],
    mode: str,
    selected_hook: Optional[dict[str, Any]] = None,
    body_indices: Optional[list[int]] = None,
    groups: Optional[list[dict[str, Any]]] = None,
    selected_segments: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build ordered, deduplicated script rows for Step 3's editable table.

    Each row has:
      keep (bool), index (int), module (str), start (float), end (float),
      duration (float), text (str)
    """
    sent_map = {int(s["index"]): s for s in sentences}
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()

    def append_idx(idx: int, module_name: str) -> None:
        if idx in seen or idx not in sent_map:
            return
        seen.add(idx)
        s = sent_map[idx]
        start = float(s["start"])
        end = float(s["end"])
        rows.append(
            {
                "keep": True,
                "index": idx,
                "module": module_name,
                "start": start,
                "end": end,
                "duration": round(max(0.0, end - start), 2),
                "text": str(s["text"]),
            }
        )

    if mode == "extract":
        for seg in selected_segments or []:
            mod_name = str(seg.get("title") or "提取片段").strip()
            for idx in seg.get("indices", []):
                append_idx(int(idx), mod_name)
    else:
        # Opening hook first
        if selected_hook:
            hook_label = f"开场钩子（{selected_hook.get('type', '推荐')}）"
            for idx in selected_hook.get("indices", []):
                append_idx(int(idx), hook_label)

        # Build index -> module mapping from groups
        idx_to_module: dict[int, str] = {}
        for g in groups or []:
            m_name = str(g.get("module") or "正文").strip()
            for idx in g.get("indices", []):
                idx_to_module.setdefault(int(idx), m_name)

        # Body sentences in order (automatically skipping any index already in chosen hook)
        for idx in body_indices or []:
            append_idx(int(idx), idx_to_module.get(int(idx), "正文"))

    return rows


def _join_tokens_text(tokens: list[dict[str, Any]], keep_flags: list[bool]) -> tuple[str, str]:
    """Build (cleaned_text, markdown_preview_with_strikethrough) from token keep flags."""
    cleaned_parts: list[str] = []
    preview_parts: list[str] = []
    n = len(tokens)
    i = 0
    while i < n:
        flag = keep_flags[i]
        j = i
        chunk_pieces: list[str] = []
        while j < n and keep_flags[j] == flag:
            tk = tokens[j]
            piece = str(tk.get("t", ""))
            punc = str(tk.get("p", ""))
            # Insert space between two adjacent ASCII words
            if (
                chunk_pieces
                and piece
                and chunk_pieces[-1][-1].isascii()
                and chunk_pieces[-1][-1].isalnum()
                and piece[0].isascii()
                and piece[0].isalnum()
            ):
                chunk_pieces.append(" ")
            chunk_pieces.append(piece + punc)
            j += 1
        seg_txt = "".join(chunk_pieces)
        if flag:
            cleaned_parts.append(seg_txt)
            preview_parts.append(seg_txt)
        else:
            preview_parts.append(f"~~{seg_txt}~~")
        i = j

    cleaned = "".join(cleaned_parts).lstrip("，,、 ")
    preview = "".join(preview_parts)
    return cleaned, preview


def _apply_token_cuts_to_sentence(
    sent: dict[str, Any],
    raw_cuts: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Validate LLM-proposed intra-sentence token cuts with acoustic safety guards,
    returning kept time spans, deleted cut spans, cleaned_text, and preview markdown.
    """
    tokens = sent.get("tokens") or []
    n = len(tokens)
    if n < 4 or not raw_cuts:
        return None

    keep = [True] * n
    accepted_reasons: list[str] = []

    for cut in raw_cuts:
        if not isinstance(cut, dict):
            continue
        try:
            s_tok = int(cut.get("start_tok"))
            e_tok = int(cut.get("end_tok"))
        except (TypeError, ValueError):
            continue
        if s_tok < 0 or e_tok >= n or s_tok > e_tok:
            continue

        span_len = e_tok - s_tok + 1
        # Safety check for 1-token cuts: only allow safe boundary fillers or immediate stutter
        if span_len == 1:
            tk = tokens[s_tok]
            ch = str(tk.get("t", "")).strip()
            is_boundary = (
                s_tok == 0
                or s_tok == n - 1
                or bool(tk.get("p"))
                or (s_tok > 0 and bool(tokens[s_tok - 1].get("p")))
                or (s_tok > 0 and float(tk["s"]) - float(tokens[s_tok - 1]["e"]) >= 0.04)
                or (s_tok + 1 < n and float(tokens[s_tok + 1]["s"]) - float(tk["e"]) >= 0.04)
            )
            is_char_stutter = (
                s_tok + 1 < n and ch and ch == str(tokens[s_tok + 1].get("t", "")).strip()
            )
            if not ((ch in FILLER_CHARS and is_boundary) or is_char_stutter):
                continue

        # Check acoustic duration of this cut (>=0.08s so we don't make glitch micro-slices)
        cut_dur = float(tokens[e_tok]["e"]) - float(tokens[s_tok]["s"])
        if cut_dur < 0.08:
            continue

        # Tentatively apply and verify we still keep a solid core (>=3 tokens & >=30%)
        trial = list(keep)
        for k in range(s_tok, e_tok + 1):
            trial[k] = False
        kept_cnt = sum(1 for f in trial if f)
        if kept_cnt < max(3, int(n * 0.3)):
            continue

        keep = trial
        reason = str(cut.get("reason") or "句内去重/去语气词").strip()
        if reason and reason not in accepted_reasons:
            accepted_reasons.append(reason)

    if all(keep):
        return None

    # Build contiguous kept spans and deleted cut spans
    keep_spans: list[tuple[float, float]] = []
    cut_spans: list[tuple[float, float]] = []
    i = 0
    while i < n:
        flag = keep[i]
        j = i
        while j < n and keep[j] == flag:
            j += 1
        span_s = round(float(tokens[i]["s"]), 3)
        span_e = round(float(tokens[j - 1]["e"]), 3)
        if flag:
            if span_e - span_s >= 0.08:
                keep_spans.append((span_s, span_e))
        else:
            if span_e - span_s >= 0.08:
                cut_spans.append((span_s, span_e))
        i = j

    if not keep_spans or not cut_spans:
        return None

    cleaned_text, preview_text = _join_tokens_text(tokens, keep)
    saved_sec = round(sum(e - s for s, e in cut_spans), 2)
    return {
        "index": int(sent["index"]),
        "keep_spans": keep_spans,
        "cut_spans": cut_spans,
        "cleaned_text": cleaned_text,
        "preview_text": preview_text,
        "reasons": accepted_reasons,
        "saved_sec": saved_sec,
    }


def refine_intra_sentence_cuts(
    kept_sentences: list[dict[str, Any]],
    batch_size: int = 20,
    client: Optional[OpenAI] = None,
) -> dict[int, dict[str, Any]]:
    """Surgical intra-sentence refinement using word/char-level timestamps.

    Identifies and cuts out:
    1. Intra-sentence restarts / repeated phrases (e.g. '因为接下来从明天晚上开始啊，从明天晚上开始会有...')
    2. Half-spoken aborted clauses / stutters (e.g. '没没有啊，目前是没有的', '不要去做太多的突')
    3. Safe boundary filler particles ('啊', '嗯', '呃', '呢') at pauses or clause edges.

    Returns {sentence_index: {keep_spans, cut_spans, cleaned_text, preview_text, reasons, saved_sec}}.
    """
    eligible = [s for s in kept_sentences if len(s.get("tokens") or []) >= 4]
    if not eligible:
        return {}

    sent_map = {int(s["index"]): s for s in eligible}
    all_refinements: dict[int, dict[str, Any]] = {}

    for b_start in range(0, len(eligible), batch_size):
        batch = eligible[b_start : b_start + batch_size]
        formatted_lines: list[str] = []
        for s in batch:
            toks = s["tokens"]
            tok_str = " ".join(
                f"{ti}:{tk['t']}{tk.get('p', '')}" for ti, tk in enumerate(toks)
            )
            formatted_lines.append(f"#{s['index']}: {tok_str}")

        user_prompt = f"""当前任务：【句内手术级精抠（去重复重启 + 去卡壳 + 去安全语气词）】

下方是已经选中的待发布口播句子，每个字/词前都标有从 0 开始的局部编号 `编号:字`（紧跟标点表示此处有天然停顿）。
请你找出每句话**内部**必须抠掉的杂质区间（闭区间 `[start_tok, end_tok]`）：

1. **句内重复重启 / 词组重复（最高优先级）**：
   - 例如：`0:因 1:为 2:接 3:下 4:来 5:从 6:明 7:天 8:晚 9:上 10:开 11:始 12:啊， 13:从 14:明 15:天 16:晚 17:上 18:开 19:始 20:会 21:有...`
     这里 `0..12`（因为接下来从明天晚上开始啊，）与紧接着的 `13..19`（从明天晚上开始）重复重启了，必须删除 `[0, 12]`，让句子直接从 `13:从明天晚上开始会有...` 流畅开始！
   - 例如：`看小级别的形态，看小级别形态。` → 删除重复的一遍。
   - 例如：`标成了三星的位置啊，三星的位置三星是什么意思呢？` → 删除重复的 `三星的位置` 与停顿处的 `啊`。
2. **句内卡壳 / 自我纠正 / 半截吞字废话**：
   - 例如：`没没有啊，目前是没有的。` → 删除 `没没有啊，`（只保留 `目前是没有的。`）。
   - 例如：`...带入到我们的交易里面啊不要去做太多的突尽量用...` → 删除半截废话 `啊不要去做太多的突`。
3. **停顿边界处的独立语气词（克制原则）**：
   - 仅删除位于**句首、逗号前、句尾**的独立语气词 `啊 / 嗯 / 呃 / 呢`（例如句首 `嗯，`，逗号前 `...一段时间啊，`，句尾 `...左侧啊`）。
   - **严禁切到半个词**：切除重复短语时必须严格按完整词组或标点边界切（例如 `看小级别的形态，看小级别形态。` 只能完整删除前一遍或后一遍，**严禁多切导致只剩一个「态」或「该」等残字**）。
   - **严禁删除**夹在连贯词语中间的字，严禁破坏主谓宾完整，严禁把整句话删光。
4. 如果某句话本身已经干净利落、没有句内重复或明显语气词，**不要返回该句**。

请严格返回如下 JSON 结构：
{{
  "edits": [
    {{
      "index": 9,
      "cuts": [
        {{"start_tok": 0, "end_tok": 12, "reason": "句内重复重启（从明天晚上开始）"}},
        {{"start_tok": 28, "end_tok": 28, "reason": "子句尾语气词啊"}}
      ]
    }}
  ]
}}

待精抠句子清单：
""" + "\n".join(formatted_lines)

        data = _call_deepseek_json(user_prompt, client=client, temperature=0.1)
        raw_edits = data.get("edits", [])
        if not isinstance(raw_edits, list):
            continue

        for ed in raw_edits:
            if not isinstance(ed, dict):
                continue
            try:
                s_idx = int(ed.get("index"))
            except (TypeError, ValueError):
                continue
            sent = sent_map.get(s_idx)
            if not sent:
                continue
            refined = _apply_token_cuts_to_sentence(sent, ed.get("cuts") or [])
            if refined:
                all_refinements[s_idx] = refined

    return all_refinements


def build_transitions_from_modules(
    kept_rows: list[dict[str, Any]],
    default_duration: float = 2.0,
) -> list[dict[str, Any]]:
    """Deterministically build chapter transition cards whenever 'module' changes."""
    if len(kept_rows) < 2:
        return []
    transitions: list[dict[str, Any]] = []
    prev_mod = str(kept_rows[0].get("module", "")).strip()
    part_no = 1
    for row in kept_rows[1:]:
        cur_mod = str(row.get("module", "")).strip()
        if cur_mod and cur_mod != prev_mod:
            clean_title = cur_mod
            if clean_title.startswith("开场钩子"):
                prev_mod = cur_mod
                continue
            transitions.append(
                {
                    "enabled": True,
                    "before_index": int(row["index"]),
                    "tag": f"PART {part_no:02d}",
                    "title": clean_title[:18],
                    "duration": float(default_duration),
                }
            )
            part_no += 1
        prev_mod = cur_mod
    return transitions


def generate_chapter_transitions(
    kept_rows: list[dict[str, Any]],
    topic: str = "",
    default_duration: float = 2.0,
    client: Optional[OpenAI] = None,
) -> list[dict[str, Any]]:
    """Analyze the ordered kept script rows and generate crisp, cinematic black-screen
    typewriter chapter transition titles placed after each topic to introduce the next one.

    Returns:
        [{"enabled": True, "before_index": int, "tag": "PART 01", "title": "...", "duration": 2.0}]
    """
    if len(kept_rows) < 2:
        return []

    valid_before_indices = [int(r["index"]) for r in kept_rows[1:]]
    valid_set = set(valid_before_indices)
    order_pos = {int(r["index"]): pos for pos, r in enumerate(kept_rows)}

    script_lines = [
        f"#{int(r['index'])} [{r.get('module', '正文')}] {str(r.get('text', '')).strip()}"
        for r in kept_rows
    ]
    topic_hint = topic.strip() or "财经直播核心切片"

    user_prompt = f"""当前任务：【自动划分章节并生成黑屏打字机转场主题】
视频主题：{topic_hint}

下方是已经排好顺序的成片口播脚本（每行格式：`#原始编号 [当前模块] 口播内容`）。
请你识别内容中的自然主题切换点，在**每个主题结束、进入下一个主题之前**插入一张「黑屏打字机转场卡片」，预告下一部分的核心主题。

要求：
1. **转场位置（before_index）**：
   - `before_index` 必须是下方脚本中**下一部分第一句话的原始编号**（不能是整个脚本的第一句）。
   - 如果开头有「开场钩子」，在钩子说完进入正文第一部分前也放一张转场（`PART 01`）；之后每切换一个明显话题放一张（全片通常 2–6 张，不要太频繁）。
2. **转场标题风格（极简、克制、电影质感）**：
   - 每条 `title` 控制在 **5–14 个汉字**，信息明确、专业冷静（例如：`大黄关键支撑区间`、`节前流动性收缩的应对节奏`、`年底交易复盘三步法`）。
   - 严禁使用综艺花字、夸张感叹号、Emoji 或标题党浮夸词。
   - `tag` 按顺序标为 `PART 01`、`PART 02`、`PART 03`...
3. 请严格返回如下 JSON 格式：
{{
  "transitions": [
    {{
      "before_index": 9,
      "tag": "PART 01",
      "title": "节前流动性收缩的交易节奏"
    }},
    {{
      "before_index": 18,
      "tag": "PART 02",
      "title": "无序波动下的破位识别"
    }}
  ]
}}

成片口播脚本：
""" + "\n".join(script_lines)

    data = _call_deepseek_json(user_prompt, client=client, temperature=0.2)
    raw_items = data.get("transitions", [])
    if not isinstance(raw_items, list):
        return build_transitions_from_modules(kept_rows, default_duration=default_duration)

    seen_before: set[int] = set()
    cleaned: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        try:
            b_idx = int(item.get("before_index"))
        except (TypeError, ValueError):
            continue
        if b_idx not in valid_set or b_idx in seen_before:
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        seen_before.add(b_idx)
        cleaned.append(
            {
                "enabled": True,
                "before_index": b_idx,
                "tag": str(item.get("tag") or "").strip(),
                "title": title[:22],
                "duration": float(default_duration),
            }
        )

    if not cleaned:
        return build_transitions_from_modules(kept_rows, default_duration=default_duration)

    # Sort strictly in script playback order and normalize sequential PART tags
    cleaned.sort(key=lambda x: order_pos.get(x["before_index"], 999999))
    for i, tr in enumerate(cleaned, start=1):
        if not tr["tag"]:
            tr["tag"] = f"PART {i:02d}"
    return cleaned
