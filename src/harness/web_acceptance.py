"""Host evidence for Solo web builds. Screenshot observations never certify a control or hidden state."""
from __future__ import annotations

import json
import re
import time
import posixpath
from statistics import median

from . import tools as T

WEB_REQUEST = re.compile(r"网页|网站|页面|\bwebsite\b|\bweb\s*page\b|\bhtml\b", re.I)
# Preserve identifiers, decimals, file names and numeric lists. Split only explicit list/conjunction boundaries.
_BOUNDARY = re.compile(r"[。；;、\n，！？]+|(?<!\d),(?!\d)|\.(?=\s|$)|\s+and\s+|以及|(?<=[\u4e00-\u9fff])(?:与|和)(?=[\u4e00-\u9fff])", re.I)
_ACTION = re.compile(r"切换|切換|点击|拖动|拖拽|滑块|按键|音效|声音|交互|互动|操作|触控|键盘|响应|重开|重置|计数|计时|每次|得分|加分|扣|循环|无限|离线|单文件|内嵌|脚本|程序化|"
                     r"\b(?:click|toggle|switch|audio|sound|hover|keyboard|reset|interactive|offline|self-contained|infinite)\b", re.I)
_ID = re.compile(r"""\bid(?:\s*[=:：]\s*|\s+)["'`]?([a-zA-Z_][\w.:-]*)["'`]?""", re.I)
_PAUSE = re.compile(r"^(?:暂停(?:/继续)?|播放/暂停|pause(?:/resume)?|play/pause)(?:按钮| button)?$", re.I)
_MOTION = re.compile(r"^(?:有动画|动画|画面会动|animation|animated|motion)$", re.I)


def requirements(request):
    """Quote the user's clauses. Bound the extra context without silently certifying a truncated request."""
    items = []
    # e.g. "带有...的主体" and "支持...的中文界面" have separate appearance and behaviour.
    text = re.sub(r"(?:它包含|包括|带有|支持)(?=[^。；，、\n])", "\n", request[:3000])
    text = re.sub(r"(程序化|无限滚动)(?:的)?(?=\S)", r"\1\n", text)
    text = re.sub(r"([、与和][^。，、\n]{1,12})的\s+", r"\1\n", text)
    text = re.sub(r"([\u4e00-\u9fff]{1,10}(?:/[\u4e00-\u9fff]{1,10})+)切换",
                  lambda m: "\n".join(label + "切换" for label in m[1].split("/")), text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])的(?=[^的。；，、\n]{1,14}(?:界面|面板|角色|控件|按钮)(?:[。，、\n]|$))", "\n", text)
    for part in _BOUNDARY.split(text):
        label = part.strip(" \t\r-•")
        if not label or label in items:
            continue
        if len(items) == 30:  # same bound as the workbench todo tool
            items.append("其余原文待核对")
            break
        items.append(label)
    return items


def needs_motion(item):
    return bool(_MOTION.fullmatch(item) or _PAUSE.fullmatch(item))


def opening_note(items):
    return ("[Host acceptance list from this request. Keep every requested feature in scope. "
            "Make the main scene visible, including contact points and motion. Verify functionality with tools. "
            "Report evidence and gaps briefly. A screenshot cannot prove sound or an untested action.]\n"
            + json.dumps(items, ensure_ascii=False))


def visual_items(items):
    return {str(i): text for i, text in enumerate(items, 1) if text != "其余原文待核对" and not (
        _ACTION.search(text) or _ID.search(text) or _PAUSE.fullmatch(text) or _MOTION.fullmatch(text))}


def consensus(votes, eligible):
    """Use the middle verdict's advice. Two distinct votes must support a visible requirement."""
    if len(votes) != 3 or any(not v.get("ok") or type(v.get("score")) is not int
                              or not 1 <= v["score"] <= 5 for v in votes):
        return {"ok": False, "reason": "unreadable"}
    scores = [v["score"] for v in votes]
    chosen = sorted(votes, key=lambda v: v["score"])[1]
    observations = {}
    for key in eligible:
        notes = []
        for vote in votes:
            seen = vote.get("visible")
            note = seen.get(key) if isinstance(seen, dict) else None
            if isinstance(note, str) and note.strip() and not re.search(
                    r"\b(?:no|not|absent|unclear|unknown|hidden|missing|occluded|none|n/a)\b|不足|未见|看不|没有|无法|遮挡", note, re.I):
                notes.append(" ".join(note.split())[:160])
        if len(notes) >= 2:
            observations[key] = notes
    return dict(chosen, score=median(scores), scores=scores, visible=observations)


def evidence(items, path, checked, verdict, *, truncated=False):
    """Only make narrow claims backed by the actual final files and the final contact sheet."""
    result = []
    facts = checked.get("verified", []) if checked.get("passed") else []
    seen = verdict.get("visible", {}) if verdict.get("ok") else {}
    eligible = visual_items(items)
    if path:
        result.append({"item": path, "ok": bool(checked.get("passed")),
                       "note": "入口页检查通过" if checked.get("passed") else "入口页未通过复验"})
    for i, item in enumerate(items, 1):
        note = ""
        if _PAUSE.fullmatch(item) and "pause" in facts:
            note = "实测暂停后停止，恢复后继续"
        elif _MOTION.fullmatch(item) and "motion" in facts:
            note = "检查器记录到连续帧变化"
        elif str(i) in eligible and str(i) in seen:
            observations = seen[str(i)]
            note = f"截图 {len(observations)}/3 · {observations[0]}"
        ids = _ID.findall(item)
        if ids and checked.get("passed") and all(k in checked.get("page_ids", []) for k in ids):
            if _ID.fullmatch(item):
                note = "入口页找到指定元素"
            else:
                result.append({"item": "id " + ", ".join(ids), "ok": True, "note": "入口页找到指定元素"})
        result.append({"item": item, "ok": bool(note),
                       "note": note or ("需另验行为或实现" if _ACTION.search(item) else "证据不足")})
    if truncated:
        result.append({"item": "其余原文", "ok": False, "note": "超出审片输入范围，待核对"})
    return result


def finish(items, session, start_seq, review, final_review, cancel, cfg, *, truncated):
    """Gather the latest real entry check and never transfer visual marks to a changed page."""
    events = [e for e in session.events(since=start_seq) if e["type"] == "tool_finished"]
    path = review.get("path")
    if not path:
        candidates = [name for name, _ in session.workspace.files()
                      if name.lower().endswith((".htm", ".html")) and "/" not in name
                      and not re.match(r"^(probe|p_|test|tmp|scratch|check|debug)", name, re.I)]
        path = "index.html" if "index.html" in candidates else candidates[0] if len(candidates) == 1 else None
    last_write = max((e["seq"] for e in events if e.get("ok") and e["tool"] in
                      ("write_file", "edit_file", "assemble_files", "run_python", "run_tests")), default=0)
    checked = {}
    if path:
        latest = next((e for e in reversed(events) if e["tool"] == "check_web" and e["seq"] > last_write
                       and posixpath.normpath(e.get("data", {}).get("path") or ".") == path), None)
        if latest:
            checked = latest["data"] if latest["ok"] else {}
        need_motion = any(needs_motion(i) for i in items)
        if (not latest or (need_motion and "motion" not in checked.get("verified", []))) and (
                cfg.deadline_s is None and not cancel.is_set()):
            args = {"path": path, "animated": need_motion}
            result = T.execute("check_web", T.ToolContext(session.workspace, cancel=cancel,
                               max_seconds=cfg.tool_seconds), args)
            checked = result.data if result.ok else {}
            session.append("web_acceptance_check", agent="host", path=path, ok=result.ok,
                           verified=checked.get("verified", []), failed=result.data.get("failed", []))
        if review and last_write > review["seq"]:
            # A changed revision gets a fresh, advisory-only vote, never another repair loop.
            review.clear()
            if checked.get("passed") and cfg.deadline_s is None and not cancel.is_set():
                try:
                    final_review(time.monotonic() + 120, path)
                except Exception:
                    review.clear()
    verdict = review.get("verdict") or {}
    return {"acceptance": evidence(items, path, checked, verdict, truncated=truncated),
            "review_scores": verdict.get("scores", []), "review_sheet_sha256": review.get("sha256")}
