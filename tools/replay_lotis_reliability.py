"""Replay the live LoTIS reliability rule and build the cross-route report."""

import argparse
from collections import Counter
import csv
import html
import json
import math
from pathlib import Path
import re

from memory_nav.config import load_config
from memory_nav.replay.lotis_route_reliability import (
    CONFIRMATIONS, CONFIRM_DISTANCE, DEVIATION_PROMPT, LOST_DISTANCE,
    MAX_PAIR_GAP, NO_ROUTE_PROMPT, PROGRESS_WINDOW, STALE_FRAME_PROMPT, TRACKING_DISTANCE,
    LoTISRouteMonitor, trusted_forward_target,
)
from memory_nav.segmentation.avoidance import SegmentationAvoidance, SegmentationConfig
from memory_nav.segmentation.guard import SegmentationGuard
from memory_nav.segmentation.online_provider import NullMaskProvider
from memory_nav.tools.capture_lotis_distances import REPORT, ROOT, RUNS


REASON_LABELS = {
    "supported": "可信窗口内两点支持",
    "stale_frame": "历史新鲜度未知，跳过",
    "uncertain": "可信窗口内证据不足",
    "strong_loss": "全局最近点距离超失配阈值",
    "strong_jump": "窗口外两点强匹配",
    "missing_distances": "缺少距离数组",
    "duplicate_frame": "重复帧，跳过",
}
PLAYBACK_COLORS = {"guidance": "#24547a", "alert": "#a31f25", "pending": "#91601b"}

STYLE = """
body{font:16px/1.65 system-ui,sans-serif;margin:clamp(16px,4vw,44px);color:#18232f;background:#f7f9fb}
main{max-width:1220px;margin:auto} h1{line-height:1.25} p{max-width:75ch}
.table{overflow-x:auto} table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
td,th{padding:8px 10px;border-bottom:1px solid #dce4eb;text-align:left;vertical-align:top}
th{background:#e9eff5} tr[data-alert="true"],tr.alert{background:#fff0ec}
a{color:#005995} .numbers{font-variant-numeric:tabular-nums;white-space:nowrap}
td a{white-space:nowrap} option,select{font:inherit} select{margin:0 0 12px 8px}
"""

GALLERY_STYLE = """
body{font:15px system-ui,sans-serif;background:#f5f6f7;color:#15202b;margin:24px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(260px,100%),1fr));gap:12px}
.card{background:white;padding:7px;border:1px solid #ddd;border-radius:5px}
.card.trigger{border:3px solid #b3232c}.card img{width:100%;height:auto;display:block}
.meta{padding:6px 0}.controls button{padding:8px;margin:4px}.plot{width:min(100%,1500px)}
"""


def read_navigation_log(run: str):
    path = REPORT.parent / run / "dispatcher-child.log"
    if not path.is_file():
        path = path.with_name("run.log")
    records = {}
    decoder = json.JSONDecoder()
    hfov_deg = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            record, _ = decoder.raw_decode(line)
            records[record["query"]] = record
        elif match := re.search(r"\bhfov_deg=([\d.]+)", line):
            hfov_deg = float(match.group(1))
    if hfov_deg is None:
        raise ValueError(f"Missing camera field of view in {path}")
    return records, hfov_deg


class PlaybackReplay:
    """Simulate voice requests using saved LoTIS predictions and CAT-Seg sectors."""

    def __init__(self, hfov_deg: float):
        self.hfov_deg = hfov_deg
        config = load_config(ROOT / "memory_nav" / "config" / "lotis_slow.yaml")["segmentation"]
        self.avoidance = SegmentationAvoidance(SegmentationConfig.from_mapping(config))
        messages = config.get("messages", {})
        self.guard = SegmentationGuard(
            self.avoidance, NullMaskProvider(),
            no_walkable_text=messages.get("no_walkable", "前方未检测到可通行区域，请停止前进"),
            rotate_text=messages.get("no_walkable_rotate", "无可行区域，请旋转一下"),
        )
    def evaluate(self, memory, prediction, original, elapsed_s: float, fresh: bool):
        if not fresh or memory.reason == "duplicate_frame":
            source = "画面或分割不可用" if original["status"] == "mask_unavailable" else "历史帧新鲜度未知"
            return "pending", STALE_FRAME_PROMPT, [STALE_FRAME_PROMPT], source
        if memory.should_warn_deviation:
            source = "首次偏离提醒" if memory.deviation_started else "持续偏离，重复提醒"
            return "alert", DEVIATION_PROMPT, [DEVIATION_PROMPT], source

        segmentation = original.get("segmentation") or {}
        if memory.can_guide:
            if "coords" not in prediction:
                return "pending", NO_ROUTE_PROMPT, [NO_ROUTE_PROMPT], "缺少参考点投影"
            target = trusted_forward_target(prediction["distances"], prediction["coords"],
                                            memory.matched_index, self.hfov_deg)
            if target is None:
                return "pending", NO_ROUTE_PROMPT, [NO_ROUTE_PROMPT], "无法生成有效方向"
            clock = target[2]
            source = "可信路段指引"
        else:
            clock = segmentation.get("command_clock")
            if memory.state == "initializing":
                source = "首次定位沿用原方向"
            elif memory.state == "deviation":
                source = "恢复确认中沿用原方向"
            elif memory.reason in ("strong_loss", "strong_jump"):
                source = "偏离确认前沿用原方向"
            else:
                source = "证据不足沿用原方向"

        if clock is None or "walkable_hours" not in segmentation:
            return "pending", STALE_FRAME_PROMPT, [STALE_FRAME_PROMPT], "缺少历史分割结果"
        result = self.avoidance.evaluate_walkable_hours(clock, tuple(segmentation["walkable_hours"]))
        decision = self.guard.decision_for_result(result, f"{clock}点方向直行", elapsed_s)
        prompts = [prompt.text for prompt in decision.prompts] or [decision.command_text]
        if decision.override_used:
            source = "避障改向" if result.fallback_used else "避障停步"
            return "pending", decision.command_text, prompts, source
        return "guidance", decision.command_text, prompts, source

def replay_run(run: str, captures: Path) -> tuple[list[dict], list[dict]]:
    path = REPORT / "routes" / run / "timeline.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    capture = captures / f"{run}.jsonl"
    if not capture.exists():
        return history, []
    data = capture.read_text(encoding="utf-8")
    lines = data.splitlines() if data.endswith("\n") else data.splitlines()[:-1]
    if not lines:
        return history, []
    reference = json.loads(lines[0])["reference"]
    predictions = [json.loads(line) for line in lines[1:]]
    if [row["image"] for row in predictions] != [row["image"] for row in history[:len(predictions)]]:
        raise ValueError(f"Captured frames do not align with the timeline for {run}")

    monitor = LoTISRouteMonitor()
    records, hfov_deg = read_navigation_log(run)
    playback = PlaybackReplay(hfov_deg)
    rows = []
    for original, prediction in zip(history, predictions):
        distances = prediction["distances"]
        if len(distances) != len(reference):
            raise ValueError(f"Incomplete reference distances for {run}/{original['image']}")
        fresh = original["fresh_assumed"] == "True"
        query = int(original["query"])
        result = monitor.update(distances, fresh=fresh, frame_id=query)
        indices = result.nearest_indices
        local = result.local_indices
        color, command, prompts, source = playback.evaluate(
            result, prediction, records[query], float(original["elapsed_s"]), fresh,
        )
        last_trusted = monitor.last_trusted_index
        rows.append({
            "image": original["image"], "elapsed_s": original["elapsed_s"], "fresh_assumed": fresh,
            "nearest_indices": " ".join(str(index) for index in indices),
            "nearest_reference": " ".join(reference[index] for index in indices),
            "nearest_distances": " ".join(f"{distance:.5f}" for distance in result.nearest_distances),
            "local_indices": " ".join(str(index) for index in local),
            "local_reference": " ".join(reference[index] for index in local),
            "local_distances": " ".join(f"{distance:.5f}" for distance in result.local_distances),
            "state": result.state, "reason": result.reason, "can_guide": result.can_guide,
            "last_trusted_index": last_trusted, "deviation_alert": result.deviation_started,
            "deviation_request": color == "alert",
            "last_trusted_reference": reference[last_trusted] if last_trusted is not None else "",
            "strong_miss_count": monitor.missing_count,
            "command_color": color, "command_text": command, "command_source": source,
            "speech_requests": " / ".join(prompts),
            "old_alert": original["trigger"] == "True", "old_visibility": original["visibility"],
            "old_instruction": original["original_instruction"],
        })
    return history, rows


def write_csv(path: Path, rows: list[dict]):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def page(title: str, body: str, style: str = STYLE) -> str:
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{style}</style>"
        f"<main><h1>{html.escape(title)}</h1>{body}</main></html>\n"
    )


def table(headers: tuple[str, ...], rows: list[str]) -> str:
    heading = "".join(f'<th scope="col">{header}</th>' for header in headers)
    return f'<div class="table"><table><thead><tr>{heading}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def write_timeline(route: Path, rows: list[dict]):
    from matplotlib.figure import Figure

    time = [float(row["elapsed_s"]) for row in rows]
    distances = [row["nearest_distances"].split() for row in rows]
    nearest = [float(pair[0]) if pair else float("nan") for pair in distances]
    second = [float(pair[1]) if len(pair) > 1 else float("nan") for pair in distances]
    triggers = [i for i, row in enumerate(rows) if row["deviation_request"]]
    fig = Figure(figsize=(16, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.plot(time, nearest, lw=0.75, color="#436e96", label="Nearest distance")
    ax.plot(time, second, lw=0.75, color="#33856d", label="Second nearest distance")
    ax.axhline(TRACKING_DISTANCE, color="orange", ls="--", label=f"Tracking threshold {TRACKING_DISTANCE:.2f}")
    ax.axhline(LOST_DISTANCE, color="#a31f25", ls=":", label=f"Strong loss threshold {LOST_DISTANCE:.2f}")
    ax.scatter([time[i] for i in triggers], [nearest[i] if math.isfinite(nearest[i]) else 1.0 for i in triggers],
               s=27, color="red", zorder=4, label="Simulated warning")
    ax.set(xlabel="Seconds since recording began", ylabel="Normalized distance", ylim=(-0.04, 1.04),
           title="LoTIS nearest two distances and simulated warning frames")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(route / "distance_timeline.png", dpi=160)


def reference_labels(indices: str, references: str) -> str:
    return " / ".join(f"#{index} {name}" for index, name in zip(indices.split(), references.split(), strict=True)) or "—"


def write_route_page(label: str, run: str, rows: list[dict], history: list[dict]):
    from PIL import Image, ImageDraw, ImageFont

    route = REPORT / "routes" / run
    write_csv(route / "reliability.csv", rows)
    if rows:
        write_timeline(route, rows)
    thumbnails = route / "reliability_frames"
    thumbnails.mkdir(exist_ok=True)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
    font = ImageFont.truetype(font_path, 16)
    font_small = ImageFont.truetype(font_path, 14)
    items = []
    for index, (row, original) in enumerate(zip(rows, history), start=1):
        image = row["image"]
        thumb = image.removeprefix("frame_")
        active = row["state"] == "deviation"
        alert = row["deviation_request"]
        color = row["command_color"]
        classes = ["card", color]
        for match, name in ((alert, "trigger"), (active, "active"),
                            (active and original["blocked"] == "True", "blocked"), (row["old_alert"], "old-alert")):
            if match:
                classes.append(name)
        commands = row["speech_requests"].split(" / ")
        title = f"模拟播报：{commands[0]}"
        details = f"另请求播报：{commands[1]}" if len(commands) > 1 else row["command_source"]
        with Image.open(route / "originals" / image) as source:
            photo = source.convert("RGB")
        photo.thumbnail((400, 300))
        canvas = Image.new("RGB", (400, photo.height + 88), "black")
        canvas.paste(photo, ((400 - photo.width) // 2, 0))
        draw = ImageDraw.Draw(canvas)
        top = photo.height
        draw.rectangle((0, top, 399, canvas.height - 1), fill=PLAYBACK_COLORS[color])
        draw.text((8, top + 3), title, font=font, fill="white")
        draw.text((8, top + 31), details, font=font_small, fill="white")
        draw.text((8, top + 54), f'图像 {Path(thumb).stem}  第 {index} 个推理  录制后 {float(row["elapsed_s"]):.1f} 秒',
                  font=font_small, fill="white")
        canvas.save(thumbnails / thumb, quality=84, optimize=True)
        nearest = reference_labels(row["nearest_indices"], row["nearest_reference"])
        local = reference_labels(row["local_indices"], row["local_reference"])
        distances = " / ".join(row["nearest_distances"].split()) or "—"
        meta = [f"最近参考 {nearest}（距离 {distances}）"]
        if local != nearest:
            local_distances = " / ".join(row["local_distances"].split()) or "—"
            meta.append(f"窗口内参考 {local}（距离 {local_distances}）")
        if row["last_trusted_index"] is not None:
            meta.append(f'可信位置 #{row["last_trusted_index"]} {row["last_trusted_reference"]}')
        reason = REASON_LABELS[row["reason"]]
        if row["strong_miss_count"] and row["reason"] in ("strong_loss", "strong_jump"):
            reason += f'（连续 {row["strong_miss_count"]} 帧）'
        meta.append(f'{reason} | 原指令 {row["old_instruction"]}')
        if row["old_alert"]:
            meta[-1] += " | 旧规则提醒"
        items.append(
            f'<div class="{" ".join(classes)}"><a href="originals/{image}">'
            f'<img loading="lazy" src="reliability_frames/{thumb}" width="400" height="{canvas.height}" '
            f'alt="{html.escape(image + " " + title, quote=True)}"></a>'
            f'<div class="meta">{"<br>".join(html.escape(line) for line in meta)}</div></div>'
        )

    buttons = (("all", "全部帧"), ("trigger", "仅模拟提醒请求"), ("active", "疑似偏离"),
               ("guidance", "蓝框方向指令"), ("pending", "黄框停步或避障"),
               ("blocked", "偏离且原避障阻挡"), ("old-alert", "旧可见度规则提醒"))
    controls = '<div class="controls">' + "".join(
        f'<button type="button" onclick="show(\'{key}\')">{text}</button>' for key, text in buttons
    ) + "</div>"
    filters = """<script>function show(key) {
  for (const card of document.querySelectorAll('.card')) card.hidden = key !== 'all' && !card.classList.contains(key);
}</script>"""
    count_alerts = sum(row["deviation_request"] for row in rows)
    count_episodes = sum(row["deviation_alert"] for row in rows)
    count_active = sum(row["state"] == "deviation" for row in rows)
    description = (
        f"<p>已重放 {len(rows)} / {len(history)} 帧，{count_episodes} 段疑似偏离，模拟提醒请求 <b>{count_alerts}</b> 次，"
        f"疑似偏离 {count_active} 帧。蓝色为方向指令，红色为偏离提醒，黄色为停步或避障。点击缩略图查看原图。</p>"
        "<p>白底区的 #数字是从 0 开始的记忆关键帧索引，frame_*.jpg 是参考图片文件名。"
        "播报使用历史 CAT-Seg 通行扇区和录制时间模拟，旧日志仅把原 direction 帧视为有效。</p>"
        '<p><a href="../../index.html">跨路线汇总</a> · <a href="visibility.html">原可见度回放</a>'
        + (' · <a href="reliability.csv">下载逐帧数据 CSV</a> · <a href="distance_timeline.png">查看时间曲线原图</a>' if rows else "")
        + "</p>"
    )
    plot = '<img class="plot" src="distance_timeline.png" alt="最近两点距离与模拟提醒时间曲线">' if rows else ""
    content = page(f"{label}｜LoTIS 逐帧模拟提醒", description + plot + controls
                   + '<div class="grid">' + "".join(items) + "</div>" + filters, GALLERY_STYLE)
    route_index = route / "index.html"
    legacy = route / "visibility.html"
    if route_index.exists() and not legacy.exists():
        legacy.write_bytes(route_index.read_bytes())
    route_index.write_text(content, encoding="utf-8")
    (route / "reliability.html").write_text(content, encoding="utf-8")


def summarize(label: str, run: str, history: list[dict], rows: list[dict]) -> dict:
    states = Counter(row["state"] for row in rows if row["fresh_assumed"])
    alerts = [row for row in rows if row["deviation_alert"]]
    first_tracking = next((row for row in rows if row["can_guide"]), {})
    first_instruction = next((row for row in rows if row["command_color"] == "guidance"), {})
    first_old_alert = next((row for row in history if row["trigger"] == "True"), {})
    old_active = [row["active"] == "True" for row in history]
    return {
        "route": label, "run": run, "frames": len(history), "replayed": len(rows),
        "eligible_frames": sum(row["fresh_assumed"] for row in rows),
        "old_episodes": sum(active and (i == 0 or not old_active[i - 1]) for i, active in enumerate(old_active)),
        "old_requests": sum(row["trigger"] == "True" for row in history),
        "new_alerts": len(alerts), "new_deviation_requests": sum(row["deviation_request"] for row in rows),
        "new_deviation_frames": states["deviation"],
        "guidance_frames": sum(row["can_guide"] for row in rows),
        "first_old_alert_frame": first_old_alert.get("image", ""),
        "first_old_alert_elapsed_s": first_old_alert.get("elapsed_s", ""),
        "first_direction_frame": first_instruction.get("image", ""),
        "first_tracking_frame": first_tracking.get("image", ""),
        "first_alert_frame": alerts[0]["image"] if alerts else "",
        "first_alert_elapsed_s": alerts[0]["elapsed_s"] if alerts else "",
    }


def write_summary(summaries: list[dict]):
    write_csv(REPORT / "reliability_summary.csv", summaries)
    items = []
    for row in summaries:
        run = row["run"]
        first = row["first_alert_frame"]
        first_old = row["first_old_alert_frame"]
        first_direction = row["first_direction_frame"]
        started = row["first_tracking_frame"]
        values = (
            f'<a href="routes/{run}/index.html">{html.escape(row["route"])}</a>',
            f'{row["replayed"]} / {row["frames"]}', row["eligible_frames"], row["old_episodes"], row["old_requests"],
            row["new_alerts"] if row["replayed"] else "待重放",
            row["new_deviation_requests"] if row["replayed"] else "—",
            row["guidance_frames"] if row["replayed"] else "—",
            row["new_deviation_frames"] if row["replayed"] else "—",
            f'<a href="routes/{run}/reliability_frames/{first_direction.removeprefix("frame_")}">{first_direction}</a>' if first_direction else "—",
            f'<a href="routes/{run}/reliability_frames/{started.removeprefix("frame_")}">{started}</a>' if started else "—",
            f'<a href="routes/{run}/frames/{first_old.removeprefix("frame_")}">{row["first_old_alert_elapsed_s"]} 秒</a>' if first_old else "—",
            f'<a href="routes/{run}/reliability_frames/{first.removeprefix("frame_")}">{row["first_alert_elapsed_s"]} 秒</a>' if first else "—",
        )
        items.append("<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>")
    complete = sum(row["replayed"] for row in summaries)
    total = sum(row["frames"] for row in summaries)
    description = (
        f"<p>已重放 <strong>{complete} / {total}</strong> 帧。每帧都生成播报请求。首次定位、证据不足及偏离确认前沿用原 LoTIS 方向，经 CAT-Seg 后播报。"
        f"确认和恢复使用两点距离小于 {CONFIRM_DISTANCE:.2f}，跟随时在可信位置前后 {PROGRESS_WINDOW} 个关键帧内"
        f"使用两点距离小于 {TRACKING_DISTANCE:.2f}，索引差均不超过 {MAX_PAIR_GAP}。"
        f"全局最近点距离达到 {LOST_DISTANCE:.2f} 或出现窗口外强匹配时计入强失配，连续 {CONFIRMATIONS} 帧才提醒。"
        f"确认偏离且该帧仍不可信时，每帧请求播报「{DEVIATION_PROMPT}」。恢复确认期间，有本地匹配的帧沿用原方向。</p>"
        "<p>点击路线查看时间曲线和全部逐帧图片。点击首次提醒时间可直接打开带标注的缩略图。</p>"
        '<p><a href="reliability_summary.csv">下载汇总 CSV</a> · '
        '<a href="reliability_replay.csv">下载逐帧对照 CSV</a> · <a href="summary.csv">旧规则汇总</a></p>'
    )
    headers = ("路线", "重放 / 原始帧", "有效帧", "旧规则提醒段", "旧规则请求帧", "两点规则提醒段", "两点规则请求帧",
               "通过记忆判断帧", "疑似偏离帧", "首次方向指令", "首次确认", "首次旧提醒", "首次新提醒")
    notes = ("<p>首次提醒时间从原图录制开始计算。提醒段数统计状态进入次数，请求帧数包含持续偏离时的重复播报。"
             "方向和播报请求使用归档 LoTIS 输出、CAT-Seg 通行扇区和录制时间模拟。"
             "B8→B7 的旧分割日志缺少帧编号，通行扇区配对为近似。实际播放和误报率需要现场记录与人工标注。</p>")
    (REPORT / "index.html").write_text(page("LoTIS 可信记忆跨路线回放", description + table(headers, items) + notes), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=REPORT / "playback_replay")
    parser.add_argument("--output", type=Path, help="Write the per-frame comparison CSV")
    parser.add_argument("--report", action="store_true", help="Update the cross-route HTML report and CSVs")
    args = parser.parse_args(argv)
    all_rows, summaries = [], []
    for label, run, _, _ in RUNS:
        history, rows = replay_run(run, args.captures)
        summary = summarize(label, run, history, rows)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False))
        all_rows.extend({"route": label, **row} for row in rows)
        if args.report:
            write_route_page(label, run, rows, history)
    if args.output:
        write_csv(args.output, all_rows)
    if args.report:
        write_csv(REPORT / "reliability_replay.csv", all_rows)
        write_summary(summaries)


if __name__ == "__main__":
    main()
