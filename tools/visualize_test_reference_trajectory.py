"""Show a test JSONL trajectory and a reference_trajectory.json on one map.

Run with the school data used during development::

    python3 -m memory_nav.tools.visualize_test_reference_trajectory

Or supply another pair of files with --test, --reference, and --output.

The coordinates are [longitude, latitude] in GCJ-02. The generated HTML is
self-contained apart from the Leaflet library and Gaode map tiles, which need
an internet connection when the page is opened.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST = PROJECT_ROOT / "memory_nav/analysis/test_0924/follow-20260924_204942/output.jsonl"
DEFAULT_REFERENCE = PROJECT_ROOT / "memory_nav/routes/school/reference_trajectory.json"
GAODE_TILES = (
    "https://webrd01.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1"
    "&style=8&x={x}&y={y}&z={z}"
)


def coordinate(value: Any) -> list[float] | None:
    """Return a finite [longitude, latitude] pair, or None."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        longitude, latitude = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(longitude) and math.isfinite(latitude)):
        return None
    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
        return None
    return [longitude, latitude]


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_reference(path: Path) -> tuple[list[dict[str, Any]], str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("points"), list):
        raise ValueError(f"{path}: expected an object with a points array")
    points = []
    for index, point in enumerate(document["points"]):
        if not isinstance(point, dict):
            continue
        position = coordinate([point.get("longitude"), point.get("latitude")])
        if position is None:
            continue
        points.append({
            "index": point.get("index", index),
            "pos": position,
            "s_m": finite_number(point.get("s_m")),
            "bearing": finite_number(point.get("heading_deg")),
            "quality": point.get("quality"),
            "anchor_id": point.get("anchor_id"),
        })
    if not points:
        raise ValueError(f"{path}: no valid reference points")
    return points, str(document.get("coordinate_system", "unknown"))


def read_test(path: Path) -> tuple[list[dict[str, Any]], int]:
    points = []
    row_count = 0
    with path.open(encoding="utf-8") as handle:
        for row_count, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{row_count}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{row_count}: expected a JSON object")
            position = coordinate(row.get("current_pos"))
            if position is None:
                continue
            points.append({
                "line": row_count,
                "pos": position,
                "projected": coordinate(row.get("projected_pos")),
                "lookahead": coordinate(row.get("lookahead_point")),
                "time": row.get("log_time"),
                "guide": row.get("guide"),
                "route_instruction": row.get("route_instruction"),
                "gps_action": row.get("gps_action"),
                "bearing": finite_number(row.get("cur_bearing")),
                "progress": finite_number(row.get("route_progress")),
                "cross_track_error": finite_number(row.get("cross_track_error")),
            })
    if not points:
        raise ValueError(f"{path}: no valid current_pos in JSONL")
    return points, row_count


def haversine_m(a: list[float], b: list[float]) -> float:
    lat1, lat2 = math.radians(a[1]), math.radians(b[1])
    delta_lat = lat2 - lat1
    delta_lon = math.radians(b[0] - a[0])
    h = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 2 * 6_371_000 * math.asin(min(1, math.sqrt(h)))


def path_length_m(points: list[dict[str, Any]]) -> float:
    return sum(haversine_m(a["pos"], b["pos"]) for a, b in zip(points, points[1:]))


def embedded_json(value: Any) -> str:
    # Avoid ending the script element if a log message contains HTML markup.
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>测试轨迹与参考轨迹</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
  <script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * { box-sizing: border-box; }
    html, body, #map { width: 100%; height: 100%; margin: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Microsoft YaHei", sans-serif; color: #1f2937; }
    .panel { position: fixed; top: 12px; left: 12px; z-index: 1000; width: min(365px, calc(100vw - 24px)); max-height: calc(100vh - 24px); overflow-y: auto; padding: 14px; border-radius: 8px; background: rgba(255,255,255,.96); box-shadow: 0 2px 12px #0003; font-size: 13px; }
    h1 { font-size: 18px; margin: 0 0 6px; }
    .muted { color: #596579; overflow-wrap: anywhere; }
    .legend { display: flex; gap: 12px; margin: 10px 0; flex-wrap: wrap; }
    .swatch { display: inline-block; width: 20px; height: 4px; vertical-align: middle; margin-right: 4px; }
    .control { margin: 11px 0 6px; display: flex; align-items: center; gap: 7px; }
    input[type=range] { flex: 1; min-width: 0; }
    button { cursor: pointer; padding: 4px 8px; }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; }
    th, td { padding: 4px 2px; border-top: 1px solid #e5e7eb; text-align: left; vertical-align: top; overflow-wrap: anywhere; }
    th { width: 38%; color: #596579; font-weight: 500; }
    .leaflet-control-layers { font-size: 13px; }
    @media (max-width: 600px) { .panel { top: auto; bottom: 10px; max-height: 45vh; } }
  </style>
</head>
<body>
  <div id="map"></div>
  <aside class="panel">
    <h1>测试轨迹与参考轨迹</h1>
    <div id="files" class="muted"></div>
    <div class="legend"><span><i class="swatch" style="background:#1976d2"></i>参考轨迹</span><span><i class="swatch" style="background:#ef6c00"></i>测试轨迹</span></div>
    <div id="summary"></div>
    <div class="control"><button id="prev" title="上一条">◀</button><input id="step" type="range" min="0" value="0"><button id="next" title="下一条">▶</button></div>
    <div id="step-label" class="muted"></div>
    <table id="detail"></table>
    <p class="muted">拖动滑块查看每条有效定位。点击地图上的采样点可跳转；右上角可开关各图层。朝向箭头默认隐藏，角度以正北为 0°、顺时针增加。底图需要联网。</p>
  </aside>
  <script>
    const data = __DATA__;
    const reference = data.reference;
    const test = data.test;
    const at = p => [p[1], p[0]];
    const asText = value => value == null || value === '' ? '—' : String(value);
    const metres = value => value == null ? '—' : `${Number(value).toFixed(1)} m`;
    const map = L.map('map', {preferCanvas: true, maxZoom: 22});
    L.tileLayer('__GAODE_TILES__', {maxZoom: 22, maxNativeZoom: 18, attribution: '高德地图'}).addTo(map);
    const refLayer = L.layerGroup().addTo(map);
    const testLayer = L.layerGroup().addTo(map);
    const projectedLayer = L.layerGroup();
    const lookaheadLayer = L.layerGroup();
    const referenceBearingLayer = L.layerGroup();
    const testBearingLayer = L.layerGroup();
    const selectedBearingLayer = L.layerGroup().addTo(testBearingLayer);
    const sampleLayer = L.layerGroup().addTo(map);
    const selectedLayer = L.layerGroup().addTo(map);
    L.control.layers(null, {
      '参考轨迹': refLayer, '测试轨迹': testLayer,
      '投影点轨迹': projectedLayer, '前视点轨迹': lookaheadLayer,
      '参考朝向（heading_deg）': referenceBearingLayer,
      '测试朝向（cur_bearing）': testBearingLayer,
      '起终点与采样点': sampleLayer, '当前选中点': selectedLayer
    }, {collapsed: false}).addTo(map);

    function line(points, layer, color, options = {}) {
      if (points.length) L.polyline(points.map(at), {color, weight: 4, opacity: .86, ...options}).addTo(layer);
    }
    // Compass bearing: 0° is north, increasing clockwise. Lengths are in metres.
    function destination(pos, bearing, metres) {
      const radians = Math.PI / 180;
      const lat1 = pos[1] * radians;
      const lon1 = pos[0] * radians;
      const theta = bearing * radians;
      const delta = metres / 6371000;
      const lat2 = Math.asin(Math.sin(lat1) * Math.cos(delta) + Math.cos(lat1) * Math.sin(delta) * Math.cos(theta));
      const lon2 = lon1 + Math.atan2(Math.sin(theta) * Math.sin(delta) * Math.cos(lat1),
                                     Math.cos(delta) - Math.sin(lat1) * Math.sin(lat2));
      return [lon2 / radians, lat2 / radians];
    }
    function addBearing(pos, bearing, layer, color, length = 7) {
      if (bearing == null) return;
      const tip = destination(pos, bearing, length);
      const left = destination(tip, bearing + 150, length * .3);
      const right = destination(tip, bearing - 150, length * .3);
      L.polyline([at(pos), at(tip)], {color, weight: 2, opacity: .95, interactive: false}).addTo(layer);
      L.polygon([at(tip), at(left), at(right)],
                {color, weight: 1, fillColor: color, fillOpacity: .95, interactive: false}).addTo(layer);
    }
    function circle(pos, layer, color, radius, label, onClick) {
      const marker = L.circleMarker(at(pos), {radius, color, weight: 2, fillColor: '#fff', fillOpacity: 1}).addTo(layer);
      if (label) {
        const tooltip = document.createElement('span');
        tooltip.textContent = label;
        marker.bindTooltip(tooltip);
      }
      if (onClick) marker.on('click', onClick);
      return marker;
    }
    function setRows(selector, rows) {
      const table = document.querySelector(selector);
      table.replaceChildren();
      for (const [name, value] of rows) {
        const tr = document.createElement('tr');
        const th = document.createElement('th');
        const td = document.createElement('td');
        th.textContent = name;
        td.textContent = asText(value);
        tr.append(th, td);
        table.append(tr);
      }
    }
    function referencePopup(point) {
      return `参考点 #${point.index} · 累计 ${metres(point.s_m)} · 质量 ${asText(point.quality)} · 锚点 ${asText(point.anchor_id)}`;
    }
    line(reference.map(p => p.pos), refLayer, '#1976d2', {weight: 5});
    line(test.map(p => p.pos), testLayer, '#ef6c00', {weight: 5});
    line(test.map(p => p.projected).filter(Boolean), projectedLayer, '#a855f7', {weight: 2, dashArray: '5 6'});
    line(test.map(p => p.lookahead).filter(Boolean), lookaheadLayer, '#06b6d4', {weight: 2, dashArray: '3 6'});
    reference.forEach((point, i) => {
      if (i === 0 || i === reference.length - 1 || i % 2 === 0)
        addBearing(point.pos, point.bearing, referenceBearingLayer, '#1976d2');
      if (i !== 0 && i !== reference.length - 1 && i % 5 !== 0) return;
      circle(point.pos, sampleLayer, '#1976d2', i === 0 || i === reference.length - 1 ? 7 : 3, referencePopup(point));
    });
    const stride = Math.max(1, Math.ceil(test.length / 100));
    const bearingStride = Math.max(1, Math.ceil(test.length / 40));
    test.forEach((point, i) => {
      if (i === 0 || i === test.length - 1 || i % bearingStride === 0)
        addBearing(point.pos, point.bearing, testBearingLayer, '#ef6c00');
      if (i !== 0 && i !== test.length - 1 && i % stride !== 0) return;
      circle(point.pos, sampleLayer, '#ef6c00', i === 0 || i === test.length - 1 ? 7 : 3,
             `测试日志第 ${point.line} 行 · ${asText(point.time)}`, () => select(i));
    });
    const bounds = L.latLngBounds(reference.concat(test).map(p => at(p.pos)));
    map.fitBounds(bounds, {padding: [35, 35]});

    document.querySelector('#files').textContent = `${data.testName}  /  ${data.referenceName}  ·  ${data.coordinateSystem}`;
    document.querySelector('#summary').textContent =
      `参考 ${reference.length} 点、${metres(data.referenceLength)}；测试日志 ${data.rowCount} 行，` +
      `有效定位 ${test.length} 点、${metres(data.testLength)}。`;
    const slider = document.querySelector('#step');
    slider.max = test.length - 1;
    function select(index) {
      index = Math.max(0, Math.min(test.length - 1, index));
      slider.value = index;
      const point = test[index];
      document.querySelector('#step-label').textContent = `有效定位 ${index + 1} / ${test.length} · 原日志第 ${point.line} 行`;
      setRows('#detail', [
        ['时间', point.time], ['当前位置', point.pos.map(x => x.toFixed(7)).join(', ')],
        ['引导', point.guide], ['路线指令', point.route_instruction], ['GPS 动作', point.gps_action],
        ['朝向', point.bearing == null ? null : `${point.bearing.toFixed(1)}°`],
        ['路线进度', point.progress == null ? null : `${(point.progress * 100).toFixed(1)}%`],
        ['横向误差', metres(point.cross_track_error)]
      ]);
      selectedLayer.clearLayers();
      selectedBearingLayer.clearLayers();
      addBearing(point.pos, point.bearing, selectedBearingLayer, '#c2410c', 11);
      circle(point.pos, selectedLayer, '#ef6c00', 9, '当前位置');
      if (point.projected) {
        circle(point.projected, selectedLayer, '#a855f7', 6, '路线投影点');
        L.polyline([at(point.pos), at(point.projected)], {color: '#a855f7', weight: 2, dashArray: '4 4'}).addTo(selectedLayer);
      }
      if (point.lookahead) circle(point.lookahead, selectedLayer, '#06b6d4', 6, '前视点');
      if (!map.getBounds().contains(at(point.pos))) map.panTo(at(point.pos));
    }
    slider.addEventListener('input', () => select(Number(slider.value)));
    document.querySelector('#prev').addEventListener('click', () => select(Number(slider.value) - 1));
    document.querySelector('#next').addEventListener('click', () => select(Number(slider.value) + 1));
    select(0);
  </script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST, help="test output.jsonl")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="reference_trajectory.json")
    parser.add_argument("--output", type=Path, help="HTML output; defaults to <test directory>/trajectory_comparison.html")
    args = parser.parse_args(argv)
    try:
        reference, coordinate_system = read_reference(args.reference)
        if coordinate_system != "GCJ-02":
            raise ValueError(f"reference coordinate system is {coordinate_system!r}; Gaode tiles expect GCJ-02")
        test, row_count = read_test(args.test)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    output = args.output or args.test.parent / "trajectory_comparison.html"
    payload = {
        "reference": reference, "test": test, "rowCount": row_count,
        "referenceLength": reference[-1]["s_m"] if reference[-1]["s_m"] is not None else path_length_m(reference),
        "testLength": path_length_m(test), "coordinateSystem": coordinate_system,
        "testName": args.test.name, "referenceName": args.reference.name,
    }
    html = HTML.replace("__GAODE_TILES__", GAODE_TILES).replace("__DATA__", embedded_json(payload))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"{output} (reference {len(reference)} points; test {len(test)}/{row_count} valid positions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
