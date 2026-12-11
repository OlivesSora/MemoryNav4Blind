"""Replay archived, pre-avoidance LoTIS directions with a scalar Kalman filter."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter_ns

from memory_nav.segmentation.geometry import angle_to_clock, clock_to_angle_deg

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "memory_nav" / "analysis"
RUN = ANALYSIS / "intent-lotis-9cc1kl1x_b7_shazhufen"
FRAMES = ROOT / "video_output" / "20261126_154445_frames_b7_shazhufen"
OUTPUT = ANALYSIS / "kalman_lotis_b7_shazhufen"
PROCESS_VARIANCES = (2.5, 10, 40, 160)
REFERENCE_Q = 10
MEASUREMENT_VARIANCE = INITIAL_VARIANCE = 225
STABLE_COUNT = 3


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


class DirectionKalman:
    def __init__(self, process_variance):
        self.q = process_variance
        self.angle = None
        self.variance = INITIAL_VARIANCE

    def update(self, angle):
        if self.angle is None:
            self.angle = wrap(angle)
        else:
            predicted_variance = self.variance + self.q
            gain = predicted_variance / (predicted_variance + MEASUREMENT_VARIANCE)
            innovation = wrap(angle - self.angle)
            self.angle = wrap(self.angle + gain * innovation)
            self.variance = (1.0 - gain) * predicted_variance
        return self.angle


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_archive(log_path, frames, audit):
    timestamps_path = frames / "timestamps.json"
    audit["inputs"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (log_path, timestamps_path)
    }
    timestamps = json.loads(timestamps_path.read_text(encoding="utf-8"))["timestamps"]
    audit["timestamp_count"] = len(timestamps)
    audit["jpeg_count"] = sum(1 for _ in frames.glob("frame_*.jpg"))
    for index, timestamp in enumerate(timestamps):
        if not math.isfinite(timestamp) or (index and timestamp <= timestamps[index - 1]):
            audit["errors"].append(f"Invalid timestamp at image index {index}: {timestamp}")
    source = log_path.read_text(encoding="utf-8")
    fovs = {float(value) for value in re.findall(r"\bhfov_deg=([\d.]+)", source)}
    if len(fovs) != 1 or not 0 < next(iter(fovs)) < 180:
        raise ValueError(f"Expected one valid horizontal field of view, found {sorted(fovs)}")
    audit["hfov_deg"] = hfov = fovs.pop()
    projection_scale = math.tan(math.radians(hfov) / 2)
    decoder = json.JSONDecoder()
    rows = []
    previous_query = 0
    for line_number, line in enumerate(source.splitlines(), 1):
        if not line.startswith("{"):
            continue
        try:
            record, _ = decoder.raw_decode(line)
            query = record["query"]
            if type(query) is not int or query <= previous_query or query > len(timestamps):
                raise ValueError(f"Duplicate, out-of-order or unaligned query {query}")
            previous_query = query
            index = query - 1
            image = f"frame_{index:06d}.jpg"
            if not (frames / image).is_file():
                raise ValueError(f"Query {query} has no image {image}")
            status = record["status"]
            logged_angle = record.get("angle_deg")
            segmentation = record.get("segmentation", {})
            reference_clock = segmentation.get("command_clock")
            angle = clock = None
            if status in ("direction", "mask_unavailable"):
                coords = record.get("target_coords")
                if (not isinstance(coords, list) or len(coords) != 2
                        or not all(math.isfinite(value) and abs(value) <= 1 for value in coords)
                        or logged_angle is None or not math.isfinite(logged_angle)):
                    audit["missing_angles"].append(query)
                else:
                    angle = math.degrees(math.atan(coords[1] * projection_scale))
                    if abs(angle - logged_angle) > 0.00500001:
                        raise ValueError(f"Query {query} angle differs from archived projection")
                    clock = angle_to_clock(angle)
                    if reference_clock is not None and clock != reference_clock:
                        raise ValueError(f"Query {query} clock {clock} differs from archived {reference_clock}")
            rows.append({
                "query": query, "frame_index": index, "image": image,
                "time_s": timestamps[index], "historical_status": status,
                "matched_frame": record.get("matched_frame"), "target_frame": record.get("target_frame"),
                "visibility_fallback": record.get("visibility_fallback"),
                "logged_angle_deg": logged_angle, "archive_preavoidance_clock": reference_clock,
                "archive_mask_frame": record.get("segmentation_frame"),
                "archive_final_clock": record.get("clock"),
                "raw_angle_deg": angle, "original_clock": clock,
            })
        except (KeyError, TypeError, ValueError) as error:
            audit["errors"].append(f"Line {line_number}: {error}")
    return rows


def replay(samples, q):
    estimator = DirectionKalman(q)
    angles = []
    timings = []
    for sample in samples:
        before = perf_counter_ns()
        angle = estimator.update(sample["raw_angle_deg"])
        timings.append((perf_counter_ns() - before) / 1000)
        angles.append(angle)
    return angles, [angle_to_clock(angle) for angle in angles], timings


def direction_metrics(clocks, timestamps, gap_limit):
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    distances = [
        abs(wrap(clock_to_angle_deg(b) - clock_to_angle_deg(a)))
        for a, b in zip(clocks, clocks[1:])
    ]
    returns = [
        clocks[i] == clocks[i + 2] and distances[i] == 30
        for i in range(len(clocks) - 2)
    ]
    kept = [distance for distance, gap in zip(distances, gaps) if gap <= gap_limit]
    kept_duration = sum(gap for gap in gaps if gap <= gap_limit)
    switches = sum(distance > 0 for distance in distances)
    return {
        "switches": switches, "adjacent_returns": sum(returns),
        "switches_per_s": switches / (timestamps[-1] - timestamps[0]),
        "mean_clock_change_deg": mean(distances),
        "short_gap_switches": sum(distance > 0 for distance in kept),
        "short_gap_adjacent_returns": sum(
            returned and max(gaps[i:i + 2]) <= gap_limit
            for i, returned in enumerate(returns)
        ),
        "short_gap_switches_per_s": sum(d > 0 for d in kept) / kept_duration,
        "short_gap_mean_clock_change_deg": mean(kept),
    }


def clock_runs(clocks):
    start = 0
    for clock, group in groupby(clocks):
        end = start + sum(1 for _ in group)
        yield clock, start, end
        start = end


def responses(samples, original_clocks, configurations):
    runs = list(clock_runs(original_clocks))
    for previous, current in zip(runs, runs[1:]):
        previous_clock, previous_start, previous_end = previous
        target, start, end = current
        if min(previous_end - previous_start, end - start) < STABLE_COUNT:
            continue
        for name, clocks in configurations.items():
            first = next((i for i in range(start, end - STABLE_COUNT + 1)
                          if all(clock == target for clock in clocks[i:i + STABLE_COUNT])), None)
            yield {
                "configuration": name, "from_clock": previous_clock, "target_clock": target,
                "onset_query": samples[start]["query"], "onset_time_s": samples[start]["time_s"],
                "target_segment_last_query": samples[end - 1]["query"],
                "target_segment_last_time_s": samples[end - 1]["time_s"],
                "response_query": None if first is None else samples[first]["query"],
                "delay_s": None if first is None else samples[first]["time_s"] - samples[start]["time_s"],
            }


def switch_diagnostics(samples):
    for previous, current in zip(samples, samples[1:]):
        a, b = previous["original_clock"], current["original_clock"]
        if a == b:
            continue
        yield {
            "from_query": previous["query"], "to_query": current["query"],
            "time_s": current["time_s"], "from_clock": a, "to_clock": b,
            "angle_change_deg": abs(wrap(current["raw_angle_deg"] - previous["raw_angle_deg"])),
            "from_boundary_distance_deg": abs((previous["raw_angle_deg"] % 30) - 15),
            "to_boundary_distance_deg": abs((current["raw_angle_deg"] % 30) - 15),
            "matched_frame_changed": previous["matched_frame"] != current["matched_frame"],
            "target_frame_changed": previous["target_frame"] != current["target_frame"],
        }


def plot_directions(output, timestamps, original, filtered):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    hour_positions = [int(clock_to_angle_deg(clock) / 30) for clock in original + filtered]
    hours = list(range(min(hour_positions), max(hour_positions) + 1))
    span = timestamps[-1] - timestamps[0]
    # Both exports use the same limits, locator and margins.
    x_limits = (timestamps[0] - 0.02 * span, timestamps[-1] + 0.02 * span)
    for title, filename, series, color in (
        ("Original Navigation Direction", "original_navigation_direction", original, "#235a89"),
        ("Kalman-Filtered Navigation Direction", "kalman_filtered_navigation_direction", filtered, "#11725f"),
    ):
        fig, axes = plt.subplots(figsize=(12, 4))
        fig.subplots_adjust(left=.085, right=.98, top=.87, bottom=.18)
        axes.scatter(timestamps, [clock_to_angle_deg(clock) / 30 for clock in series],
                     s=14, color=color, alpha=.8, linewidths=0, zorder=3)
        axes.xaxis.set_major_locator(MaxNLocator(nbins=10))
        axes.set(xlim=x_limits, ylim=(hours[0] - .45, hours[-1] + .45),
                 xlabel="Time (s)", ylabel="Navigation Direction", title=title)
        axes.set_yticks(hours, [f"{hour % 12 or 12} o'clock" for hour in hours])
        axes.grid(alpha=.22)
        fig.savefig(output / f"{filename}.png", dpi=300)
        fig.savefig(output / f"{filename}.pdf")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=RUN / "dispatcher-child.log")
    parser.add_argument("--frames", type=Path, default=FRAMES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit = {"errors": [], "missing_angles": []}
    audit_path = args.output / "alignment_audit.json"
    try:
        rows = load_archive(args.log, args.frames, audit)
    except (OSError, KeyError, TypeError, ValueError) as error:
        audit["errors"].append(str(error))
        write_json(audit_path, audit)
        parser.exit(1, f"Input validation failed. See {audit_path}\n")
    samples = [row for row in rows if row["original_clock"] is not None]
    audit.update(record_count=len(rows), sample_count=len(samples),
                 status_counts=dict(Counter(row["historical_status"] for row in rows)),
                 checked_archive_clocks=sum(row["archive_preavoidance_clock"] is not None for row in samples),
                 same_frame_mask_count=sum(str(row["query"]) == row["archive_mask_frame"] for row in rows))
    if len(samples) < 3:
        audit["errors"].append("At least three valid aligned direction records are required")
    write_json(audit_path, audit)
    if audit["errors"]:
        parser.exit(1, f"Input validation failed. See {audit_path}\n")

    timestamps = [row["time_s"] for row in samples]
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    gap_limit = 3 * median(gaps)
    audit.update(time_start_s=timestamps[0], time_end_s=timestamps[-1], gap_median_s=median(gaps),
                 gap_max_s=max(gaps), short_gap_limit_s=gap_limit,
                 long_gap_count=sum(gap > gap_limit for gap in gaps))
    write_json(audit_path, audit)
    original = [row["original_clock"] for row in samples]
    configurations = {"original": original}
    timings = {}
    for q in PROCESS_VARIANCES:
        name = f"q{q}"
        angles, clocks, elapsed = replay(samples, q)
        configurations[name] = clocks
        timings[name] = (median(elapsed[1:]), quantiles(elapsed[1:], n=100, method="inclusive")[94])
        for row in rows:
            row[f"{name}_angle_deg"] = row[f"{name}_clock"] = None
        for row, angle, clock in zip(samples, angles, clocks):
            row[f"{name}_angle_deg"] = angle
            row[f"{name}_clock"] = clock

    events = list(responses(samples, original, configurations))
    summary = []
    for name, clocks in configurations.items():
        matching_events = [event for event in events if event["configuration"] == name]
        delays = [event["delay_s"] for event in matching_events if event["delay_s"] is not None]
        median_us, p95_us = timings.get(name, (None, None))
        summary.append({
            "configuration": name, **direction_metrics(clocks, timestamps, gap_limit),
            "turn_proxy_events": len(matching_events), "turn_proxy_missed": len(matching_events) - len(delays),
            "turn_proxy_median_delay_s": median(delays) if delays else None,
            "turn_proxy_max_delay_s": max(delays) if delays else None,
            "filter_median_us": median_us, "filter_p95_us": p95_us,
        })
    write_csv(args.output / "directions.csv", rows)
    write_csv(args.output / "metrics.csv", summary)
    write_csv(args.output / "turn_response.csv", events, (
        "configuration", "from_clock", "target_clock", "onset_query", "onset_time_s",
        "target_segment_last_query", "target_segment_last_time_s", "response_query", "delay_s",
    ))
    write_csv(args.output / "original_switches.csv", list(switch_diagnostics(samples)), (
        "from_query", "to_query", "time_s", "from_clock", "to_clock", "angle_change_deg",
        "from_boundary_distance_deg", "to_boundary_distance_deg",
        "matched_frame_changed", "target_frame_changed",
    ))
    plot_directions(args.output, timestamps, original, configurations[f"q{REFERENCE_Q}"])
    print(f"{len(samples)} aligned directions from {len(rows)} log records. Output {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
