"""Run LoTIS live navigation with the shared walkable-segmentation guard."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from lotis import memory_nav as lotis
from memory_nav.config import load_config
from memory_nav.interaction.voice_prompt import Prompt
from memory_nav.replay.replay_nav_seg import build_guard, parse_args as parse_seg_args
from memory_nav.replay.lotis_route_reliability import (
    DEVIATION_PROMPT, DEVIATION_PROMPT_KEY, NO_ROUTE_PROMPT, STALE_FRAME_PROMPT,
    LoTISRouteMonitor, trusted_forward_target,
)
from memory_nav.replay.instruction_smoothing import DirectionKalman, DirectionSmoother
from memory_nav.segmentation.geometry import angle_to_clock

LOGGER = logging.getLogger(__name__)


class GoalDetector:
    """Confirm that LoTIS repeatedly matches the final reference image."""

    def __init__(self, goal_frame, confirmations=3):
        self.goal_frame = goal_frame
        self.confirmations = confirmations
        self.consecutive = 0

    def update(self, instruction, fresh):
        at_goal = (
            fresh
            and instruction.get("status") == "direction"
            and not instruction.get("visibility_fallback", True)
            and instruction.get("matched_frame") == self.goal_frame
        )
        self.consecutive = self.consecutive + 1 if at_goal else 0
        return self.consecutive >= self.confirmations


async def wait_for_frame_mask(provider, frame_id, deadline):
    """Wait for the current frame without submitting it again."""
    while time.monotonic() < deadline:
        observation = provider.latest_observation()
        if observation is not None and observation.frame_id == frame_id:
            return observation
        await asyncio.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
    return None


def trusted_direction(result, reference, closest, hfov_deg):
    guidance = trusted_forward_target(result.distances, result.coords, closest, hfov_deg)
    if guidance is None:
        return {"status": "no_match", "clock": None}
    target, angle, clock = guidance
    return {
        "status": "direction",
        "matched_frame": reference[closest].name,
        "target_frame": reference[target].name,
        "target_coords": result.coords[target].tolist(),
        "target_visibility": round(float(result.visibility[target]), 4),
        "target_distance": round(float(result.distances[target]), 4),
        "angle_deg": round(angle, 2),
        "clock": clock,
        "instruction": f"{clock}点方向直行",
    }


async def send_prompts(client, prompts):
    for prompt in prompts:
        try:
            await client.play_text(prompt.text, need_feedback=False)
        except RuntimeError:
            LOGGER.exception("LoTIS 播报请求发送失败 %s", prompt.key)


async def follow_live(args, navigate, visualize):
    client = await lotis.connect_gateway(args.blind_nav_server)
    reference = lotis.list_image_files(args.trajectory)
    if len(reference) < 2:
        raise ValueError("参考路线至少需要两张图像")
    goal_detector = GoalDetector(reference[-1].name)
    route_monitor = LoTISRouteMonitor()
    config = load_config(args.memory_nav_config)
    mode = config.get("lotis", {}).get("direction_filter", "confirmation")
    kalman = DirectionKalman() if mode == "kalman" else None
    LOGGER.info("LoTIS 方向平滑模式 %s", mode)
    direction_smoother = DirectionSmoother(confirmations=2)
    keyframes = None
    seg_options = ["--route-id", "lotis", "--seg-online"]
    run_dir = os.environ.get("LOTIS_RUN_DIR")
    if run_dir:
        seg_options += ["--seg-socket", str(Path(run_dir) / "catseg.sock"),
                        "--seg-vis-dir", str(Path(run_dir) / "seg_online")]
    seg_args = parse_seg_args(seg_options)
    guard = build_guard(seg_args, config)
    guard.provider.start()
    LOGGER.info("CAT-Seg 启动状态 %s", guard.provider.diagnostics())
    frame_stats = {"frames": 0, "stale_frames": 0, "last_frame": None, "last_frame_at": None,
                   "frame_age_ms": None, "lotis_inference_ms": None, "last_status": None}

    async def log_status():
        while True:
            await asyncio.sleep(5)
            stats = dict(frame_stats)
            last_frame_at = stats.pop("last_frame_at")
            stats["seconds_since_frame"] = (
                None if last_frame_at is None else round(time.monotonic() - last_frame_at, 2)
            )
            LOGGER.info("LoTIS 状态 %s CAT-Seg 状态 %s", stats, guard.provider.diagnostics())

    status_task = asyncio.create_task(log_status())
    try:
        async for image, frame, received_at in lotis.camera_frames(
            client, args.poll_interval, args.max_frame_age
        ):
            captured_at = time.monotonic() - max(0.0, (time.time_ns() - received_at) / 1e9)
            frame_stats.update(
                frames=frame_stats["frames"] + 1,
                last_frame=frame,
                last_frame_at=time.monotonic(),
                frame_age_ms=round((time.time_ns() - received_at) / 1e6, 1),
            )
            rgb = np.asarray(image)
            frame_id = str(frame)
            guard.provider.get_observation(frame_id, rgb, captured_at_s=captured_at)
            inference_started = time.monotonic()
            result, instruction = navigate(image)
            frame_stats["lotis_inference_ms"] = round((time.monotonic() - inference_started) * 1000, 1)
            instruction = dict(instruction)
            fresh = lotis.frame_is_fresh(received_at, args.max_frame_age)
            distances = result.distances if result is not None else None
            memory = route_monitor.update(distances, frame_id=received_at, fresh=fresh)
            instruction.update(
                memory_state=memory.state,
                memory_reason=memory.reason,
                memory_nearest_indices=memory.nearest_indices,
                memory_nearest_distances=memory.nearest_distances,
                memory_local_indices=memory.local_indices,
                memory_local_distances=memory.local_distances,
                memory_last_trusted_index=route_monitor.last_trusted_index,
                memory_consistent_count=route_monitor.consistent_count,
                memory_missing_count=route_monitor.missing_count,
                deviation_active=memory.state == "deviation",
            )
            trusted_goal = memory.supported and memory.matched_index == len(distances) - 1
            at_goal = goal_detector.update(instruction, trusted_goal)
            if at_goal and memory.can_guide:
                instruction.update(status="completed", clock=None, instruction="已到达目的地")
                frame_stats["last_status"] = "completed"
                prompt = Prompt("lotis:arrival", instruction["instruction"], 100)
                await send_prompts(client, [prompt])
                print(json.dumps({"query": frame, **instruction, "prompts": [asdict(prompt)]}, ensure_ascii=False), flush=True)
                LOGGER.info("LoTIS 已到达路线终点 %s", goal_detector.goal_frame)
                break
            if memory.can_guide:
                if keyframes is None:
                    # LoTIS's live entry point uniformly subsamples this sorted reference list.
                    selected = np.linspace(0, len(reference) - 1, len(distances), dtype=int)
                    keyframes = [reference[i] for i in selected]
                instruction.update(trusted_direction(result, keyframes, memory.matched_index, args.hfov_deg))
            prompts = []
            if not fresh or memory.reason == "duplicate_frame":
                direction_smoother.reset_candidate()
                frame_stats["stale_frames"] += 1
                instruction.update(status="mask_unavailable", clock=None, instruction=STALE_FRAME_PROMPT)
            elif memory.should_warn_deviation:
                direction_smoother.reset_candidate()
                instruction.update(status="deviation", clock=None, instruction=DEVIATION_PROMPT)
                prompts.append(Prompt(DEVIATION_PROMPT_KEY, DEVIATION_PROMPT, 95))
            elif instruction["status"] == "direction":
                raw_direction_clock = instruction["clock"]
                instruction["raw_direction_clock"] = raw_direction_clock
                if mode == "none":
                    smoothed_clock = raw_direction_clock
                elif kalman is None:
                    smoothed_clock = direction_smoother.preview(raw_direction_clock)
                else:
                    angle = kalman.update(instruction["angle_deg"])
                    instruction["kalman_angle_deg"] = round(angle, 2)
                    smoothed_clock = angle_to_clock(angle)
                instruction["clock"] = smoothed_clock
                instruction["instruction"] = f"{smoothed_clock}点方向直行"
                wait_started = time.monotonic()
                deadline = captured_at + min(
                    args.max_frame_age, guard.provider.max_mask_age_s
                )
                observation = await wait_for_frame_mask(guard.provider, frame_id, deadline)
                frame_stats["mask_wait_ms"] = round((time.monotonic() - wait_started) * 1000, 1)
                decision = None
                if observation is not None and lotis.frame_is_fresh(received_at, args.max_frame_age):
                    decision = guard.apply(
                        instruction["clock"], instruction["instruction"], frame_id,
                        require_same_frame=True,
                    )
                    if (
                        not lotis.frame_is_fresh(received_at, args.max_frame_age)
                        or observation.age_s() > guard.provider.max_mask_age_s
                    ):
                        decision = None
                if decision is None:
                    direction_smoother.reset_candidate()
                    if not lotis.frame_is_fresh(received_at, args.max_frame_age):
                        frame_stats["stale_frames"] += 1
                    instruction.update(status="mask_unavailable", clock=None, instruction=STALE_FRAME_PROMPT)
                else:
                    if mode == "confirmation":
                        direction_smoother.update(raw_direction_clock)
                    instruction.update(
                        clock=decision.command_clock,
                        instruction=decision.command_text,
                        segmentation=decision.result.to_dict(),
                        segmentation_frame=observation.frame_id,
                        segmentation_age_ms=round(observation.age_s() * 1000, 1),
                    )
                    prompts.extend(decision.prompts)
            else:
                direction_smoother.reset_candidate()
                instruction["instruction"] = NO_ROUTE_PROMPT
            if kalman is not None and instruction["status"] != "direction":
                # Discard estimates across stale masks, deviations and lost matches.
                kalman = DirectionKalman()
            frame_stats["last_status"] = instruction["status"]
            if not prompts:
                prompts.append(Prompt(f"lotis:{instruction['status']}:{instruction.get('clock')}",
                                      instruction["instruction"], 2))
            await send_prompts(client, prompts)
            print(json.dumps({"query": frame, **instruction, "prompts": [asdict(p) for p in prompts]}, ensure_ascii=False), flush=True)
            if args.visualize is not None:
                visualize(image, result, instruction, f"frame_{received_at}_{frame}.jpg")
            if args.once:
                return
    finally:
        status_task.cancel()
        try:
            await status_task
        except asyncio.CancelledError:
            pass
        LOGGER.info("LoTIS 停止，最终状态 %s CAT-Seg 状态 %s", frame_stats, guard.provider.diagnostics())
        guard.close()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Reuse LoTIS argument validation, model loading and route encoding.
    memory_nav_config = sys.argv.pop(1)
    args = lotis.parse_args()
    args.memory_nav_config = memory_nav_config
    LOGGER.info("LoTIS 启动 trajectory=%s hfov_deg=%s config=%s run_dir=%s",
                args.trajectory, args.hfov_deg, memory_nav_config, os.environ.get("LOTIS_RUN_DIR"))
    lotis.follow_live = follow_live
    lotis.run(args)


if __name__ == "__main__":
    main()
