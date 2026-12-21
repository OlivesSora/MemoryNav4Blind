import asyncio
import importlib
import io
import sys
import time
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np


class SameFrameWaitTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        package = types.ModuleType("lotis")
        package.memory_nav = types.ModuleType("lotis.memory_nav")
        previous = {name: sys.modules.get(name) for name in ("lotis", "lotis.memory_nav")}
        sys.modules["lotis"] = package
        sys.modules["lotis.memory_nav"] = package.memory_nav
        try:
            self.module = importlib.import_module("memory_nav.replay.lotis_follow")
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    async def test_waits_for_requested_frame(self):
        provider = types.SimpleNamespace(observation=types.SimpleNamespace(frame_id="old"))
        provider.latest_observation = lambda: provider.observation

        async def update():
            await asyncio.sleep(0.03)
            provider.observation = types.SimpleNamespace(frame_id="current")

        task = asyncio.create_task(update())
        result = await self.module.wait_for_frame_mask(provider, "current", time.monotonic() + 0.5)
        await task
        self.assertEqual(result.frame_id, "current")

    async def test_times_out_instead_of_returning_old_frame(self):
        provider = types.SimpleNamespace(latest_observation=lambda: types.SimpleNamespace(frame_id="old"))
        result = await self.module.wait_for_frame_mask(provider, "current", time.monotonic() + 0.03)
        self.assertIsNone(result)

    async def test_goal_requires_confirmed_match_to_final_frame(self):
        detector = self.module.GoalDetector("frame_000040.jpg")
        match = {"status": "direction", "matched_frame": "frame_000040.jpg", "visibility_fallback": False}
        self.assertFalse(detector.update(match, True))
        self.assertFalse(detector.update(match, True))
        self.assertTrue(detector.update(match, True))

    async def test_goal_confirmation_resets_on_stale_or_unreliable_match(self):
        detector = self.module.GoalDetector("end.jpg")
        match = {"status": "direction", "matched_frame": "end.jpg", "visibility_fallback": False}
        self.assertFalse(detector.update(match, True))
        self.assertFalse(detector.update(match, False))
        self.assertFalse(detector.update({**match, "visibility_fallback": True}, True))
        self.assertFalse(detector.update({**match, "matched_frame": "before.jpg", "target_frame": "end.jpg"}, True))
        self.assertFalse(detector.update(match, True))
        self.assertFalse(detector.update(match, True))
        self.assertTrue(detector.update(match, True))

    async def test_follow_announces_goal_and_closes_resources(self):
        class Provider:
            max_mask_age_s = 2

            def start(self): pass
            def diagnostics(self): return {}
            def get_observation(self, *args, **kwargs): return None

        class Guard:
            def __init__(self):
                self.provider = Provider()
                self.closed = False

            def close(self): self.closed = True

        async def frames(*args):
            for frame in range(3):
                yield np.zeros((4, 4, 3), dtype=np.uint8), frame, time.time_ns()

        client = types.SimpleNamespace(play_text=AsyncMock())
        guard = Guard()
        args = types.SimpleNamespace(
            trajectory=Path("unused"), blind_nav_server=Path("unused"), memory_nav_config=None,
            speech_interval=3, poll_interval=0.5, max_frame_age=1.5, visualize=None, once=False,
        )
        instruction = {
            "status": "direction", "matched_frame": "end.jpg", "visibility_fallback": False,
            "clock": 12, "instruction": "前进",
        }
        result = types.SimpleNamespace(distances=np.array([0.3, 0.1]))
        lotis = self.module.lotis
        with patch.object(lotis, "list_image_files", return_value=[Path("start.jpg"), Path("end.jpg")], create=True), \
             patch.object(lotis, "connect_gateway", AsyncMock(return_value=client), create=True), \
             patch.object(lotis, "camera_frames", frames, create=True), \
             patch.object(lotis, "frame_is_fresh", return_value=True, create=True), \
             patch.object(self.module, "build_guard", return_value=guard), \
             patch.object(self.module, "wait_for_frame_mask", AsyncMock(return_value=None)), \
             redirect_stdout(io.StringIO()) as output:
            await self.module.follow_live(args, lambda image: (result, instruction), None)

        self.assertIn('"status": "completed"', output.getvalue())
        self.assertEqual([call.args[0] for call in client.play_text.await_args_list],
                         ["前方画面未更新，请停止前进"] * 2 + ["已到达目的地"])
        self.assertTrue(guard.closed)

    async def test_deviation_takes_priority_and_obstacle_resumes_after_recovery(self):
        await self._check_deviation_and_recovery("confirmation")

    async def test_kalman_filters_before_avoidance_and_resets_on_deviation(self):
        await self._check_deviation_and_recovery("kalman")

    async def test_none_passes_raw_clock_to_avoidance(self):
        await self._check_deviation_and_recovery("none")

    async def _check_deviation_and_recovery(self, mode):
        class Provider:
            max_mask_age_s = 2
            def start(self): pass
            def diagnostics(self): return {}
            def get_observation(self, *args, **kwargs): return None

        class Result:
            def __init__(self, blocked):
                self.fallback_used = blocked
                self.warning = "command_blocked" if blocked else None
            def to_dict(self):
                return {"fallback_used": self.fallback_used, "warning": self.warning}

        class Guard:
            def __init__(self):
                self.provider = Provider()
                self.applied = []
            def close(self): pass
            def apply(self, clock, text, frame, **kwargs):
                self.applied.append(frame)
                blocked = frame == "10"
                return types.SimpleNamespace(result=Result(blocked), command_clock=clock,
                                             command_text="前方不可通行，请停止前进" if blocked else text, prompts=())

        async def frames(*args):
            for frame in range(12):
                yield np.zeros((4, 4, 3), dtype=np.uint8), frame, time.time_ns()

        async def observation(provider, frame_id, deadline):
            return types.SimpleNamespace(frame_id=frame_id, age_s=lambda: 0.1)

        near = np.array([0.2, 0.3, 0.9])
        weak = np.array([0.4, 0.93, 0.99])
        far = np.array([0.96, 0.98, 1.0])
        distances = iter([near] * 3 + [weak] + [far] * 4 + [near] * 4)

        def navigate(image):
            result = types.SimpleNamespace(
                coords=np.array([[0.1, 0.1], [0.2, 0.3], [0.4, 0.5]]),
                visibility=np.full(3, 0.01), distances=next(distances),
            )
            return result, {"status": "direction", "target_visibility": 0.95,
                            "matched_frame": "end.jpg", "target_frame": "end.jpg",
                            "visibility_fallback": False, "angle_deg": 0, "clock": 12, "instruction": "12点方向直行"}

        args = types.SimpleNamespace(trajectory=Path("unused"), blind_nav_server=Path("unused"),
            memory_nav_config=None, speech_interval=3, poll_interval=0.5, max_frame_age=1.5,
            hfov_deg=109, visualize=None, once=False)
        client = types.SimpleNamespace(play_text=AsyncMock())
        guard = Guard()
        lotis = self.module.lotis
        reference = [Path(name) for name in ("start.jpg", "skip1.jpg", "next.jpg", "skip2.jpg", "end.jpg")]
        with patch.object(lotis, "list_image_files", return_value=reference, create=True), \
             patch.object(lotis, "connect_gateway", AsyncMock(return_value=client), create=True), \
             patch.object(lotis, "camera_frames", frames, create=True), \
             patch.object(lotis, "frame_is_fresh", return_value=True, create=True), \
             patch.object(self.module, "build_guard", return_value=guard), \
             patch.object(self.module, "load_config", return_value={"lotis": {"direction_filter": mode}}), \
             patch.object(self.module, "wait_for_frame_mask", observation), \
             redirect_stdout(io.StringIO()) as output:
            await self.module.follow_live(args, navigate, None)
        import json
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r["status"] for r in records],
                         ["direction"] * 6 + ["deviation"] * 2 + ["direction"] * 4)
        self.assertEqual(records[0]["memory_state"], "initializing")
        self.assertEqual(records[0]["clock"], 12)
        self.assertEqual(records[0]["instruction"], "12点方向直行")
        self.assertEqual(records[2]["target_frame"], "next.jpg")
        self.assertEqual(records[2]["target_visibility"], 0.01)
        self.assertEqual(records[3]["memory_reason"], "uncertain")
        self.assertEqual(records[2]["raw_direction_clock"], 1)
        self.assertEqual(records[2]["clock"], 1 if mode == "none" else 12)
        if mode == "kalman":
            self.assertGreater(records[2]["kalman_angle_deg"], 0)
            self.assertLess(records[2]["kalman_angle_deg"], records[2]["angle_deg"])
            self.assertEqual(records[8]["kalman_angle_deg"], 0)
        else:
            self.assertNotIn("kalman_angle_deg", records[2])
        for frame in (3, 4, 5, 8, 9):
            self.assertEqual(records[frame]["prompts"][0]["text"], "12点方向直行")
        for frame in (6, 7):
            self.assertEqual(records[frame]["prompts"][0]["text"], "偏离记忆路线，请缓慢向左转动")
        self.assertEqual([call.args[0] for call in client.play_text.await_args_list],
                         [record["prompts"][0]["text"] for record in records])
        self.assertEqual(guard.applied, [str(frame) for frame in range(12) if frame not in (6, 7)])
        self.assertEqual(records[10]["instruction"], "前方不可通行，请停止前进")

    async def test_arrival_announcement_survives_playback_queue_delay(self):
        from client import Client

        device = types.SimpleNamespace(
            _voice_playback_lock=asyncio.Lock(),
            voice_player=types.SimpleNamespace(say=Mock()),
            logger=Mock(),
        )
        old = time.monotonic() - 3
        await Client._play_voice_nonblocking(device, "11点方向直行", old)
        device.voice_player.say.assert_not_called()
        await Client._play_voice_nonblocking(device, "已到达目的地", old)
        device.voice_player.say.assert_called_once_with("已到达目的地")


if __name__ == "__main__":
    unittest.main()
