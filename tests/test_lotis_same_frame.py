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

        class Speaker:
            def __init__(self, callback):
                self.prompts = []
                self.joined = False
                self.closed = False

            def submit(self, prompt):
                self.prompts.append(prompt)
                return True

            def join(self): self.joined = True
            def close(self): self.closed = True

        async def frames(*args):
            for frame in range(3):
                yield np.zeros((4, 4, 3), dtype=np.uint8), frame, time.time_ns()

        client = types.SimpleNamespace(play_text=AsyncMock())
        guard = Guard()
        speaker = Speaker(None)
        args = types.SimpleNamespace(
            trajectory=Path("unused"), blind_nav_server=Path("unused"), memory_nav_config=None,
            speech_interval=3, poll_interval=0.5, max_frame_age=1.5, visualize=None, once=False,
        )
        instruction = {
            "status": "direction", "matched_frame": "end.jpg", "visibility_fallback": False,
            "clock": 12, "instruction": "前进",
        }
        lotis = self.module.lotis
        with patch.object(lotis, "list_image_files", return_value=[Path("start.jpg"), Path("end.jpg")], create=True), \
             patch.object(lotis, "connect_gateway", AsyncMock(return_value=client), create=True), \
             patch.object(lotis, "camera_frames", frames, create=True), \
             patch.object(lotis, "frame_is_fresh", return_value=True, create=True), \
             patch.object(self.module, "build_guard", return_value=guard), \
             patch.object(self.module, "wait_for_frame_mask", AsyncMock(return_value=None)), \
             patch.object(self.module, "VoicePlaybackWorker", return_value=speaker), \
             redirect_stdout(io.StringIO()) as output:
            await self.module.follow_live(args, lambda image: (None, instruction), None)

        self.assertIn('"status": "completed"', output.getvalue())
        self.assertEqual(speaker.prompts[-1].text, "已到达目的地")
        self.assertTrue(speaker.joined)
        self.assertTrue(speaker.closed)
        self.assertTrue(guard.closed)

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
