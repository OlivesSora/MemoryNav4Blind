import asyncio
import importlib
import sys
import time
import types
import unittest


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


if __name__ == "__main__":
    unittest.main()
