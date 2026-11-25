import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from memory_nav.recording.recorder import ImageSequenceRecorder
from memory_nav.recording.session_writer import SessionWriter, read_jsonl
from utils.glasses_camera import Camera, ImageRequest


class ImageSequenceTests(unittest.TestCase):
    def test_camera_frames_are_saved_in_order_before_writer_closes(self):
        with tempfile.TemporaryDirectory() as directory:
            with SessionWriter(directory, "route") as writer:
                sequence = ImageSequenceRecorder(writer)
                with patch.object(Camera, "_start_server_thread"), patch("utils.glasses_camera.time.sleep"):
                    camera = Camera(frame_callback=sequence.capture)
                for number in (1, 2, 3):
                    frame = np.full((12, 12, 3), number * 40, dtype=np.uint8)
                    ok, encoded = cv2.imencode(".jpg", frame)
                    self.assertTrue(ok)
                    camera._enqueue_upload(encoded.tobytes(), ImageRequest(image_base64="x", frame_timestamp_ns=number))
                camera.release()
                sequence.check(camera, check_stall=False)
                self.assertEqual(sequence.count, 3)
                images = sorted((writer.route_dir / "images").glob("*.jpg"))
                self.assertEqual([p.name for p in images], [f"frame_{i:06d}.jpg" for i in (1, 2, 3)])
            events = read_jsonl(Path(directory) / "route/raw/events.jsonl")
            self.assertEqual([event["frame_timestamp_ns"] for event in events], [1, 2, 3])
            self.assertEqual([round(float(cv2.imread(str(path)).mean())) for path in images], [40, 80, 120])

    def test_write_failure_retries_and_dropped_frames_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with SessionWriter(directory, "route") as writer:
                sequence = ImageSequenceRecorder(writer)
                camera = type("Camera", (), {"get_diagnostics": lambda self: {}})()
                with patch("cv2.imwrite", side_effect=[False, True]), patch("memory_nav.recording.recorder.time.sleep"):
                    sequence.capture(np.zeros((2, 2, 3), dtype=np.uint8), {})
                self.assertEqual(sequence.count, 1)
                sequence.check(camera)
            with SessionWriter(directory, "route2") as writer:
                sequence = ImageSequenceRecorder(writer)
                camera.get_diagnostics = lambda: {"queue_full": 1}
                with self.assertLogs("memory_nav.recording.recorder", level="WARNING"):
                    sequence.check(camera)
                sequence.check(camera)
            events = read_jsonl(Path(directory) / "route2/raw/events.jsonl")
            self.assertEqual([event["counts"] for event in events], [{"queue_full": 1}])

    def test_camera_stall_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with SessionWriter(directory, "route") as writer:
                sequence = ImageSequenceRecorder(writer)
                sequence.last_frame_s = time.monotonic() - 11
                camera = type("Camera", (), {"get_diagnostics": lambda self: {}})()
                with self.assertLogs("memory_nav.recording.recorder", level="WARNING"):
                    sequence.check(camera)
                sequence.last_frame_s = time.monotonic()
                with self.assertLogs("memory_nav.recording.recorder", level="INFO"):
                    sequence.check(camera)


if __name__ == "__main__":
    unittest.main()
