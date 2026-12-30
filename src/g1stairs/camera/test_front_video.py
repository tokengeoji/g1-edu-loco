# Author: Codex (IIC)
"""Exercise the video IPC with a simulated SDK worker, without opening DDS."""

import mmap
import socket
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import front_video


class FrontVideoTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.clock = patch.object(front_video.time, "monotonic", return_value=10.).start()
        self.spawn = patch.object(front_video.subprocess, "Popen", side_effect=self._worker).start()

    def _worker(self, _command, *, pass_fds, **options):
        control, memory = pass_fds
        self.child = socket.fromfd(control, socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.child.settimeout(.2)
        self.addCleanup(self.child.close)
        self.pixels = mmap.mmap(memory, front_video.FRAME_BYTES)
        self.addCleanup(self.pixels.close)
        self.process = Mock()
        self.process.poll.return_value = None
        return self.process

    def test_each_frame_delivered_once_and_copied_before_ack(self):
        with front_video.reader() as front:
            self.assertIsNone(front.latest())
            self.pixels[0] = 5
            self.child.send(b"10.0")
            image = front.latest()
            self.assertEqual(self.child.recv(1), b"+")
            self.pixels[0] = 7
            self.assertEqual(image.shape, (360, 640, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(image[0, 0, 0], 5)
            self.assertIsNone(front.latest())
            self.child.send(b"8.0")
            self.assertIsNone(front.latest())
            self.assertEqual(self.child.recv(1), b"+")
        self.process.kill.assert_called_once()
        self.process.wait.assert_called_once()

    def test_error_and_worker_timeout_retry_without_waiting_on_depth_loop(self):
        with front_video.reader() as front:
            self.child.send(b"!GetImageSample: 42")
            self.assertIsNone(front.latest())
            self.assertIn("42", front.error)
            self.process.wait.assert_not_called()
            self.process.poll.return_value = 1
            self.assertIsNone(front.latest())
            self.assertEqual(self.spawn.call_count, 1)
            self.clock.return_value = 13.
            self.assertIsNone(front.latest())
            self.assertEqual(self.spawn.call_count, 2)
            self.child.send(b"13.0")
            self.assertIsNotNone(front.latest())
            self.assertEqual(front.error, "")
            self.clock.return_value = 19.
            self.assertIsNone(front.latest())
            self.assertIn("timeout", front.error)
            self.process.wait.assert_not_called()

    def test_spawn_failure_leaves_depth_reader_running(self):
        self.spawn.side_effect = OSError("cannot spawn")
        with front_video.reader() as front:
            self.assertIsNone(front.latest())
            self.assertIn("cannot spawn", front.error)
            self.spawn.side_effect = self._worker
            self.clock.return_value = 13.
            front.latest()
            self.child.send(b"13.0")
            self.assertIsNotNone(front.latest())

    def test_duplicate_jpeg_is_skipped_until_bytes_change(self):
        client, cv2 = Mock(), Mock()
        client.GetImageSample.side_effect = [(0, [1, 2]), (0, b"\x01\x02"), (0, [1, 3])]
        previous, image = front_video._sample(client, cv2)
        self.assertIsNotNone(image)
        previous, image = front_video._sample(client, cv2, previous)
        self.assertIsNone(image)
        _, image = front_video._sample(client, cv2, previous)
        self.assertIsNotNone(image)
        self.assertEqual(cv2.imdecode.call_count, 2)

    def test_sample_rejects_service_errors_and_invalid_jpeg(self):
        client, cv2 = Mock(), Mock()
        client.GetImageSample.return_value = 17, None
        with self.assertRaisesRegex(RuntimeError, "17"):
            front_video._sample(client, cv2)
        cv2.imdecode.return_value = None
        client.GetImageSample.return_value = 0, [1, 2, 3]
        with self.assertRaisesRegex(ValueError, "invalid JPEG"):
            front_video._sample(client, cv2)
        cv2.resize.assert_not_called()
