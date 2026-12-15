# Author: Codex (IIC)
"""Exercise the pinned USD downloader without a network dependency."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from simulation.isaaclab import prepare_usd as usd


class UsdDownloadTest(unittest.TestCase):
    name = "configuration/fixture.usd"
    payload = b"fixture USD layer"
    digest = sha256(payload).hexdigest()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.path = self.root / usd.PREFIX / self.name
        self.messages = StringIO()
        stack.enter_context(patch.object(usd, "LAYERS", {self.name: self.digest}))
        stack.enter_context(redirect_stdout(self.messages))
        stack.enter_context(redirect_stderr(self.messages))
        self.request = stack.enter_context(patch.object(usd, "urlopen"))
        self.delay = stack.enter_context(patch.object(usd, "sleep"))

    def test_cached_and_primary(self):
        self.request.return_value = BytesIO(self.payload)
        usd.prepare(self.root)
        usd.prepare(self.root)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.request.assert_called_once_with(f"{usd.SOURCES[0]}/{self.name}", timeout=30)

    def test_dns_fallback(self):
        self.request.side_effect = [URLError(socket.gaierror(-3, "DNS")), BytesIO(self.payload)]
        usd.prepare(self.root)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual([c.args[0] for c in self.request.call_args_list],
                         [f"{origin}/{self.name}" for origin in usd.SOURCES])
        self.delay.assert_not_called()

    def test_bounded_retry(self):
        self.request.side_effect = [URLError(socket.gaierror(-3, "DNS")), TimeoutError(), BytesIO(self.payload)]
        usd.prepare(self.root)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.delay.assert_called_once()
        self.assertEqual(self.request.call_count, 3)

    def test_failed_sources_preserve_cache_and_redact_query(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"existing mismatched file")
        signed = "https://example.invalid/layer?token=secret-token"
        self.request.side_effect = [HTTPError(signed, 404, signed, {}, BytesIO()), URLError(signed), URLError(signed)]
        with self.assertRaises(RuntimeError) as caught:
            usd.prepare(self.root)
        for message in (str(caught.exception), self.messages.getvalue()):
            self.assertIn(self.name, message)
            self.assertIn("HTTP 404", message)
            self.assertNotIn("secret-token", message)
        self.assertEqual(self.path.read_bytes(), b"existing mismatched file")
        self.assertEqual(self.request.call_count, 3)

    def test_checksum_failure_stops_before_next_source(self):
        self.request.return_value = BytesIO(b"unexpected file")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            usd.prepare(self.root)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.request.call_count, 1)


if __name__ == "__main__":
    unittest.main()
