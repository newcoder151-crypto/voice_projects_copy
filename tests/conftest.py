import socket
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voice.config import Config  # noqa: E402
from voice.models import Segment  # noqa: E402


@pytest.fixture
def test_host() -> str:
    return yaml.safe_load((ROOT / "tests" / "test_settings.yaml").read_text())["udp_test_host"]


@pytest.fixture
def receiver(test_host):
    """A UDP socket on an OS-assigned port; yields (socket, host, port)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((test_host, 0))
    sock.settimeout(2)
    yield sock, test_host, sock.getsockname()[1]
    sock.close()


@pytest.fixture
def make_cfg(tmp_path):
    def build(overrides=None):
        data = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text())
        data["paths"]["state_dir"] = str(tmp_path / "state")
        data["paths"]["log_dir"] = str(tmp_path / "logs")
        data["transcribe"]["output_dir"] = str(tmp_path / "out")
        data["dial"]["digits"]["enabled"] = False  # the older tests check whole-number sending; the digit thread has its own tests
        data["diarization"]["enabled"] = False  # speaker labels need models; tests/test_speakers.py switches them on with fakes
        data["transcribe"]["mode"] = "standard"  # tests of radio mode switch it on themselves
        for dotted, value in (overrides or {}).items():
            node = data
            *parents, last = dotted.split(".")
            for part in parents:
                node = node[part]
            node[last] = value
        return Config(data, ROOT)
    return build


class FakeTranscriber:
    """Stands in for faster-whisper so tests need no model or GPU.

    `text` is returned for every call, or pass `script`: a list with one entry per call (a string,
    or a list of Segment objects).
    """

    def __init__(self, text="Dial nine eight seven six five four three two one zero connect", confidence=0.9, script=None):
        self.text = text
        self.confidence = confidence
        self.script = list(script) if script else None
        self.calls = []

    def _result(self, start, end):
        item = self.script.pop(0) if self.script else self.text
        if isinstance(item, list):
            return item
        return [Segment(start, end, item, self.confidence, "en")]

    def transcribe_file(self, path, language=None, initial_prompt=None, show_progress=True, profile=None,
                        word_timestamps=False):
        self.calls.append(("file", str(path), language, profile))
        return self._result(0.0, 2.5)

    def transcribe_array(self, audio, offset=0.0, language=None, initial_prompt=None, profile=None):
        self.calls.append(("array", len(audio), language, profile))
        return self._result(offset, offset + len(audio) / 16000)
