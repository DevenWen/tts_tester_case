"""Tests for TTS adapter."""
import pytest
from tts_tester.tts_adapter import HttpTTSAdapter


class TestHttpTTSAdapter:
    def test_normalize_returns_text(self, requests_mock):
        requests_mock.post("http://localhost:8000/normalize", json={"normalized_text": "结果是四十二"})
        adapter = HttpTTSAdapter(normalize_url="http://localhost:8000/normalize", synthesize_url="")
        result = adapter.normalize("结果是42")
        assert result == "结果是四十二"

    def test_synthesize_returns_url(self, requests_mock):
        requests_mock.post("http://localhost:8000/synthesize", json={"audio_url": "http://example.com/a.mp3"})
        adapter = HttpTTSAdapter(normalize_url="", synthesize_url="http://localhost:8000/synthesize")
        result = adapter.synthesize("结果是四十二")
        assert result == "http://example.com/a.mp3"

    def test_normalize_raises_on_error(self, requests_mock):
        requests_mock.post("http://localhost:8000/normalize", status_code=500)
        adapter = HttpTTSAdapter(normalize_url="http://localhost:8000/normalize", synthesize_url="")
        with pytest.raises(RuntimeError, match="TTS normalize failed"):
            adapter.normalize("text")
