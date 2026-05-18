"""TTS adapter interface and HTTP implementation."""
from __future__ import annotations

from abc import ABC, abstractmethod

import requests


class TTSAdapter(ABC):
    """Abstract interface for TTS system interactions."""

    @abstractmethod
    def normalize(self, source_text: str) -> str:
        ...

    @abstractmethod
    def synthesize(self, normalized_text: str) -> str:
        ...


class HttpTTSAdapter(TTSAdapter):
    """HTTP-based TTS adapter."""

    def __init__(self, normalize_url: str, synthesize_url: str, timeout: int = 30):
        self._normalize_url = normalize_url
        self._synthesize_url = synthesize_url
        self._timeout = timeout

    def normalize(self, source_text: str) -> str:
        resp = requests.post(
            self._normalize_url,
            json={"text": source_text},
            timeout=self._timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"TTS normalize failed: {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        return data["normalized_text"]

    def synthesize(self, normalized_text: str) -> str:
        resp = requests.post(
            self._synthesize_url,
            json={"text": normalized_text},
            timeout=self._timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"TTS synthesize failed: {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        return data["audio_url"]


def create_adapter(config) -> TTSAdapter:
    """Factory: create adapter from config (has .normalize_url and .synthesize_url)."""
    return HttpTTSAdapter(
        normalize_url=config.normalize_url,
        synthesize_url=config.synthesize_url,
    )
