"""Configuration loader."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

import yaml


def _substitute_env_vars(value: str) -> str:
    def _replace(m: re.Match) -> str:
        return os.environ.get(m.group(1), m.group(0))

    return re.sub(r"\$\{(\w+)\}", _replace, value)


def _walk_and_substitute(obj):
    if isinstance(obj, str):
        return _substitute_env_vars(obj)
    if isinstance(obj, dict):
        return {k: _walk_and_substitute(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_and_substitute(v) for v in obj]
    return obj


@dataclass
class TTSConfig:
    normalize_url: str
    synthesize_url: str


@dataclass
class LLMConfig:
    api_base: str = ""
    model: str = ""
    api_key: str = ""


@dataclass
class AppConfig:
    tts: TTSConfig
    checkpoint_a: LLMConfig
    checkpoint_b: LLMConfig
    report: Optional[LLMConfig] = None


def load_config(path: str) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not raw:
        raise ValueError("Empty config file")
    raw = _walk_and_substitute(raw)
    tts = TTSConfig(**raw.get("tts", {}))
    cp_a = LLMConfig(**raw.get("checkpoint_a", {}))
    cp_b = LLMConfig(**raw.get("checkpoint_b", {}))
    report_raw = raw.get("report")
    report = LLMConfig(**report_raw) if report_raw else None
    return AppConfig(tts=tts, checkpoint_a=cp_a, checkpoint_b=cp_b, report=report)
