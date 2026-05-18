"""CheckPoint B: Gemini multimodal audio verification."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Optional
from urllib.request import urlopen

from google import genai
from google.genai.types import Content, Part

from tts_tester.config import LLMConfig


@dataclass
class AudioJudgment:
    read_correct: bool
    read_note: str
    common_sense_correct: bool
    common_sense_note: str


def build_prompt(scenario: str, target_word: str, normalized_text: str) -> str:
    return f"""You are evaluating a TTS (Text-to-Speech) system. Listen to the audio and evaluate:

Scenario: "{scenario}"
Expected target word: "{target_word}"
Normalized text read: "{normalized_text}"

1. **朗读判断 (Reading accuracy)**: Is "{target_word}" pronounced correctly in the audio?
2. **常识判断 (Common sense)**: Does the reading follow common sense given the scenario?

Return JSON:
{{"read_correct": true/false, "read_note": "brief note if incorrect", "common_sense_correct": true/false, "common_sense_note": "brief note if incorrect"}}
"""


def _download_audio(audio_url: str) -> tuple[bytes, str]:
    with urlopen(audio_url, timeout=30) as resp:
        data = resp.read()
    content_type = resp.headers.get("Content-Type", "")
    if not content_type or content_type == "application/octet-stream":
        if ".mp3" in audio_url.lower():
            content_type = "audio/mpeg"
        elif ".wav" in audio_url.lower():
            content_type = "audio/wav"
        else:
            content_type = "audio/mpeg"
    return data, content_type


def parse_response(response_text: str) -> AudioJudgment:
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response_text, re.DOTALL)
    text = match.group(1) if match else response_text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse Gemini response as JSON: {e}") from e

    required = ["read_correct", "read_note", "common_sense_correct", "common_sense_note"]
    for field in required:
        if field not in data:
            raise ValueError(f"Gemini response missing required field: {field}")

    return AudioJudgment(
        read_correct=bool(data["read_correct"]),
        read_note=str(data.get("read_note", "")),
        common_sense_correct=bool(data["common_sense_correct"]),
        common_sense_note=str(data.get("common_sense_note", "")),
    )


def _call_gemini(client, model: str, prompt: str, audio_data: bytes, mime_type: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=[
            Content(parts=[
                Part.from_text(prompt),
                Part.from_bytes(data=audio_data, mime_type=mime_type),
            ]),
        ],
        config={"temperature": 0.0},
    )
    return response.text


def _run_gemini_with_retry(
    client, model: str, prompt: str,
    audio_data: bytes, mime_type: str,
    max_attempts: int = 3,
) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _call_gemini(client, model, prompt, audio_data, mime_type)
        except Exception as e:
            last_exc = e
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
    raise RuntimeError(f"Gemini call failed after {max_attempts} attempts") from last_exc


def run_checkpoint_b(
    config: LLMConfig, scenario: str, target_word: str,
    normalized_text: str, audio_url: str,
) -> AudioJudgment:
    client = genai.Client(api_key=config.api_key)
    prompt = build_prompt(scenario, target_word, normalized_text)
    try:
        audio_data, mime_type = _download_audio(audio_url)
    except Exception as e:
        return AudioJudgment(
            read_correct=False, read_note=f"audio URL unreachable: {e}",
            common_sense_correct=False, common_sense_note="audio URL unreachable",
        )
    response_text = _run_gemini_with_retry(client, config.model, prompt, audio_data, mime_type)
    return parse_response(response_text)
