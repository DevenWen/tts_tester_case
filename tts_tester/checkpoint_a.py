"""CheckPoint A: LLM-based text normalization verification."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

from tts_tester.config import LLMConfig


@dataclass
class NormJudgment:
    correct: bool
    note: str


def build_prompt(source_word: str, target_word: str, normalized_text: str) -> str:
    return f"""You are evaluating a text normalization system. Given:
- Source word: "{source_word}"
- Target word: "{target_word}"
- Normalized text: "{normalized_text}"

Determine whether "{source_word}" was correctly normalized to "{target_word}" in the normalized text.

Return JSON:
{{"correct": true/false, "note": "explanation if incorrect, empty string if correct"}}
"""


def parse_response(response_text: str) -> NormJudgment:
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response_text, re.DOTALL)
    text = match.group(1) if match else response_text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse LLM response as JSON: {e}") from e

    if "correct" not in data:
        raise ValueError("LLM response missing required field: correct")
    if "note" not in data:
        raise ValueError("LLM response missing required field: note")

    return NormJudgment(correct=bool(data["correct"]), note=str(data.get("note", "")))


def _call_llm(client: OpenAI, model: str, prompt: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def _run_with_retry(
    client: OpenAI, model: str, prompt: str, max_attempts: int = 3
) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _call_llm(client, model, prompt)
        except Exception as e:
            last_exc = e
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
    raise RuntimeError(
        f"LLM call failed after {max_attempts} attempts"
    ) from last_exc


def run_checkpoint_a(
    config: LLMConfig,
    source_word: str,
    target_word: str,
    normalized_text: str,
) -> NormJudgment:
    client = OpenAI(api_key=config.api_key, base_url=config.api_base)
    prompt = build_prompt(source_word, target_word, normalized_text)
    response_text = _run_with_retry(client, config.model, prompt)
    return parse_response(response_text)
