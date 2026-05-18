"""HTML report generation via LLM prompt."""
from __future__ import annotations

import json
from typing import List

from tts_tester.model import TestCase


def _serialize_cases(cases: List[TestCase]) -> str:
    data = []
    for c in cases:
        data.append({
            "id": c.id,
            "scenario": c.scenario,
            "source_word": c.source_word,
            "target_word": c.target_word,
            "source_text": c.source_text,
            "normalized_text": c.normalized_text or "",
            "audio_path": c.audio_path or "",
            "norm_result": c.norm_result,
            "norm_note": c.norm_note or "",
            "tts_read_result": c.tts_read_result,
            "tts_read_note": c.tts_read_note or "",
            "tts_common_sense_result": c.tts_common_sense_result,
            "tts_common_sense_note": c.tts_common_sense_note or "",
        })
    return json.dumps(data, ensure_ascii=False, indent=2)


def build_report_prompt(cases: List[TestCase]) -> str:
    total = len(cases)
    norm_pass = sum(1 for c in cases if c.norm_result is True)
    norm_fail = sum(1 for c in cases if c.norm_result is False)
    read_pass = sum(1 for c in cases if c.tts_read_result is True)
    read_fail = sum(1 for c in cases if c.tts_read_result is False)
    cs_pass = sum(1 for c in cases if c.tts_common_sense_result is True)
    cs_fail = sum(1 for c in cases if c.tts_common_sense_result is False)

    return f"""You are a QA report generator. Analyze the following TTS test results and generate a comprehensive HTML report.

Summary statistics:
- Total test cases: {total}
- Normalization pass: {norm_pass}, fail: {norm_fail}
- Reading accuracy pass: {read_pass}, fail: {read_fail}
- Common sense pass: {cs_pass}, fail: {cs_fail}

Test data:
{_serialize_cases(cases)}

Generate a complete, self-contained HTML page with:
1. Title and timestamp
2. Summary metrics (pass rates with visual indicators)
3. Per-test-case detail table with pass/fail status
4. Error analysis: scenario distribution chart (use inline SVG or CSS bar charts — NO external dependencies)
5. Error analysis: source_word distribution
6. Common sense notes section

Requirements:
- Use only inline CSS (no external stylesheets)
- Use Chinese for all labels and text
- Pass/fail indicators: green/red dots
- Clean, professional layout
- The HTML must be complete and ready to open in a browser

Return ONLY the HTML code, no explanation.
"""
