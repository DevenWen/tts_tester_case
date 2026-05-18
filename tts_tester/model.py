"""Data model for TTS test cases."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional


@dataclass
class TestCase:
    id: str
    scenario: str
    source_word: str
    target_word: str
    source_text: str
    normalized_text: Optional[str] = None
    audio_path: Optional[str] = None
    norm_result: Optional[bool] = None
    norm_note: Optional[str] = None
    tts_read_result: Optional[bool] = None
    tts_read_note: Optional[str] = None
    tts_common_sense_result: Optional[bool] = None
    tts_common_sense_note: Optional[str] = None

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


INPUT_COLUMNS: dict[str, str] = {
    "编号": "id",
    "场景描述": "scenario",
    "原词": "source_word",
    "目标词": "target_word",
    "源文本": "source_text",
}

OUTPUT_COLUMNS: dict[str, str] = {
    "归一输出文本": "normalized_text",
    "输出语音地址": "audio_path",
    "归一转换判断": "norm_result",
    "归一错误备注": "norm_note",
    "TTS-朗读判断": "tts_read_result",
    "TTS-朗读备注": "tts_read_note",
    "TTS-常识判断": "tts_common_sense_result",
    "TTS-常识备注": "tts_common_sense_note",
}

ALL_COLUMNS: dict[str, str] = {}
for cn, en in INPUT_COLUMNS.items():
    ALL_COLUMNS[en] = cn
for cn, en in OUTPUT_COLUMNS.items():
    ALL_COLUMNS[en] = cn
