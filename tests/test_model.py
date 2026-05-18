"""Tests for model module."""
from tts_tester.model import TestCase, INPUT_COLUMNS, OUTPUT_COLUMNS, ALL_COLUMNS


class TestTestCase:
    def test_full_construction(self):
        tc = TestCase(
            id="T001",
            scenario="数字场景",
            source_word="42",
            target_word="四十二",
            source_text="结果是42",
            normalized_text="结果是四十二",
            audio_path="http://example.com/a.mp3",
            norm_result=True,
            norm_note="",
            tts_read_result=True,
            tts_read_note="",
            tts_common_sense_result=True,
            tts_common_sense_note="",
        )
        assert tc.id == "T001"
        assert tc.norm_result is True

    def test_minimal_construction(self):
        tc = TestCase(id="T001", scenario="s", source_word="a", target_word="b", source_text="c")
        assert tc.normalized_text is None
        assert tc.audio_path is None

    def test_column_mappings(self):
        assert "编号" in INPUT_COLUMNS
        assert INPUT_COLUMNS["编号"] == "id"
        assert "归一输出文本" in OUTPUT_COLUMNS
        assert OUTPUT_COLUMNS["归一输出文本"] == "normalized_text"

    def test_all_columns_has_all(self):
        """All column mapping values should be valid TestCase field names."""
        all_field_names = set(TestCase.field_names())
        for v in ALL_COLUMNS.values():
            assert v in all_field_names, f"{v} is not a TestCase field"

    def test_total_column_count(self):
        assert len(ALL_COLUMNS) == 13
