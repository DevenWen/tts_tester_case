"""Tests for CSV handler."""
import os
import tempfile

from tts_tester.model import TestCase
from tts_tester.csv_handler import CSVHandler


class TestCSVHandler:
    def test_write_and_read_roundtrip(self):
        cases = [
            TestCase(id="T001", scenario="数字", source_word="42", target_word="四十二", source_text="结果是42"),
            TestCase(id="T002", scenario="日期", source_word="6月", target_word="六月", source_text="在6月"),
        ]
        cases[0].normalized_text = "结果是四十二"
        cases[0].norm_result = True

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            path = f.name

        try:
            handler = CSVHandler()
            handler.write(path, cases)

            loaded = handler.read(path)
            assert len(loaded) == 2
            assert loaded[0].id == "T001"
            assert loaded[0].normalized_text == "结果是四十二"
            assert loaded[0].norm_result is True
            assert loaded[1].normalized_text is None
        finally:
            os.unlink(path)

    def test_read_validates_headers(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("编号,场景描述,原词,目标词,源文本\n")
            f.write("T001,场景,a,b,text\n")
            path = f.name

        try:
            handler = CSVHandler()
            cases = handler.read(path)
            assert len(cases) == 1
            assert cases[0].id == "T001"
        finally:
            os.unlink(path)

    def test_read_rejects_missing_columns(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("编号,场景描述,原词\n")
            f.write("T001,场景,a\n")
            path = f.name

        try:
            handler = CSVHandler()
            import pytest
            with pytest.raises(ValueError, match="Missing required columns"):
                handler.read(path)
        finally:
            os.unlink(path)

    def test_write_then_read_preserves_all_output_columns(self):
        cases = [
            TestCase(
                id="T001", scenario="数字", source_word="42", target_word="四十二",
                source_text="结果是42", normalized_text="结果是四十二",
                audio_path="http://example.com/a.mp3", norm_result=True,
                norm_note="OK", tts_read_result=True, tts_read_note="OK",
                tts_common_sense_result=False, tts_common_sense_note="背景噪音",
            ),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            path = f.name

        try:
            handler = CSVHandler()
            handler.write(path, cases)
            loaded = handler.read(path)
            assert loaded[0].audio_path == "http://example.com/a.mp3"
            assert loaded[0].tts_read_result is True
            assert loaded[0].tts_common_sense_result is False
            assert loaded[0].tts_common_sense_note == "背景噪音"
        finally:
            os.unlink(path)

    def test_boolean_roundtrip(self):
        """Boolean True/False/None roundtrip correctly."""
        cases = [
            TestCase(id="T001", scenario="s", source_word="a", target_word="b",
                     source_text="c", norm_result=True,
                     tts_read_result=False, tts_common_sense_result=None),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            path = f.name

        try:
            handler = CSVHandler()
            handler.write(path, cases)
            loaded = handler.read(path)
            assert loaded[0].norm_result is True
            assert loaded[0].tts_read_result is False
            assert loaded[0].tts_common_sense_result is None
        finally:
            os.unlink(path)
