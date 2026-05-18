"""Tests for report generator."""
from tts_tester.report import build_report_prompt
from tts_tester.model import TestCase


class TestReport:
    def test_build_prompt_contains_summary_stats(self):
        cases = [
            TestCase(id="T001", scenario="数字", source_word="42", target_word="四十二",
                     source_text="结果是42", norm_result=True,
                     tts_read_result=True, tts_common_sense_result=True),
            TestCase(id="T002", scenario="日期", source_word="6月", target_word="六月",
                     source_text="在6月", norm_result=False, norm_note="未转换",
                     tts_read_result=False, tts_read_note="读错",
                     tts_common_sense_result=True, tts_common_sense_note=""),
        ]
        prompt = build_report_prompt(cases)
        assert "T001" in prompt
        assert "T002" in prompt
        assert "HTML" in prompt or "html" in prompt
