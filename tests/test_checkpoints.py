"""Tests for both checkpoints."""
import tts_tester.checkpoint_a as cp_a
import tts_tester.checkpoint_b as cp_b


class TestCheckpointA:
    def test_build_prompt_contains_key_elements(self):
        prompt = cp_a.build_prompt(
            source_word="42",
            target_word="四十二",
            normalized_text="结果是四十二",
        )
        assert "42" in prompt
        assert "四十二" in prompt
        assert "结果是四十二" in prompt

    def test_parse_correct_response(self):
        result = cp_a.parse_response('{"correct": true, "note": ""}')
        assert result.correct is True
        assert result.note == ""

    def test_parse_incorrect_response(self):
        result = cp_a.parse_response('{"correct": false, "note": "未转换"}')
        assert result.correct is False
        assert result.note == "未转换"

    def test_parse_malformed_json_raises(self):
        import pytest
        with pytest.raises(ValueError, match="Failed to parse"):
            cp_a.parse_response("not json at all")

    def test_parse_missing_field_raises(self):
        import pytest
        with pytest.raises(ValueError, match="missing required field"):
            cp_a.parse_response('{"correct": true}')


class TestCheckpointB:
    def test_build_prompt_contains_key_elements(self):
        prompt = cp_b.build_prompt(
            scenario="数字场景",
            target_word="四十二",
            normalized_text="结果是四十二",
        )
        assert "数字场景" in prompt
        assert "四十二" in prompt

    def test_parse_both_correct(self):
        result = cp_b.parse_response(
            '{"read_correct": true, "read_note": "", '
            '"common_sense_correct": true, "common_sense_note": ""}'
        )
        assert result.read_correct is True
        assert result.common_sense_correct is True

    def test_parse_read_incorrect(self):
        result = cp_b.parse_response(
            '{"read_correct": false, "read_note": "发音不准", '
            '"common_sense_correct": true, "common_sense_note": ""}'
        )
        assert result.read_correct is False
        assert result.read_note == "发音不准"
        assert result.common_sense_correct is True

    def test_parse_missing_field_raises(self):
        import pytest
        with pytest.raises(ValueError, match="missing required field"):
            cp_b.parse_response('{"read_correct": true, "read_note": ""}')

    def test_parse_malformed_json_raises(self):
        import pytest
        with pytest.raises(ValueError, match="Failed to parse"):
            cp_b.parse_response("not json")

    def test_audio_judgment_dataclass(self):
        j = cp_b.AudioJudgment(
            read_correct=True, read_note="",
            common_sense_correct=False, common_sense_note="噪音"
        )
        assert j.read_correct is True
        assert j.common_sense_correct is False
