"""Tests for both checkpoints."""
from tts_tester.checkpoint_a import build_prompt, parse_response


class TestCheckpointA:
    def test_build_prompt_contains_key_elements(self):
        prompt = build_prompt(
            source_word="42",
            target_word="四十二",
            normalized_text="结果是四十二",
        )
        assert "42" in prompt
        assert "四十二" in prompt
        assert "结果是四十二" in prompt

    def test_parse_correct_response(self):
        result = parse_response('{"correct": true, "note": ""}')
        assert result.correct is True
        assert result.note == ""

    def test_parse_incorrect_response(self):
        result = parse_response('{"correct": false, "note": "未转换"}')
        assert result.correct is False
        assert result.note == "未转换"

    def test_parse_malformed_json_raises(self):
        import pytest
        with pytest.raises(ValueError, match="Failed to parse"):
            parse_response("not json at all")

    def test_parse_missing_field_raises(self):
        import pytest
        with pytest.raises(ValueError, match="missing required field"):
            parse_response('{"correct": true}')
