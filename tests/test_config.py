"""Tests for config module."""
import os
import tempfile
from tts_tester.config import AppConfig, load_config


class TestConfig:
    def test_load_minimal_yaml(self):
        yaml_content = """
tts:
  normalize_url: "http://n"
  synthesize_url: "http://s"
checkpoint_a:
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o"
  api_key: "sk-test"
checkpoint_b:
  model: "gemini-2.0-flash"
  api_key: "gk-test"
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg.tts.normalize_url == "http://n"
            assert cfg.checkpoint_a.model == "gpt-4o"
            assert cfg.checkpoint_b.model == "gemini-2.0-flash"
            assert cfg.report is None
        finally:
            os.unlink(path)

    def test_env_var_substitution(self):
        os.environ["_TEST_KEY"] = "sk-env-test"
        yaml_content = """
tts:
  normalize_url: "http://n"
  synthesize_url: "http://s"
checkpoint_a:
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o"
  api_key: "${_TEST_KEY}"
checkpoint_b:
  model: "gemini-2.0-flash"
  api_key: "gk-test"
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg.checkpoint_a.api_key == "sk-env-test"
        finally:
            os.unlink(path)
            del os.environ["_TEST_KEY"]

    def test_report_config_optional(self):
        yaml_content = """
tts:
  normalize_url: "http://n"
  synthesize_url: "http://s"
checkpoint_a:
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o"
  api_key: "sk-test"
checkpoint_b:
  model: "gemini-2.0-flash"
  api_key: "gk-test"
report:
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o-mini"
  api_key: "sk-report-test"
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg.report is not None
            assert cfg.report.model == "gpt-4o-mini"
        finally:
            os.unlink(path)
