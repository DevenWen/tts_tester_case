# TTS Automated Testing Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python CLI tool that reads TTS test cases from CSV, runs two LLM-based checkpoints (normalization verification + audio quality assessment), and produces an HTML report.

**Architecture:** Four independent CLI subcommands (one per pipeline step) plus a `run` shortcut that chains all four. Each step reads/writes a shared CSV file, enabling resume-safe incremental processing. TTS system is abstracted behind an adapter interface. CheckPoint A uses an OpenAI-compatible LLM; CheckPoint B uses Gemini Flash multimodal.

**Tech Stack:** Python 3.11+, `click` (CLI), `pyyaml` (config), `openai` (CheckPoint A + Report), `google-genai` (CheckPoint B), `pytest` (tests).

---

### Task 1: Project Scaffolding

**Files:**
- Create: `tts_test_case/tts_tester/__init__.py` (empty)
- Create: `tts_test_case/tests/__init__.py` (empty)
- Create: `tts_test_case/requirements.txt`
- Create: `tts_test_case/config.yaml`
- Create: `tts_test_case/output/.gitkeep`

- [ ] **Step 1: Create directory structure and files**

Run:
```bash
mkdir -p /home/Deven/workspace/ai/tts_test_case/tts_tester
mkdir -p /home/Deven/workspace/ai/tts_test_case/tests
mkdir -p /home/Deven/workspace/ai/tts_test_case/output
touch /home/Deven/workspace/ai/tts_test_case/tts_tester/__init__.py
touch /home/Deven/workspace/ai/tts_test_case/tests/__init__.py
touch /home/Deven/workspace/ai/tts_test_case/output/.gitkeep
```

- [ ] **Step 2: Create requirements.txt**

```text
click>=8.1.0
pyyaml>=6.0
openai>=1.0.0
google-genai>=1.0.0
```

- [ ] **Step 3: Create config.yaml template**

```yaml
tts:
  adapter: http
  normalize_url: "http://localhost:8000/normalize"
  synthesize_url: "http://localhost:8000/synthesize"

checkpoint_a:
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o"
  api_key: "${LLM_API_KEY}"

checkpoint_b:
  model: "gemini-2.0-flash"
  api_key: "${GEMINI_API_KEY}"

report:
  # Optional separate LLM config for report generation.
  # Falls back to checkpoint_a config if not specified.
  # api_base: "https://api.openai.com/v1"
  # model: "gpt-4o"
  # api_key: "${REPORT_LLM_API_KEY}"
```

---

### Task 2: Data Model + Config Module

**Files:**
- Create: `tts_test_case/tts_tester/model.py`
- Create: `tts_test_case/tts_tester/config.py`
- Create: `tts_test_case/tests/test_model.py`
- Create: `tts_test_case/tests/test_config.py`

- [ ] **Step 1: Write the model test**

```python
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
        for v in INPUT_COLUMNS.values():
            assert v in ALL_COLUMNS
        for v in OUTPUT_COLUMNS.values():
            assert v in ALL_COLUMNS

    def test_total_column_count(self):
        assert len(ALL_COLUMNS) == 13
```

- [ ] **Step 2: Run model test (expect failure)**

```bash
cd /home/Deven/workspace/ai/tts_test_case
pip install -e . 2>/dev/null || true
python -m pytest tests/test_model.py -v
```
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Write the model implementation**

```python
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


# Maps Chinese CSV headers → model field names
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

# Combined in display order: input columns first, output columns after
ALL_COLUMNS: dict[str, str] = {}
ALL_COLUMNS.update(INPUT_COLUMNS)
ALL_COLUMNS.update(OUTPUT_COLUMNS)
```

- [ ] **Step 4: Run model test (expect pass)**

```bash
python -m pytest tests/test_model.py -v
```
Expected: 6 passed

- [ ] **Step 5: Write the config test**

```python
"""Tests for config module."""
import os
import tempfile
from pathlib import Path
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
```

- [ ] **Step 6: Run config test (expect failure)**

```bash
python -m pytest tests/test_config.py -v
```
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 7: Write the config implementation**

```python
"""Configuration loader."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import yaml


def _substitute_env_vars(value: str) -> str:
    """Replace ${VAR_NAME} with environment variable values."""

    def _replace(m: re.Match) -> str:
        return os.environ.get(m.group(1), m.group(0))

    return re.sub(r"\$\{(\w+)\}", _replace, value)


def _walk_and_substitute(obj):
    """Recursively substitute env vars in all string values."""
    if isinstance(obj, str):
        return _substitute_env_vars(obj)
    if isinstance(obj, dict):
        return {k: _walk_and_substitute(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_and_substitute(v) for v in obj]
    return obj


@dataclass
class TTSConfig:
    normalize_url: str
    synthesize_url: str


@dataclass
class LLMConfig:
    api_base: str
    model: str
    api_key: str


@dataclass
class AppConfig:
    tts: TTSConfig
    checkpoint_a: LLMConfig
    checkpoint_b: LLMConfig
    report: Optional[LLMConfig] = None


def load_config(path: str) -> AppConfig:
    """Load and validate configuration from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw:
        raise ValueError("Empty config file")

    raw = _walk_and_substitute(raw)

    tts = TTSConfig(**raw.get("tts", {}))
    cp_a = LLMConfig(**raw.get("checkpoint_a", {}))
    cp_b = LLMConfig(**raw.get("checkpoint_b", {}))

    report_raw = raw.get("report")
    report = LLMConfig(**report_raw) if report_raw else None

    return AppConfig(tts=tts, checkpoint_a=cp_a, checkpoint_b=cp_b, report=report)
```

- [ ] **Step 8: Run config test (expect pass)**

```bash
python -m pytest tests/test_config.py -v
```
Expected: 3 passed

- [ ] **Step 9: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add project scaffolding, data model, and config module"
```

---

### Task 3: CSV Handler

**Files:**
- Create: `tts_test_case/tts_tester/csv_handler.py`
- Modify: `tts_test_case/tests/__init__.py` (no change needed)
- Create: `tts_test_case/tests/test_csv_handler.py`

- [ ] **Step 1: Write the CSV handler test**

```python
"""Tests for CSV handler."""
import csv
import os
import tempfile
from tts_tester.model import TestCase
from tts_tester.csv_handler import CSVHandler, COLUMN_ORDER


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
```

- [ ] **Step 2: Run test (expect failure)**

```bash
python -m pytest tests/test_csv_handler.py -v
```
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write the CSV handler implementation**

```python
"""CSV read/write handler with Chinese header mapping."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from tts_tester.model import TestCase, INPUT_COLUMNS, OUTPUT_COLUMNS, ALL_COLUMNS

# Column order for CSV output: input columns first, then output columns
COLUMN_ORDER = list(ALL_COLUMNS.keys())

# Reverse mapping: field_name -> Chinese header
FIELD_TO_HEADER = {v: k for k, v in ALL_COLUMNS.items()}


class CSVHandler:
    """Reads and writes the shared CSV file with Chinese column headers."""

    def read(self, path: str) -> List[TestCase]:
        """Read CSV and return list of TestCase. Raises ValueError on missing columns."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")

        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []

            # Validate required input columns
            missing = set(INPUT_COLUMNS.keys()) - set(headers)
            if missing:
                raise ValueError(f"Missing required columns: {missing}")

            cases: List[TestCase] = []
            for row_num, row in enumerate(reader, start=2):
                case = TestCase(
                    id=row.get("编号", ""),
                    scenario=row.get("场景描述", ""),
                    source_word=row.get("原词", ""),
                    target_word=row.get("目标词", ""),
                    source_text=row.get("源文本", ""),
                )
                # Fill optional output fields if present
                for ch_header, field_name in OUTPUT_COLUMNS.items():
                    if ch_header in row and row[ch_header] != "":
                        val = row[ch_header].strip()
                        # Parse boolean fields
                        if field_name in ("norm_result", "tts_read_result", "tts_common_sense_result"):
                            if val.upper() == "TRUE":
                                setattr(case, field_name, True)
                            elif val.upper() == "FALSE":
                                setattr(case, field_name, False)
                            # else leave as None
                        else:
                            setattr(case, field_name, val)

                cases.append(case)

        return cases

    def write(self, path: str, cases: List[TestCase]) -> None:
        """Write TestCase list to CSV with all columns."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMN_ORDER)
            writer.writeheader()

            for case in cases:
                row = {}
                for ch_header, field_name in ALL_COLUMNS.items():
                    val = getattr(case, field_name, None)
                    if val is None:
                        row[ch_header] = ""
                    elif isinstance(val, bool):
                        row[ch_header] = "TRUE" if val else "FALSE"
                    else:
                        row[ch_header] = str(val)
                writer.writerow(row)
```

- [ ] **Step 4: Run test (expect pass)**

```bash
python -m pytest tests/test_csv_handler.py -v
```
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add CSV handler with Chinese header mapping"
```

---

### Task 4: TTS Adapter

**Files:**
- Create: `tts_test_case/tts_tester/tts_adapter.py`
- Create: `tts_test_case/tests/test_tts_adapter.py`

- [ ] **Step 1: Write the TTS adapter test**

```python
"""Tests for TTS adapter."""
from tts_tester.tts_adapter import HttpTTSAdapter


class TestHttpTTSAdapter:
    def test_normalize_returns_text(self, requests_mock):
        requests_mock.post("http://localhost:8000/normalize", json={"normalized_text": "结果是四十二"})
        adapter = HttpTTSAdapter(normalize_url="http://localhost:8000/normalize", synthesize_url="")
        result = adapter.normalize("结果是42")
        assert result == "结果是四十二"

    def test_synthesize_returns_url(self, requests_mock):
        requests_mock.post("http://localhost:8000/synthesize", json={"audio_url": "http://example.com/a.mp3"})
        adapter = HttpTTSAdapter(normalize_url="", synthesize_url="http://localhost:8000/synthesize")
        result = adapter.synthesize("结果是四十二")
        assert result == "http://example.com/a.mp3"

    def test_normalize_raises_on_error(self, requests_mock):
        requests_mock.post("http://localhost:8000/normalize", status_code=500)
        adapter = HttpTTSAdapter(normalize_url="http://localhost:8000/normalize", synthesize_url="")
        import pytest
        with pytest.raises(RuntimeError, match="TTS normalize failed"):
            adapter.normalize("text")
```

Note: requires `pytest-requests-mock` or similar. Since we need to install it, add to requirements: `pytest-requests-mock>=0.1` in dev section comment.

- [ ] **Step 2: Run test (expect failure)**

```bash
pip install requests pytest-requests-mock
python -m pytest tests/test_tts_adapter.py -v
```
Expected: FAIL with `ImportError`

- [ ] **Step 3: Write the TTS adapter implementation**

```python
"""TTS adapter interface and HTTP implementation."""
from __future__ import annotations

from abc import ABC, abstractmethod

import requests


class TTSAdapter(ABC):
    """Abstract interface for TTS system interactions."""

    @abstractmethod
    def normalize(self, source_text: str) -> str:
        """Normalize source text, return normalized text."""
        ...

    @abstractmethod
    def synthesize(self, normalized_text: str) -> str:
        """Synthesize speech from normalized text, return audio URL."""
        ...


class HttpTTSAdapter(TTSAdapter):
    """HTTP-based TTS adapter. Sends POST requests to configured endpoints."""

    def __init__(self, normalize_url: str, synthesize_url: str, timeout: int = 30):
        self._normalize_url = normalize_url
        self._synthesize_url = synthesize_url
        self._timeout = timeout

    def normalize(self, source_text: str) -> str:
        resp = requests.post(
            self._normalize_url,
            json={"text": source_text},
            timeout=self._timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"TTS normalize failed: {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        return data["normalized_text"]

    def synthesize(self, normalized_text: str) -> str:
        resp = requests.post(
            self._synthesize_url,
            json={"text": normalized_text},
            timeout=self._timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"TTS synthesize failed: {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        return data["audio_url"]


def create_adapter(config) -> TTSAdapter:
    """Factory: create adapter from config section."""
    adapter_type = getattr(config, "adapter", "http")
    if adapter_type == "http":
        return HttpTTSAdapter(
            normalize_url=config.normalize_url,
            synthesize_url=config.synthesize_url,
        )
    raise ValueError(f"Unsupported adapter type: {adapter_type}")
```

- [ ] **Step 4: Run test (expect pass)**

```bash
python -m pytest tests/test_tts_adapter.py -v
```
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add TTS adapter interface and HTTP implementation"
```

---

### Task 5: CheckPoint A — Normalization Verification

**Files:**
- Create: `tts_test_case/tts_tester/checkpoint_a.py`
- Create: `tts_test_case/tests/test_checkpoints.py`

- [ ] **Step 1: Write CheckPoint A test**

```python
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
        assert "JSON" in prompt.upper() or "json" in prompt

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
```

- [ ] **Step 2: Run test (expect failure)**

```bash
python -m pytest tests/test_checkpoints.py -v
```
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write CheckPoint A implementation**

```python
"""CheckPoint A: LLM-based text normalization verification."""
from __future__ import annotations

import json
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
    import re
    # Try to extract JSON from markdown code block if present
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response_text, re.DOTALL)
    text = match.group(1) if match else response_text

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


def _run_with_retry(client: OpenAI, model: str, prompt: str, max_attempts: int = 3) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _call_llm(client, model, prompt)
        except Exception as e:
            last_exc = e
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
    raise RuntimeError(f"LLM call failed after {max_attempts} attempts") from last_exc


def run_checkpoint_a(config: LLMConfig, source_word: str, target_word: str, normalized_text: str) -> NormJudgment:
    """Run CheckPoint A: verify normalization via LLM."""
    client = OpenAI(api_key=config.api_key, base_url=config.api_base)
    prompt = build_prompt(source_word, target_word, normalized_text)
    response_text = _run_with_retry(client, config.model, prompt)
    return parse_response(response_text)
```

- [ ] **Step 4: Run test (expect pass)**

```bash
python -m pytest tests/test_checkpoints.py -v
```
Expected: 5 passed (all TestCheckpointA tests)

- [ ] **Step 5: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add CheckPoint A for normalization verification"
```

---

### Task 6: CheckPoint B — Audio Verification (Gemini Multimodal)

**Files:**
- Modify: `tts_test_case/tts_tester/checkpoint_b.py`
- Modify: `tts_test_case/tests/test_checkpoints.py`

- [ ] **Step 1: Write CheckPoint B test**

Add to the existing `tests/test_checkpoints.py`:

```python
from tts_tester.checkpoint_b import build_prompt, parse_response, AudioJudgment


class TestCheckpointB:
    def test_build_prompt_contains_key_elements(self):
        prompt = build_prompt(
            scenario="数字场景",
            target_word="四十二",
            normalized_text="结果是四十二",
        )
        assert "数字场景" in prompt
        assert "四十二" in prompt
        assert "朗读判断" in prompt or "read" in prompt.lower()

    def test_parse_both_correct(self):
        result = parse_response('{"read_correct": true, "read_note": "", "common_sense_correct": true, "common_sense_note": ""}')
        assert result.read_correct is True
        assert result.common_sense_correct is True

    def test_parse_read_incorrect(self):
        result = parse_response(
            '{"read_correct": false, "read_note": "发音不准", '
            '"common_sense_correct": true, "common_sense_note": ""}'
        )
        assert result.read_correct is False
        assert result.read_note == "发音不准"
        assert result.common_sense_correct is True

    def test_parse_missing_field_raises(self):
        import pytest
        with pytest.raises(ValueError, match="missing required field"):
            parse_response('{"read_correct": true, "read_note": ""}')

    def test_parse_malformed_json_raises(self):
        import pytest
        with pytest.raises(ValueError, match="Failed to parse"):
            parse_response("not json")

    def test_audio_judgment_dataclass(self):
        j = AudioJudgment(read_correct=True, read_note="", common_sense_correct=False, common_sense_note="噪音")
        assert j.read_correct is True
        assert j.common_sense_correct is False
```

- [ ] **Step 2: Run test (expect failure)**

```bash
python -m pytest tests/test_checkpoints.py -v
```
Expected: FAIL — TestCheckpointB tests fail (import errors), TestCheckpointA still passes

- [ ] **Step 3: Write CheckPoint B implementation**

```python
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
    """Download audio from URL, return (data, mime_type)."""
    with urlopen(audio_url, timeout=30) as resp:
        data = resp.read()
    content_type = resp.headers.get("Content-Type", "")
    if not content_type or content_type == "application/octet-stream":
        # Infer from URL extension
        if ".mp3" in audio_url.lower():
            content_type = "audio/mpeg"
        elif ".wav" in audio_url.lower():
            content_type = "audio/wav"
        else:
            content_type = "audio/mpeg"
    return data, content_type


def parse_response(response_text: str) -> AudioJudgment:
    # Try to extract JSON from markdown code block
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response_text, re.DOTALL)
    text = match.group(1) if match else response_text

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
            Content(parts=[Part.from_text(prompt),
                           Part.from_bytes(data=audio_data, mime_type=mime_type)]),
        ],
        config={"temperature": 0.0},
    )
    return response.text


def _run_gemini_with_retry(client, model: str, prompt: str, audio_data: bytes, mime_type: str, max_attempts: int = 3) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _call_gemini(client, model, prompt, audio_data, mime_type)
        except Exception as e:
            last_exc = e
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
    raise RuntimeError(f"Gemini call failed after {max_attempts} attempts") from last_exc


def run_checkpoint_b(config: LLMConfig, scenario: str, target_word: str, normalized_text: str, audio_url: str) -> AudioJudgment:
    """Run CheckPoint B: verify audio via Gemini multimodal."""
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
```

- [ ] **Step 4: Run test (expect pass)**

```bash
python -m pytest tests/test_checkpoints.py -v
```
Expected: 10 passed (5 from A, 5 from B)

- [ ] **Step 5: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add CheckPoint B for Gemini audio verification"
```

---

### Task 7: Report Generator

**Files:**
- Create: `tts_test_case/tts_tester/report.py`
- Modify: `tts_test_case/tests/test_report.py`

- [ ] **Step 1: Write the report test**

```python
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
        assert "report" in prompt.lower()
```

- [ ] **Step 2: Run test (expect failure)**

```bash
python -m pytest tests/test_report.py -v
```
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write the report implementation**

```python
"""HTML report generation via LLM."""
from __future__ import annotations

import json
from typing import List

from tts_tester.model import TestCase


def _serialize_cases(cases: List[TestCase]) -> str:
    """Serialize test cases to JSON for the LLM prompt."""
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
    """Build the prompt for report generation LLM."""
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
```

- [ ] **Step 4: Run test (expect pass)**

```bash
python -m pytest tests/test_report.py -v
```
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add report generation prompt builder"
```

---

### Task 8: CLI Entry Point

**Files:**
- Create: `tts_test_case/main.py`
- Create: `tts_test_case/tests/test_cli.py`

- [ ] **Step 1: Write CLI test**

```python
"""Tests for CLI entry point."""
from click.testing import CliRunner
from main import cli


class TestCLI:
    def test_help_succeeds(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Usage" in result.output

    def test_step1_norm_requires_csv(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["step1-norm"])
        assert result.exit_code != 0

    def test_run_help_shows_subcommands(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
```

Note: needs `pytest-click` or click's built-in `CliRunner`. Add to dev requirements.

- [ ] **Step 2: Run CLI test (expect failure)**

```bash
pip install pytest-click 2>/dev/null || true
python -m pytest tests/test_cli.py -v
```
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write the CLI implementation**

```python
#!/usr/bin/env python3
"""TTS Automated Testing Framework — CLI entry point."""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import click

from tts_tester.config import load_config
from tts_tester.csv_handler import CSVHandler
from tts_tester.checkpoint_a import run_checkpoint_a
from tts_tester.checkpoint_b import run_checkpoint_b
from tts_tester.tts_adapter import create_adapter


def _resolve_output_dir(output_dir: str) -> Path:
    """Create timestamped output directory."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / ts
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_csv_path(csv: str, output_dir: Path) -> Path:
    """If csv is a relative path, resolve relative to output dir."""
    p = Path(csv)
    if not p.is_absolute():
        p = output_dir / p.name
    return p


def _get_llm_config(config, section: str):
    """Get LLM config, with report falling back to checkpoint_a."""
    if section == "report":
        return config.report or config.checkpoint_a
    return getattr(config, section, None)


@click.group()
@click.option("--config", "-C", default="config.yaml", help="Path to config file")
@click.pass_context
def cli(ctx, config):
    """TTS Automated Testing Framework."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config


@cli.command()
@click.option("--csv", "-c", required=True, help="Input CSV file path")
@click.option("--output-dir", "-o", default="output", help="Output directory")
@click.pass_context
def step1_norm(ctx, csv, output_dir):
    """Step 1: Normalize text + CheckPoint A verification."""
    config = load_config(ctx.obj["config_path"])
    out_dir = _resolve_output_dir(output_dir)
    csv_path = _resolve_csv_path(csv, out_dir)

    handler = CSVHandler()
    cases = handler.read(str(csv_path) if csv_path.exists() else csv)

    tts_adapter = create_adapter(config.tts)
    llm_cfg = _get_llm_config(config, "checkpoint_a")

    for case in cases:
        if case.normalized_text:
            click.echo(f"  [{case.id}] normalized_text already set, skipping")
            continue
        click.echo(f"  [{case.id}] normalizing...")
        try:
            case.normalized_text = tts_adapter.normalize(case.source_text)
        except Exception as e:
            click.echo(f"  [{case.id}] normalize failed: {e}", err=True)
            case.normalized_text = ""
            case.norm_result = False
            case.norm_note = f"TTS normalize failed: {e}"
            continue

        click.echo(f"  [{case.id}] checkpoint A...")
        try:
            judgment = run_checkpoint_a(llm_cfg, case.source_word, case.target_word, case.normalized_text)
            case.norm_result = judgment.correct
            case.norm_note = judgment.note
        except Exception as e:
            click.echo(f"  [{case.id}] checkpoint A failed: {e}", err=True)
            case.norm_result = False
            case.norm_note = f"LLM call failed: {e}"

    handler.write(str(csv_path), cases)
    click.echo(f"Results saved to {csv_path}")


@cli.command()
@click.option("--csv", "-c", required=True, help="Results CSV file path")
@click.option("--output-dir", "-o", default="output", help="Output directory")
@click.pass_context
def step2_tts(ctx, csv, output_dir):
    """Step 2: TTS synthesize."""
    config = load_config(ctx.obj["config_path"])
    out_dir = _resolve_output_dir(output_dir)
    csv_path = _resolve_csv_path(csv, out_dir)

    handler = CSVHandler()
    cases = handler.read(str(csv_path))

    tts_adapter = create_adapter(config.tts)

    for case in cases:
        if case.audio_path:
            click.echo(f"  [{case.id}] audio_path already set, skipping")
            continue
        if not case.normalized_text:
            click.echo(f"  [{case.id}] missing normalized_text, skipping", err=True)
            continue

        click.echo(f"  [{case.id}] synthesizing...")
        try:
            case.audio_path = tts_adapter.synthesize(case.normalized_text)
        except Exception as e:
            click.echo(f"  [{case.id}] synthesize failed: {e}", err=True)
            case.audio_path = ""
            continue

    handler.write(str(csv_path), cases)
    click.echo(f"Results saved to {csv_path}")


@cli.command()
@click.option("--csv", "-c", required=True, help="Results CSV file path")
@click.option("--output-dir", "-o", default="output", help="Output directory")
@click.pass_context
def step3_judge(ctx, csv, output_dir):
    """Step 3: CheckPoint B — multimodal audio judging."""
    config = load_config(ctx.obj["config_path"])
    out_dir = _resolve_output_dir(output_dir)
    csv_path = _resolve_csv_path(csv, out_dir)

    handler = CSVHandler()
    cases = handler.read(str(csv_path))

    llm_cfg = _get_llm_config(config, "checkpoint_b")

    for case in cases:
        if case.tts_read_result is not None or case.tts_common_sense_result is not None:
            click.echo(f"  [{case.id}] judging already done, skipping")
            continue
        if not case.audio_path:
            click.echo(f"  [{case.id}] missing audio_path, skipping", err=True)
            continue

        click.echo(f"  [{case.id}] judging with Gemini...")
        try:
            judgment = run_checkpoint_b(
                llm_cfg, case.scenario, case.target_word,
                case.normalized_text or "", case.audio_path,
            )
            case.tts_read_result = judgment.read_correct
            case.tts_read_note = judgment.read_note
            case.tts_common_sense_result = judgment.common_sense_correct
            case.tts_common_sense_note = judgment.common_sense_note
        except Exception as e:
            click.echo(f"  [{case.id}] judging failed: {e}", err=True)
            case.tts_read_result = False
            case.tts_read_note = f"Judge call failed: {e}"
            case.tts_common_sense_result = False
            case.tts_common_sense_note = f"Judge call failed: {e}"

    handler.write(str(csv_path), cases)
    click.echo(f"Results saved to {csv_path}")


@cli.command()
@click.option("--csv", "-c", required=True, help="Completed results CSV file path")
@click.option("--output-dir", "-o", default="output", help="Output directory")
@click.pass_context
def step4_report(ctx, csv, output_dir):
    """Step 4: Generate HTML report from completed CSV."""
    from openai import OpenAI

    config = load_config(ctx.obj["config_path"])
    out_dir = _resolve_output_dir(output_dir)
    csv_path = _resolve_csv_path(csv, out_dir)

    handler = CSVHandler()
    cases = handler.read(str(csv_path))

    llm_cfg = _get_llm_config(config, "report")
    client = OpenAI(api_key=llm_cfg.api_key, base_url=llm_cfg.api_base)

    from tts_tester.report import build_report_prompt
    prompt = build_report_prompt(cases)

    click.echo("Generating report...")
    resp = client.chat.completions.create(
        model=llm_cfg.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    html_content = resp.choices[0].message.content or ""

    report_path = out_dir / "report.html"
    report_path.write_text(html_content, encoding="utf-8")
    click.echo(f"Report saved to {report_path}")


@cli.command()
@click.option("--csv", "-c", required=True, help="Input CSV file path")
@click.option("--output-dir", "-o", default="output", help="Output directory")
@click.pass_context
def run(ctx, csv, output_dir):
    """Run all four steps sequentially."""
    click.echo("=== TTS Tester: Full Pipeline ===")
    ctx.invoke(step1_norm, csv=csv, output_dir=output_dir)
    ctx.invoke(step2_tts, csv=csv, output_dir=output_dir)
    ctx.invoke(step3_judge, csv=csv, output_dir=output_dir)
    ctx.invoke(step4_report, csv=csv, output_dir=output_dir)
    click.echo("=== Pipeline Complete ===")


if __name__ == "__main__":
    cli()
```

- [ ] **Step 4: Run CLI test (expect pass)**

```bash
pip install pytest-click 2>/dev/null || true
python -m pytest tests/test_cli.py -v
```
Expected: 3 passed

- [ ] **Step 5: Manual smoke test**

```bash
python main.py --help
python main.py step1-norm --help
```

- [ ] **Step 6: Verify requirements.txt includes all runtime deps**

```bash
cd /home/Deven/workspace/ai/tts_test_case
python -c "import click; import yaml; import openai; from google import genai; import requests"
```
Expected: no import errors

- [ ] **Step 7: Commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "feat: add CLI entry point with all pipeline commands"
```

---

### Task 9: Full Test Suite and Cleanup

- [ ] **Step 1: Run all tests**

```bash
cd /home/Deven/workspace/ai/tts_test_case
python -m pytest tests/ -v
```
Expected: All tests pass

- [ ] **Step 2: Add .gitignore**

Create `.gitignore`:
```
__pycache__/
*.pyc
*.egg-info/
output/*/
!output/.gitkeep
.env
```

- [ ] **Step 3: Final commit**

```bash
git -C /home/Deven/workspace/ai/tts_test_case add -A
git -C /home/Deven/workspace/ai/tts_test_case commit -m "chore: add .gitignore and finalize project setup"
```
