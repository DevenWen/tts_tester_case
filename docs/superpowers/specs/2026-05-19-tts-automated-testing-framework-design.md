# TTS Automated Testing Framework — Design Spec

## 1. Objective

Build an automated testing tool for a Text-to-Speech (TTS) system. It reads test cases from CSV, invokes two checkpoints (text normalization verification via LLM, and audio quality verification via multimodal LLM), and produces an HTML report.

## 2. Architecture

Four-step pipeline, each step is an independent CLI subcommand. Intermediate results are persisted to CSV so steps can be resumed independently.

```
CSV input
  │
  ▼
Step 1: normalize + CheckPoint A (LLM)
  │  Reads CSV → calls TTS normalize API → calls LLM to judge normalization
  │  Writes: normalized_text, norm_result, norm_note
  ▼
Step 2: TTS synthesize
  │  Reads normalized_text from CSV → calls TTS synthesize API
  │  Writes: audio_path (URL)
  ▼
Step 3: CheckPoint B (Gemini Flash multimodal)
  │  Reads audio_path from CSV → calls Gemini Flash to judge audio
  │  Writes: tts_read_result, tts_read_note, tts_common_sense_result, tts_common_sense_note
  ▼
Step 4: HTML report generation
     Reads completed CSV → sends to LLM → saves generated HTML
```

A `run` shortcut command executes all four steps sequentially.

## 3. Project Structure

```
tts_test_case/
├── prd/0.0.1/user_story.md
├── tests/
│   ├── test_csv_handler.py
│   ├── test_checkpoints.py
│   └── test_report.py
├── tts_tester/
│   ├── __init__.py
│   ├── model.py
│   ├── csv_handler.py
│   ├── checkpoint_a.py
│   ├── checkpoint_b.py
│   ├── tts_adapter.py
│   ├── report.py
│   └── config.py
├── output/{timestamp}/
│   ├── audio/
│   ├── results.csv
│   └── report.html
├── config.yaml
├── requirements.txt
└── main.py
```

## 4. Core Data Model

```python
@dataclass
class TestCase:
    id: str
    scenario: str
    source_word: str
    target_word: str
    source_text: str
    normalized_text: str | None = None
    audio_path: str | None = None
    norm_result: bool | None = None
    norm_note: str | None = None
    tts_read_result: bool | None = None
    tts_read_note: str | None = None
    tts_common_sense_result: bool | None = None
    tts_common_sense_note: str | None = None
```

## 5. CSV Format

Input columns (user provides):
1. 编号 (id)
2. 场景描述 (scenario)
3. 原词 (source_word)
4. 目标词 (target_word)
5. 源文本 (source_text)

Output columns (filled by pipeline):
6. 归一输出文本 (normalized_text)
7. 输出语音地址 (audio_path)
8. 归一转换判断 (norm_result, boolean)
9. 归一错误备注 (norm_note)
10. TTS-朗读判断 (tts_read_result, boolean)
11. TTS-朗读备注 (tts_read_note)
12. TTS-常识判断 (tts_common_sense_result, boolean)
13. TTS-常识备注 (tts_common_sense_note)

## 6. TTS Adapter Interface

```python
class TTSAdapter(ABC):
    @abstractmethod
    def normalize(self, source_text: str) -> str:
        """Returns normalized text."""
        ...

    @abstractmethod
    def synthesize(self, normalized_text: str) -> str:
        """Returns audio URL."""
        ...
```

Default implementation: `HttpTTSAdapter` — configurable via URLs and parameters in `config.yaml`.

## 7. CheckPoint A — Text Normalization Verification

**Client**: Configurable LLM (API Base + Model Name + API Key).

**Prompt**: Given `source_word`, `target_word`, and `normalized_text`, determine whether `source_word` was correctly converted to `target_word` in `normalized_text`.

**Output**: JSON `{"correct": bool, "note": str}`

## 8. CheckPoint B — Audio Verification

**Client**: Google Gemini Flash (multimodal), accepting audio URL directly.

**Prompt**: Given the audio, `scenario`, `target_word`, and `normalized_text`, determine:
1. Whether the target word is pronounced correctly (朗读判断)
2. Whether the reading follows common sense given the scenario (常识判断)

**Output**: JSON `{"read_correct": bool, "read_note": str, "common_sense_correct": bool, "common_sense_note": str}`

## 9. CLI Commands

```
tts-tester step1-norm -c input.csv --config config.yaml -o output/
tts-tester step2-tts -c results.csv --config config.yaml -o output/
tts-tester step3-judge -c results.csv --config config.yaml -o output/
tts-tester step4-report -c results.csv --config config.yaml -o output/
tts-tester run -c input.csv --config config.yaml -o output/   # all steps
```

**subcommand behavior**:
- `step1-norm`: For each row, call TTS normalize, then LLM judge. Skip rows that already have `normalized_text` filled (resume-safe).
- `step2-tts`: Read rows with `normalized_text` but no `audio_path`. Call TTS synthesize. Warn and skip rows missing `normalized_text`.
- `step3-judge`: Read rows with `audio_path` but incomplete B columns. Call Gemini. Warn and skip rows missing `audio_path`.
- `step4-report`: Read complete CSV, send to LLM (uses `report` config if specified; otherwise falls back to `checkpoint_a` config) with a report generation prompt, save response as `report.html`.

## 10. Configuration

```yaml
tts:
  adapter: http
  normalize_url: "https://..."
  synthesize_url: "https://..."
  # adapter-specific params

checkpoint_a:
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o"
  api_key: "${LLM_API_KEY}"        # env var reference

checkpoint_b:
  model: "gemini-2.0-flash"
  api_key: "${GEMINI_API_KEY}"

report:
  # Optional: separate LLM config for report generation.
  # Falls back to checkpoint_a config if not specified.
  # api_base: "https://api.openai.com/v1"
  # model: "gpt-4o"
  # api_key: "${REPORT_LLM_API_KEY}"
```

## 11. Error Handling

| Scenario | Behavior |
|----------|----------|
| LLM call failure/timeout | Retry up to 3 times (configurable). If still fails, mark fields as False, write "LLM call failed" in note. |
| CSV format/encoding error | Validate headers and encoding at step start. Exit with error on mismatch. |
| Missing prerequisite columns | Warn and skip row (do not terminate pipeline). |
| Gemini audio URL error | Mark read/common_sense as False, note "audio URL unreachable". |

## 12. Testing

- Unit tests for CSV read/write (encoding, column validation, round-trip).
- Unit tests for CheckPoint prompt construction and JSON response parsing.
- Unit tests for report generation prompt construction.
- Unit tests for CLI argument parsing.
- Mock-based tests for adapter, LLM client, Gemini client.

## 13. Non-Goals

- Conditional probability analysis (human evaluation is a manual process outside this tool).
- Real-time report preview or interactive dashboard.
- Support for non-HTTP TTS backends in the initial implementation (adapter interface allows future extension).
