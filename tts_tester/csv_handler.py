"""CSV read/write handler with Chinese header mapping."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from tts_tester.model import TestCase, INPUT_COLUMNS, OUTPUT_COLUMNS, ALL_COLUMNS

COLUMN_ORDER = list(ALL_COLUMNS.keys())
FIELD_TO_HEADER = {v: k for k, v in ALL_COLUMNS.items()}


class CSVHandler:
    """Reads and writes the shared CSV file with Chinese column headers."""

    def read(self, path: str) -> List[TestCase]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")

        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []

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
                for ch_header, field_name in OUTPUT_COLUMNS.items():
                    if ch_header in row and row[ch_header] != "":
                        val = row[ch_header].strip()
                        if field_name in ("norm_result", "tts_read_result", "tts_common_sense_result"):
                            if val.upper() == "TRUE":
                                setattr(case, field_name, True)
                            elif val.upper() == "FALSE":
                                setattr(case, field_name, False)
                        else:
                            setattr(case, field_name, val)

                cases.append(case)

        return cases

    def write(self, path: str, cases: List[TestCase]) -> None:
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
