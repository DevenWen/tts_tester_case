#!/usr/bin/env python3
"""TTS Automated Testing Framework -- CLI entry point."""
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
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / ts
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_csv_path(csv: str, output_dir: Path) -> Path:
    p = Path(csv)
    if not p.is_absolute():
        p = output_dir / p.name
    return p


def _get_llm_config(config, section: str):
    if section == "report":
        return config.report or config.checkpoint_a
    return getattr(config, section)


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
            judgment = run_checkpoint_a(
                llm_cfg, case.source_word, case.target_word, case.normalized_text
            )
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
    """Step 3: CheckPoint B -- multimodal audio judging."""
    config = load_config(ctx.obj["config_path"])
    out_dir = _resolve_output_dir(output_dir)
    csv_path = _resolve_csv_path(csv, out_dir)

    handler = CSVHandler()
    cases = handler.read(str(csv_path))

    llm_cfg = _get_llm_config(config, "checkpoint_b")

    for case in cases:
        if case.tts_read_result is not None and case.tts_common_sense_result is not None:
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
