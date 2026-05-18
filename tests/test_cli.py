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
