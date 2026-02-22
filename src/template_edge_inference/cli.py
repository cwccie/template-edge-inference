"""Click CLI -- entry point for all edge-inference commands."""

import json
import logging
import sys
from typing import Optional

import click

from template_edge_inference import __version__

logger = logging.getLogger("template_edge_inference")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


@click.group()
@click.version_option(version=__version__, prog_name="edge-inference")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.pass_context
def cli(ctx: click.Context, verbose: bool) -> None:
    """Template Edge Inference -- edge AI deployment toolkit."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _setup_logging(verbose)


@cli.command()
@click.option("--host", default="0.0.0.0", help="Bind address.")
@click.option("--port", default=8080, type=int, help="Bind port.")
@click.option("--model", default=None, help="Model to load on startup.")
@click.pass_context
def serve(ctx: click.Context, host: str, port: int, model: Optional[str]) -> None:
    """Start the inference server."""
    click.echo(f"Starting inference server on {host}:{port}")
    if model:
        click.echo(f"Loading model: {model}")
    click.echo("Server ready. (Template stub -- integrate with your HTTP framework.)")


@cli.command()
@click.option("--model", required=True, help="Model name.")
@click.option("--input", "input_data", required=True, help="Input data (text or JSON).")
@click.option("--version", "model_version", default=None, help="Model version.")
@click.pass_context
def predict(
    ctx: click.Context, model: str, input_data: str, model_version: Optional[str]
) -> None:
    """Run a single prediction."""
    click.echo(f"Model: {model}")
    if model_version:
        click.echo(f"Version: {model_version}")
    click.echo(f"Input: {input_data}")
    # Template stub result
    result = {"label": "mock_prediction", "confidence": 0.95}
    click.echo(f"Output: {json.dumps(result, indent=2)}")


@cli.group()
def models() -> None:
    """Model management commands."""
    pass


@models.command(name="list")
@click.option("--registry", default="./models", help="Registry directory path.")
def models_list(registry: str) -> None:
    """List registered models."""
    from template_edge_inference.models.registry import ModelRegistry

    reg = ModelRegistry(registry_path=registry)
    entries = reg.list_models()
    if not entries:
        click.echo("No models registered.")
        return
    for m in entries:
        status = "downloaded" if m.downloaded else "not downloaded"
        click.echo(f"  {m.name} v{m.version} ({m.format}) [{status}]")


@models.command(name="info")
@click.argument("name")
@click.option("--version", "version", default=None, help="Specific version.")
@click.option("--registry", default="./models", help="Registry directory path.")
def models_info(name: str, version: Optional[str], registry: str) -> None:
    """Show detailed model information."""
    from template_edge_inference.models.registry import ModelRegistry

    reg = ModelRegistry(registry_path=registry)
    if version:
        info = reg.get(name, version)
    else:
        info = reg.latest_version(name)

    if not info:
        click.echo(f"Model not found: {name}")
        return

    click.echo(json.dumps(info.to_dict(), indent=2))


@models.command(name="validate")
@click.argument("package_dir")
def models_validate(package_dir: str) -> None:
    """Validate a model package."""
    from template_edge_inference.models.validator import validate_package

    result = validate_package(package_dir)
    click.echo(result.summary)
    for check in result.checks_passed:
        click.echo(f"  [PASS] {check}")
    for check in result.checks_failed:
        click.echo(f"  [FAIL] {check}")
    for warn in result.warnings:
        click.echo(f"  [WARN] {warn}")


@cli.group()
def update() -> None:
    """Model update commands."""
    pass


@update.command(name="check")
@click.option("--model", required=True, help="Model name to check.")
@click.option("--current-version", required=True, help="Currently installed version.")
def update_check(model: str, current_version: str) -> None:
    """Check for available model updates."""
    from template_edge_inference.updates.checker import UpdateChecker

    checker = UpdateChecker()
    result = checker.check(model, current_version)
    click.echo(result.summary)


@cli.command()
@click.pass_context
def health(ctx: click.Context) -> None:
    """Show system health status."""
    from template_edge_inference.monitoring.health import HealthChecker

    checker = HealthChecker()
    status = checker.run_checks()
    click.echo(f"Status: {status.status}")
    for check_name, passed in status.checks.items():
        indicator = "OK" if passed else "FAIL"
        click.echo(f"  [{indicator}] {check_name}")
    for key, val in status.details.items():
        click.echo(f"  {key}: {val}")


@cli.command()
@click.option("--model", required=True, help="Model name to roll back.")
@click.option("--state-dir", default="./rollback-state", help="Rollback state directory.")
def rollback(model: str, state_dir: str) -> None:
    """Roll back to a previous model version."""
    from template_edge_inference.updates.rollback import RollbackManager

    mgr = RollbackManager(model_name=model, state_dir=state_dir)
    target = mgr.rollback()
    if target:
        click.echo(f"Rolled back {model} to v{target.version}")
    else:
        click.echo(f"No rollback target available for {model}")


if __name__ == "__main__":
    cli()
