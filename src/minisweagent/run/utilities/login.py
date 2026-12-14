"""Sign in to a provider account."""

import json
import shutil
import subprocess
from enum import Enum
from pathlib import Path

import typer


class Provider(str, Enum):
    codex = "codex"
    anthropic = "anthropic-enterprise"


app = typer.Typer(add_completion=False)


@app.command()
def login(
    provider: Provider,
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Print a URL instead of opening a browser for Anthropic."
    ),
) -> None:
    """Sign in to OpenAI Codex or a Claude Console workspace."""
    if provider == Provider.codex:
        try:
            from litellm.llms.chatgpt.authenticator import Authenticator
        except ImportError as e:
            typer.echo('Install Codex support first: pip install -U "mini-swe-agent[codex]"', err=True)
            raise typer.Exit(1) from e
        authenticator = Authenticator()
        token = authenticator.get_access_token()
        # LiteLLM logs auth-file write failures without raising, so confirm the credential persisted.
        auth_file = Path(authenticator.auth_file)
        try:
            saved = json.loads(auth_file.read_text()).get("access_token") == token
        except (OSError, ValueError, AttributeError):
            saved = False
        if not saved:
            typer.echo(f"Sign-in finished, but no credential was saved to {auth_file}.", err=True)
            raise typer.Exit(1)
        typer.echo("Signed in. Use mini -m chatgpt/<model-id>.")
        return

    from minisweagent.models.anthropic_console_model import DEFAULT_CONSOLE_PROFILE

    if not (ant := shutil.which("ant")):
        typer.echo("Install Anthropic's ant CLI to sign in to a Claude Console workspace.", err=True)
        raise typer.Exit(1)
    status = subprocess.run(
        [ant, "auth", "login", "--profile", DEFAULT_CONSOLE_PROFILE, *(["--no-browser"] if no_browser else [])]
    ).returncode
    if status:
        raise typer.Exit(status)
    typer.echo("Signed in. Use mini -m anthropic/<model-id> --model-class anthropic_console.")
