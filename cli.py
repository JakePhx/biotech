"""
Command-line interface for starting the agent system with different profiles.
Usage: python cli.py run [--profile dev|prod|test] [--no-placeholder]
       python cli.py dashboard
       python cli.py test
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def _env_for_profile(profile: str) -> None:
    if profile == "test":
        os.environ.setdefault("LLM_PROVIDER", "mock")
        os.environ.setdefault("PYTHONPATH", str(PROJECT_ROOT))
    elif profile == "dev":
        os.environ.setdefault("LOG_LEVEL", "DEBUG")
    # prod: use defaults from config


def main() -> int:
    parser = argparse.ArgumentParser(description="Aging Cure AI Agent System CLI")
    sub = parser.add_subparsers(dest="command", help="Command")

    run_parser = sub.add_parser("run", help="Run the agent system")
    run_parser.add_argument("--profile", choices=["dev", "prod", "test"], default="prod", help="Profile: dev, prod, test")
    run_parser.add_argument("--no-placeholder", action="store_true", help="Do not use placeholder simulations if dir empty")
    run_parser.add_argument("--max-agents", type=int, default=None, help="Max simulation agents (default from config)")

    sub.add_parser("dashboard", help="Launch Streamlit dashboard")
    sub.add_parser("test", help="Run pytest test suite")

    args = parser.parse_args()

    if args.command == "run":
        _env_for_profile(args.profile)
        from src.main import run
        run(
            max_agents=args.max_agents,
            use_placeholder_if_empty=not args.no_placeholder,
        )
        return 0

    if args.command == "dashboard":
        import subprocess
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(PROJECT_ROOT / "dashboard" / "app.py"),
            "--server.port=8501",
        ], cwd=str(PROJECT_ROOT))
        return 0

    if args.command == "test":
        _env_for_profile("test")
        import pytest
        return pytest.main([str(PROJECT_ROOT / "tests"), "-v", "--tb=short"])

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
