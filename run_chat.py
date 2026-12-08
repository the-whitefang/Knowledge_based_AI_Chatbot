#!/usr/bin/env python3
"""Top-level launcher for the local Suma Soft chatbot.

Starts the conversational CLI using the application's local virtual environment
at chatbot/.venv/bin/python3, ensuring all required dependencies and local model
libraries are available even when executed with system python3.

Usage:
    python3 run_chat.py                  # Launches interactive multi-turn chat
    python3 run_chat.py "<question>"    # Single-turn query
    python3 run_chat.py --help          # Shows all CLI options
"""

import os
import subprocess
import sys
from pathlib import Path


DEFAULT_COLLECTION = "Suma Soft v2.2 2026-12-04"


def main() -> int:
    project_root = Path(__file__).resolve().parent
    venv_python = project_root / "chatbot" / ".venv" / "bin" / "python3"

    # Verify virtual environment Python interpreter exists and is executable
    if not (venv_python.is_file() and os.access(venv_python, os.X_OK)):
        print(
            f"Error: Chatbot virtual environment Python interpreter not found or not executable at:\n"
            f"  {venv_python}\n"
            f"Please ensure the application virtual environment is set up at chatbot/.venv.",
            file=sys.stderr,
        )
        return 1

    # Determine CLI arguments: default to interactive mode if no arguments provided
    user_args = sys.argv[1:]
    if not user_args:
        cli_args = ["--interactive"]
    else:
        cli_args = user_args

    if os.getenv("CHATBOT_PDB") == "1":
        breakpoint()  # Inspect forwarded CLI arguments before creating child environment.

    # Prepare environment with project root on PYTHONPATH
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    if existing_pythonpath:
        env["PYTHONPATH"] = f"{project_root}:{existing_pythonpath}"
    else:
        env["PYTHONPATH"] = str(project_root)

    # Launch the currently validated staging corpus by default. Explicit shell
    # overrides remain available for comparison and reranker experiments.
    env.setdefault("COLLECTION_NAME", DEFAULT_COLLECTION)
    env.setdefault("SEMANTIC_RERANKER_ENABLED", "false")

    cmd = [str(venv_python), "-m", "chatbot.chat", *cli_args]

    try:
        res = subprocess.run(cmd, cwd=str(project_root), env=env)
        return res.returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
