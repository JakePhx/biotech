"""
Execute a Jupyter notebook OR a plain Python script and capture results as an agent-style report.
Uses in-process execution (no Jupyter kernel) to avoid "No such kernel named python3".
"""

from __future__ import annotations

import io
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def run_notebook(
    notebook_path: Path | str,
    cwd: Optional[Path] = None,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    """
    Execute a Jupyter notebook (.ipynb) or Python script (.py) in-process and return a report dict.
    - findings: str (stdout)
    - cure_solutions, new_ideas, improvements: lists
    - success: bool, error: str | None
    """
    path = Path(notebook_path)

    # Route .py files to a dedicated executor
    if path.suffix == ".py":
        return _run_python_script(path, cwd)

    if not path.is_file() or path.suffix != ".ipynb":
        logger.warning("Invalid notebook path: %s (cwd=%s)", path, Path.cwd())
        return {
            "findings": f"Notebook not found or invalid: {path}",
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "cell_errors": [],
            "error": "Invalid notebook path",
        }

    work_dir = Path(cwd or path.parent).resolve()

    try:
        import nbformat
    except ImportError:
        return {
            "findings": "nbformat not installed; pip install nbformat",
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "cell_errors": [],
            "error": "nbformat not installed",
        }

    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    old_cwd = os.getcwd()
    try:
        sys.stdout = stdout_capture
        os.chdir(work_dir)
        with open(path, encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        cell_errors = _execute_notebook_inprocess(nb)
    except Exception as e:
        logger.warning("Notebook execution failed for %s: %s", path.name, e)
        return {
            "findings": stdout_capture.getvalue() or str(e),
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "cell_errors": [str(e)],
            "error": str(e),
        }
    finally:
        sys.stdout = old_stdout
        os.chdir(old_cwd)

    out_text = stdout_capture.getvalue()
    findings = out_text[:8000] if out_text else "Notebook executed; no stdout captured."
    return {
        "findings": findings,
        "cure_solutions": _extract_cure_like(findings),
        "new_ideas": _extract_ideas(findings),
        "improvements": _extract_improvements(findings),
        "success": len(cell_errors) == 0,
        "cell_errors": cell_errors,
        "error": "; ".join(cell_errors) if cell_errors else None,
    }


def _run_python_script(path: Path, cwd: Optional[Path] = None) -> dict[str, Any]:
    """Execute a plain .py agent script in-process and capture stdout."""
    if not path.is_file():
        logger.warning("Python script not found: %s", path)
        return {
            "findings": f"Script not found: {path}",
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "cell_errors": [],
            "error": "Script not found",
        }

    work_dir = Path(cwd or path.parent).resolve()
    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    old_cwd = os.getcwd()
    old_argv = sys.argv[:]

    try:
        sys.stdout = stdout_capture
        os.chdir(work_dir)
        sys.argv = [str(path)]  # prevent argparse issues in scripts

        source = path.read_text(encoding="utf-8")
        namespace: dict[str, Any] = {"__name__": "__main__", "__file__": str(path)}
        exec(compile(source, str(path), "exec"), namespace)  # noqa: S102
        error = None
        success = True
    except SystemExit:
        # Many scripts call sys.exit(0) on clean completion — treat as success
        error = None
        success = True
    except Exception as e:
        logger.warning("Script execution error in %s: %s", path.name, e)
        error = f"{type(e).__name__}: {e}"
        success = False
    finally:
        sys.stdout = old_stdout
        os.chdir(old_cwd)
        sys.argv = old_argv

    out_text = stdout_capture.getvalue()
    findings = out_text[:8000] if out_text else f"Script {path.name} executed; no output captured."

    return {
        "findings": findings,
        "cure_solutions": _extract_cure_like(findings),
        "new_ideas": _extract_ideas(findings),
        "improvements": _extract_improvements(findings),
        "success": success,
        "cell_errors": [error] if error else [],
        "error": error,
    }


def _execute_notebook_inprocess(nb: Any) -> list[str]:
    """Run each code cell in the current Python process. No Jupyter kernel."""
    namespace: dict[str, Any] = {}
    cell_errors: list[str] = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        if isinstance(source, list):
            source = "".join(source)
        source = source.strip()
        if not source:
            continue
        try:
            exec(compile(source, f"<cell {cell.get('id', '')}>", "exec"), namespace)  # noqa: S102
        except Exception as e:
            msg = f"[Cell error: {type(e).__name__}: {e}]"
            cell_errors.append(msg)
            print(msg, file=sys.stdout)
    return cell_errors


def _extract_cure_like(text: str) -> list[str]:
    ideas = []
    for line in text.splitlines():
        line = line.strip()
        if not line or len(line) < 20:
            continue
        if any(k in line.lower() for k in ("predict", "model", "accuracy", "auc", "risk", "outcome", "efficacy")):
            ideas.append(line[:500])
        if len(ideas) >= 5:
            break
    return ideas[:5]


def _extract_ideas(text: str) -> list[str]:
    ideas = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) > 30 and any(k in line.lower() for k in ("suggest", "recommend", "improve", "feature")):
            ideas.append(line[:300])
    return ideas[:3]


def _extract_improvements(text: str) -> list[str]:
    return _extract_ideas(text)
