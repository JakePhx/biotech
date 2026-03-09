"""
Run a short demo of the Aging Cure Agent System for video capture.
Uses config/demo_video.yaml (5 agents, short poll intervals) so activity is visible.
Usage:
  python scripts/run_demo_for_video.py              # Run until Ctrl+C
  python scripts/run_demo_for_video.py --duration 120   # Auto-stop after 2 minutes
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run demo for video capture")
    ap.add_argument(
        "--duration",
        type=int,
        default=0,
        help="Auto-stop after N seconds (0 = run until Ctrl+C)",
    )
    ap.add_argument(
        "--max-agents",
        type=int,
        default=5,
        help="Max simulation agents (default 5)",
    )
    args = ap.parse_args()

    config_path = PROJECT_ROOT / "config" / "demo_video.yaml"
    if not config_path.exists():
        print(f"Demo config not found: {config_path}")
        sys.exit(1)

    from src.main import run, _shutdown_event

    print()
    print("=" * 60)
    print("  AGING CURE AGENT SYSTEM – DEMO FOR VIDEO")
    print("  Config: config/demo_video.yaml")
    print(f"  Max agents: {args.max_agents}  |  Poll: 15–25 s")
    if args.duration > 0:
        print(f"  Auto-stop in: {args.duration} seconds")
    else:
        print("  Stop with: Ctrl+C")
    print("=" * 60)
    print()

    if args.duration > 0:
        def run_demo() -> None:
            run(
                max_agents=args.max_agents,
                use_placeholder_if_empty=True,
                config_path=config_path,
            )

        thread = threading.Thread(target=run_demo, daemon=True)
        thread.start()
        try:
            time.sleep(args.duration)
        except KeyboardInterrupt:
            pass
        print("\n[Demo] Stopping in a few seconds...")
        _shutdown_event.set()
        thread.join(timeout=15)
        print("[Demo] Done.")
    else:
        run(
            max_agents=args.max_agents,
            use_placeholder_if_empty=True,
            config_path=config_path,
        )


if __name__ == "__main__":
    main()
