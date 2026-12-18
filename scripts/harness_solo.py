"""Run the single-agent harness (Phase 1) against an already running lab server.

Start the model first through the project's safety machinery (GPU lease, watchdog, orphan guard):
    python3 -I scripts/max_lab/lab_server.py --info /tmp/qwen4_lab/info.json --stop /tmp/qwen4_lab/stop
then, in another terminal:
    python3 -I scripts/harness_solo.py --info /tmp/qwen4_lab/info.json --task "Write ... and test it"
The task folder and its events.jsonl are created under workspaces/<task id>/.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.agent_loop import AgentConfig, run_agent  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--info", required=True, help="connection file written by lab_server.py")
    ap.add_argument("--task", required=True, help="task text, or @path to read it from a file")
    ap.add_argument("--effort", default="xhigh", choices=["low", "high", "xhigh", "off"])
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--deadline-s", type=float, default=3600.0)
    ap.add_argument("--token-budget", type=int, default=None)
    args = ap.parse_args()
    info = json.loads(Path(args.info).read_text(encoding="utf-8"))
    task = Path(args.task[1:]).read_text(encoding="utf-8") if args.task.startswith("@") else args.task
    client = DeepConfClient(info["base_url"], info["headers"])
    result = run_agent(client, task, AgentConfig(effort=args.effort, max_turns=args.max_turns,
                                                 deadline_s=args.deadline_s, token_budget=args.token_budget))
    print(f"STATUS {result.status} after {result.turns} turns, {result.charged_tokens} tokens; folder {result.task_dir}")
    print(result.answer)
    print()
    print(result.ledger())
    return 0 if result.status == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
