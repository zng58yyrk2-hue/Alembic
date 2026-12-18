"""Command-line client of the harness core (one of several clients; the web workbench is another).

    python3 -I scripts/harness_cli.py list
    python3 -I scripts/harness_cli.py new "Snake game" --mode solo
    python3 -I scripts/harness_cli.py show <session>
    python3 -I scripts/harness_cli.py send <session> "Build ..." --info /tmp/qwen4_lab/info.json
    python3 -I scripts/harness_cli.py rename <session> "New title"
    python3 -I scripts/harness_cli.py delete <session>      # moves it to the trash
    python3 -I scripts/harness_cli.py trash | restore <entry>

``send`` needs a running lab server (scripts/max_lab/lab_server.py), prints progress as it happens, and
stops the task cleanly on Ctrl-C. Everything else works without a model.
"""
import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness.core import HarnessCore  # noqa: E402
from src.harness.sessions import SessionError, SessionStore  # noqa: E402


class _Offline:
    def generate_trajectory(self, *args, **kwargs):
        raise RuntimeError("no model connection; pass --info to send messages")


def _line(event):
    kind, who = event["type"], event.get("agent", "")
    if kind == "model_turn":
        return (f"[{who}] turn {event.get('turn')}: prompt {event.get('prompt_tokens')} "
                f"(cached {event.get('cached_tokens')}), {event.get('wall_s')}s, {event.get('finish')}")
    if kind == "tool_started":
        return f"[{who}]   -> {event['tool']} {json.dumps(event.get('arguments'), ensure_ascii=False)[:120]}"
    if kind == "tool_finished":
        return f"[{who}]   <- {event['tool']} {'ok' if event['ok'] else 'FAILED'} ({event.get('wall_s')}s)"
    if kind == "todo":
        return f"[{who}] todo: " + "; ".join(f"{i['status']}: {i['text']}" for i in event["items"])
    if kind in ("format_error", "paused", "resumed", "stop_requested", "run_finished", "interrupted"):
        return f"[{who}] {kind} " + json.dumps({k: v for k, v in event.items()
                                                 if k not in ("seq", "ts", "session", "agent", "type")},
                                                ensure_ascii=False)[:200]
    if kind == "answer":
        return f"\n{event['text']}\n\n{event.get('ledger', '')}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "new", "show", "send", "rename", "delete", "trash", "restore"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--mode", default="solo", choices=["quick", "solo", "ultra"])
    ap.add_argument("--info", help="connection file written by lab_server.py (needed for send)")
    opts = ap.parse_args()
    llm = _Offline()
    if opts.info:
        from src.core.deepconf import DeepConfClient
        info = json.loads(Path(opts.info).read_text(encoding="utf-8"))
        llm = DeepConfClient(info["base_url"], info["headers"])
    store = SessionStore()
    try:
        if opts.command == "trash":
            print("\n".join(store.trashed()) or "(trash is empty)")
            return 0
        if opts.command == "restore":
            print(store.restore(opts.args[0]))
            return 0
        core = HarnessCore(llm, store)
        try:
            if opts.command == "list":
                for row in core.list_sessions():
                    print(f"{row['id']}  {row['mode']:<5}  {row['status']:<8}  {row['title']}")
            elif opts.command == "new":
                print(core.create_session(" ".join(opts.args), opts.mode)["id"])
            elif opts.command == "show":
                print(json.dumps(core.get_session(opts.args[0]), ensure_ascii=False, indent=1)[:6000])
            elif opts.command == "rename":
                core.rename(opts.args[0], " ".join(opts.args[1:]))
            elif opts.command == "delete":
                print("moved to trash:", core.delete_session(opts.args[0]))
            elif opts.command == "send":
                sid, text = opts.args[0], " ".join(opts.args[1:])
                printed = threading.Lock()

                def show(event):
                    text_line = _line(event)
                    if text_line:
                        with printed:
                            print(text_line, flush=True)
                core.subscribe(sid, show)
                core.send_message(sid, text)
                try:
                    info = core.wait(sid)
                except KeyboardInterrupt:
                    print("\nstopping...", flush=True)
                    core.stop(sid)
                    info = core.wait(sid, 60)
                print(f"status: {info['status']}")
                return 0 if info["status"] == "done" else 1
        finally:
            core.shutdown()
    except (SessionError, IndexError) as exc:
        print(f"error: {exc or 'missing argument'}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
