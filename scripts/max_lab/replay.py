"""Record every model reply of a lab run, and replay recorded replies without the model.

RecordingClient wraps a DeepConfClient: each trajectory it returns is appended to a JSONL file with the
problem id, the branch id, a hash of the request messages and the order in which race branches finished.
ReplayClient serves those trajectories back to the engine in the recorded completion order and honours
early stopping like DeepConfClient.generate_parallel_race.

A request that was not recorded raises ReplayMiss, and that question must run live again. That happens
for a new branch, for changed request text, or for a branch the recorded run cancelled that is now needed.
Replay uses the real clock, so stages run instantly: decisions that depend on elapsed time are not
reproduced, and token accounting uses the recorded charges.
"""
import dataclasses
import hashlib
import json
import threading
from pathlib import Path

from src.core.deepconf import TrajectoryResult


class ReplayMiss(RuntimeError):
    """The engine asked for a reply that the recording cannot provide."""


def messages_hash(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


class RecordingClient:
    def __init__(self, inner, path):
        self.inner, self.path, self.problem = inner, Path(path), None
        self.global_abort = getattr(inner, "global_abort", None)
        self.vision_enabled = getattr(inner, "vision_enabled", False)
        self._lock = threading.Lock()

    def _write(self, messages, tr, seq):
        row = dict(problem=self.problem, branch_id=tr.branch_id, messages=messages_hash(messages), seq=seq,
                   trajectory=dataclasses.asdict(tr))
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def generate_trajectory(self, messages, **kwargs):
        tr = self.inner.generate_trajectory(messages, **kwargs)
        self._write(messages, tr, 0)
        return tr

    def generate_parallel(self, specs, **kwargs):
        results = self.inner.generate_parallel(specs, **kwargs)
        messages = {s["kwargs"]["branch_id"]: s["messages"] for s in specs}
        for seq, tr in enumerate(sorted(results, key=lambda t: t.wall_s)):
            self._write(messages[tr.branch_id], tr, seq)
        return results

    def generate_parallel_race(self, specs, *, early_stop_fn=None, **kwargs):
        order = []

        def tracked(index, tr, results):
            order.append(index)
            return bool(early_stop_fn(index, tr, results)) if early_stop_fn else False

        results = self.inner.generate_parallel_race(specs, early_stop_fn=tracked, **kwargs)
        rest = sorted((i for i, tr in enumerate(results) if tr is not None and i not in order),
                      key=lambda i: results[i].wall_s)
        for seq, index in enumerate(order + rest):
            self._write(specs[index]["messages"], results[index], seq)
        return results


class ReplayClient:
    def __init__(self, path):
        self.records, self.used, self.problem, self.global_abort = {}, {}, None, None
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                self.records.setdefault((row["problem"], row["branch_id"]), []).append(row)

    def _row(self, messages, branch_id):
        key = (self.problem, branch_id)
        rows, used = self.records.get(key, []), self.used.get(key, 0)
        if used >= len(rows):
            raise ReplayMiss(f"no recorded reply for {key}")
        if rows[used]["messages"] != messages_hash(messages):
            raise ReplayMiss(f"request text changed for {key}")
        self.used[key] = used + 1
        return rows[used]

    @staticmethod
    def _needed(row):
        tr = TrajectoryResult(**row["trajectory"])
        if tr.aborted and tr.abort_reason == "sibling_early_exit":
            raise ReplayMiss(f"{tr.branch_id} was cancelled in the recorded run but is needed now")
        return tr

    def generate_trajectory(self, messages, *, branch_id, **kwargs):
        return self._needed(self._row(messages, branch_id))

    def generate_parallel(self, specs, **kwargs):
        return [self._needed(self._row(s["messages"], s["kwargs"]["branch_id"])) for s in specs]

    def generate_parallel_race(self, specs, *, early_stop_fn=None, **kwargs):
        rows = [(self._row(s["messages"], s["kwargs"]["branch_id"]), i) for i, s in enumerate(specs)]
        results, stopped = [None] * len(specs), False
        for row, index in sorted(rows, key=lambda item: (item[0]["seq"], item[1])):
            if stopped:
                fields = dict(row["trajectory"], content="", reasoning="", aborted=True, infra_error=None,
                              abort_reason="sibling_early_exit", finish_reason="cancelled",
                              budget_charge_tokens=specs[index]["kwargs"].get("max_tokens"))
                results[index] = TrajectoryResult(**fields)
                continue
            results[index] = self._needed(row)
            stopped = bool(early_stop_fn and early_stop_fn(index, results[index], list(results)))
        return results
