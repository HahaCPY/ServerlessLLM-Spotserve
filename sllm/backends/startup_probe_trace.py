"""Standard-library-only tracing for the opt-in EP4 startup diagnostic."""

from contextlib import contextmanager
from datetime import datetime
import faulthandler
import functools
import json
import os
from pathlib import Path
import socket
import threading
import time
import traceback
from zoneinfo import ZoneInfo


PROBE_ENV_KEYS = (
    "SLLM_EP4_PROBE_DIR", "SLLM_EP4_PROBE_STACK_INTERVAL_S",
    "SLLM_EP4_PROBE_NAMESPACE", "PYTHONPATH",
    "SLLM_EP4_LOAD_GATE_TIMEOUT_S",
)


class StartupTrace:
    def __init__(self, output, role, metadata=None, stack_interval=120):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata or (lambda: {})
        self.role = role
        self.active = []
        self.lock = threading.RLock()
        self.closed = False
        label = f"{role}-{socket.gethostname()}-{os.getpid()}"
        self.events_path = self.output / f"{label}.jsonl"
        self.stack_path = self.output / f"{label}.stacks.txt"
        self.events = self.events_path.open("a", encoding="utf-8", buffering=1)
        self.stacks = self.stack_path.open("a", buffering=1)
        self.armed = stack_interval > 0
        if self.armed:
            faulthandler.dump_traceback_later(
                stack_interval, repeat=True, file=self.stacks
            )
        self.emit("trace_started", "trace")

    def emit(self, event, step, **details):
        with self.lock:
            row = {
                "at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
                "monotonic_s": time.monotonic(), "pid": os.getpid(),
                "hostname": socket.gethostname(), "role": self.role,
                "event": event, "step": step, "active_steps": list(self.active),
                **self.metadata(), **details,
            }
            line = json.dumps(row, sort_keys=True)
            self.events.write(line + "\n")
            print("EP4_STARTUP_TRACE=" + line, flush=True)

    @contextmanager
    def step(self, name, **details):
        started = time.monotonic()
        with self.lock:
            self.active.append(name)
            self.emit("begin", name, **details)
        try:
            yield
        except BaseException as exc:
            self.emit("error", name, error=repr(exc), elapsed_s=time.monotonic() - started)
            traceback.print_exc(file=self.stacks)
            self.stacks.flush()
            raise
        finally:
            with self.lock:
                self.active.pop()
                self.emit("end", name, elapsed_s=time.monotonic() - started)

    def wrap(self, obj, attribute, label=None):
        original = getattr(obj, attribute)
        if getattr(original, "_ep4_probe_wrapped", False):
            return

        @functools.wraps(original)
        def traced(*args, **kwargs):
            safe = {key: value for key, value in kwargs.items()
                    if isinstance(value, (int, float, bool, str, type(None)))}
            if attribute == "_dummy_run" and args and isinstance(args[0], int):
                safe["positional_num_tokens"] = args[0]
            with self.step(label or attribute, call_options=safe):
                return original(*args, **kwargs)

        traced._ep4_probe_wrapped = True
        setattr(obj, attribute, traced)

    def close(self):
        if self.closed:
            return
        self.emit("trace_closed", "trace")
        if self.armed:
            faulthandler.cancel_dump_traceback_later()
        self.events.close()
        self.stacks.close()
        self.closed = True


def forward_probe_environment(vllm_envs):
    """Make this process copy diagnostic paths to its own vLLM child actors."""
    for key in PROBE_ENV_KEYS:
        vllm_envs.environment_variables[key] = lambda key=key: os.getenv(key, "")


def latest_steps(output):
    rows = []
    for path in sorted(Path(output).glob("*.jsonl")):
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 16384))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            try:
                row = json.loads(line)
                rows.append({key: row.get(key) for key in (
                    "role", "hostname", "pid", "dp_rank", "event", "step", "active_steps", "at"
                )})
                break
            except json.JSONDecodeError:
                continue
    return rows
