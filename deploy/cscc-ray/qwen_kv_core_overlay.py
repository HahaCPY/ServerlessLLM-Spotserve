"""Job-local import overlay for the exact previously observed r12 core source.

Installed files stay untouched. Ray's worker-process setup hook installs this
finder before actor classes are imported. An already imported/unknown core is
rejected. The patch files and resulting source are bound by the payload manifest.
"""

import ast
import hashlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import sys

CORE = "vllm.v1.engine.core"
EXPECTED = "65ee4be69d8e4821f5474922390fbc5e687a79c434b1f6d042d035ff2d34e4cd"
TAG = "_spotserve_qwen_kv_overlay"


def apply_hunks(source, patch):
    """Apply exact unique context; reject fuzz, offsets and unknown patch syntax."""
    result = source.decode()
    lines = patch.decode().splitlines(keepends=True)
    i = 0
    while i < len(lines):
        if not lines[i].startswith("@@ "):
            i += 1
            continue
        old, new = [], []
        i += 1
        while i < len(lines) and not lines[i].startswith("@@ "):
            line = lines[i]
            if line.startswith("diff --git "):
                break
            if line.startswith(" "):
                old.append(line[1:]); new.append(line[1:])
            elif line.startswith("-"):
                old.append(line[1:])
            elif line.startswith("+"):
                new.append(line[1:])
            elif line == "\n":
                old.append(line); new.append(line)
            else:
                raise RuntimeError("qwen_KV_overlay_unknown_patch_line")
            i += 1
        before = "".join(old)
        if not before or result.count(before) != 1:
            raise RuntimeError("qwen_KV_overlay_context_not_unique")
        result = result.replace(before, "".join(new), 1)
    return result.encode()


def transform(source, root=None):
    root = Path(root or Path(__file__).parent)
    if hashlib.sha256(source).hexdigest() != EXPECTED:
        raise RuntimeError("qwen_KV_overlay_unreviewed_installed_core")
    manifest = json.loads((root / "payload-manifest.json").read_text())
    for name in ("runtime_qwen4_source.patch", "runtime_qwen4_target.patch"):
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["sha256"].get(name):
            raise RuntimeError("qwen_KV_overlay_patch_integrity_failed")
        source = apply_hunks(source, raw)
    # Only this explicit smoke's source utility gains receipt-bound retirement.
    old = b"from sllm.vllm_qwen4_source import source_control"
    new = b"from sllm.spot.qwen_kv_release import source_control"
    if source.count(old) != 1:
        raise RuntimeError("qwen_KV_overlay_source_utility_not_unique")
    source = source.replace(old, new, 1)
    ast.parse(source)
    expected = manifest.get("KV_overlay_source_sha256")
    if hashlib.sha256(source).hexdigest() != expected:
        raise RuntimeError("qwen_KV_overlay_result_hash_mismatch")
    return source


class _Loader(importlib.abc.Loader):
    def __init__(self, path):
        self.path = Path(path)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raw = transform(self.path.read_bytes())
        exec(compile(raw, str(self.path) + "[qwen-KV-job-overlay]", "exec"), module.__dict__)
        setattr(module, TAG, dict(original_sha256=EXPECTED,
            executed_sha256=hashlib.sha256(raw).hexdigest(), installed_files_modified=False))


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != CORE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin or not Path(spec.origin).is_file():
            raise RuntimeError("qwen_KV_overlay_installed_core_missing")
        spec.loader = _Loader(spec.origin)
        return spec


def install():
    if CORE in sys.modules:
        if not getattr(sys.modules[CORE], TAG, None):
            raise RuntimeError("qwen_KV_overlay_core_imported_before_setup_hook")
        return
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def report():
    module = sys.modules.get(CORE)
    result = getattr(module, TAG, None)
    if not result:
        raise RuntimeError("qwen_KV_overlay_execution_not_observed")
    return dict(result)
