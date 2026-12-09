"""Stdlib-only AST audit of the reviewed r12 patch import closure.

Build/audit only. Does not apply patches, import runtime hooks, or start Ray.
"""

import ast
import hashlib
import json
from importlib.util import resolve_name
from pathlib import Path
import subprocess

PIN = "275de34170654274616082721348b7edd9741d32"
PATCHES = (
    "sllm_load.patch", "runtime_kv_metadata.patch", "runtime_kv_restore.patch",
    "runtime_moe_metadata.patch", "runtime_sparse_a2a.patch", "runtime_elastic_ep.patch",
    "runtime_ray_dp_placement.patch", "runtime_ray_dp_unique_names.patch",
    "runtime_model_context_inventory.patch", "runtime_retained_ep_staging.patch",
    "runtime_context_fence.patch", "runtime_frozen_weight_stage.patch",
    "runtime_frozen_binding_probe.patch", "runtime_context_resize_guard.patch",
    "runtime_candidate_control_resume_guard.patch", "runtime_coordinator_idle_tail_probe.patch",
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def AST_sha(node):
    """Version-stable semantic AST encoding, independent of ast.dump defaults."""
    def encode(value):
        if isinstance(value, ast.AST):
            fields = []
            for name, item in ast.iter_fields(value):
                if name == "type_params":
                    if item:
                        raise RuntimeError("generic_Coordinator_AST_not_reviewed")
                    continue
                if item is None or item == []:
                    continue
                fields.append([name, encode(item)])
            return [type(value).__name__, fields]
        if isinstance(value, list):
            return [encode(item) for item in value]
        return value
    return sha(json.dumps(encode(node), sort_keys=True, separators=(",", ":")).encode())


def module_path(name):
    if not name.startswith("sllm.") or any(not part.isidentifier() for part in name.split(".")):
        raise RuntimeError("bounded_sllm_module_required:" + name)
    return name.replace(".", "/") + ".py"


def internal_imports(tree, fullname):
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = resolve_name("." * node.level + name, fullname.rpartition(".")[0])
            if name == "sllm" or name.startswith("sllm."):
                module_path(name)
                names = sorted({n.name for n in node.names})
                if "*" in names:
                    raise RuntimeError("wildcard_sllm_import_not_reviewable")
                result.append(dict(module=name, names=names))
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name.startswith("sllm."):
                    module_path(item.name)
                    result.append(dict(module=item.name, names=[]))
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            value = node.args[0].value
            call = ast.unparse(node.func)
            if (isinstance(value, str) and value.startswith("sllm.")
                    and (call.endswith("import_module") or call == "__import__")):
                raise RuntimeError("dynamic_sllm_import_requires_explicit_review:" + value)
    return sorted(result, key=lambda r: (r["module"], r["names"]))


def exports(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(n.asname or n.name.split(".")[0] for n in node.names)
    return names


def patch_inventory(root):
    patches, imports, targets = {}, [], set()
    for name in PATCHES:
        path = root / "sllm_store/vllm_patch" / name
        raw = path.read_bytes()
        patches[name] = sha(raw)
        for line in raw.decode().splitlines():
            if line.startswith("+++ b/vllm/"):
                targets.add(line[len("+++ b/vllm/"):])
            if line.startswith("+") and not line.startswith("+++"):
                code = line[1:].strip()
                if code.startswith(("from sllm.", "import sllm.")):
                    rows = internal_imports(ast.parse(code), "reviewed.patch")
                    imports.extend(dict(patch=name, **r) for r in rows)
    return patches, sorted(imports, key=lambda r: (r["patch"], r["module"], r["names"])), sorted(targets)


def closure(root, roots):
    pending, modules = set(roots), {}
    while pending:
        name = pending.pop()
        if name in modules:
            continue
        relative = module_path(name)
        path = root / relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise RuntimeError("dependency_missing_or_symlink:" + relative)
        raw = path.read_bytes()
        tree = ast.parse(raw)
        rows = internal_imports(tree, name)
        modules[name] = dict(path=relative, sha256=sha(raw),
                             exports=sorted(exports(tree)), imports=rows)
        pending.update(r["module"] for r in rows if r["module"] not in modules)
    for name, row in modules.items():
        for edge in row["imports"]:
            if not set(edge["names"]) <= set(modules[edge["module"]]["exports"]):
                raise RuntimeError("transitive_dependency_API_missing:" + name + ":" + edge["module"])
    return dict(sorted(modules.items()))


def apply_file_hunks(original, raw, name):
    """Reconstruct exact reviewed source in memory, no patch/file mutation."""
    lines = raw.decode().splitlines(keepends=True)
    header = f"diff --git a/vllm/{name} b/vllm/{name}\n"
    if header not in lines:
        return original
    start = lines.index(header)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("diff --git ")), len(lines))
    section, result, i = lines[start:end], original.decode(), 0
    while i < len(section):
        if not section[i].startswith("@@ "):
            i += 1
            continue
        old, new = [], []
        i += 1
        while i < len(section) and not section[i].startswith("@@ "):
            line = section[i]
            if line.startswith(" "):
                old.append(line[1:]); new.append(line[1:])
            elif line.startswith("-"):
                old.append(line[1:])
            elif line.startswith("+"):
                new.append(line[1:])
            elif line == "\n":
                old.append(line); new.append(line)
            else:
                raise RuntimeError("unsupported_reviewed_patch_syntax")
            i += 1
        before = "".join(old)
        if result.count(before) != 1:
            raise RuntimeError("reviewed_hunk_not_unique:" + name)
        result = result.replace(before, "".join(new), 1)
    return result.encode()


def coordinator_source(root):
    target = "v1/engine/coordinator.py"
    raw = subprocess.check_output(["git", "-C", str(root.parent / "vllm"),
                                   "show", PIN + ":vllm/" + target])
    for name in PATCHES:
        raw = apply_file_hunks(raw, (root / "sllm_store/vllm_patch" / name).read_bytes(), target)
    return raw


def coordinator_ASTs(raw):
    tree = ast.parse(raw)
    state = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EngineState")
    proc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DPCoordinatorProc")
    constructor = next(n for n in proc.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    return state, constructor


def build_contract(root, image_roots, transport_roots):
    patches, imports, targets = patch_inventory(root)
    roots = sorted(set(image_roots) | set(transport_roots) | {r["module"] for r in imports})
    modules = closure(root, roots)
    for row in imports:
        if not set(row["names"]) <= set(modules[row["module"]]["exports"]):
            raise RuntimeError("reviewed_patch_API_missing:" + row["module"])
    state, constructor = coordinator_ASTs(coordinator_source(root))
    return dict(schema=1, pinned_vllm_commit=PIN, patch_sha256=patches,
                patch_imports=imports, installed_vllm_audit_targets=targets,
                roots=roots, modules=modules,
                coordinator_constructor_AST_sha256=AST_sha(constructor),
                coordinator_engine_state_AST_sha256=AST_sha(state),
                scope="reviewed_r12_patch_import_and_recursive_sllm_closure_not_full_Image_or_GPU_proof")
