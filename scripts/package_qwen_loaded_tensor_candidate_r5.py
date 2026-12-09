#!/usr/bin/env python3
"""r5 reviewed source-profile fix; r4 runtime/wire logic reused unchanged."""

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from package_qwen_loaded_tensor_candidate_r2 import ROOT, REVISION, SOURCES as R2_SOURCES
import qwen_startup_dependency_audit as audit

sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen_loaded_import_gate_r5 as gate
import qwen_loaded_import_gate_r4 as wire_gate
import inspect_qwen_candidate_kernel_r5 as kernel_sources
import qwen_loaded_import_gate as legacy


def literal_constants(relative):
    """Read reviewed literals without importing canary/serving runtime modules."""
    values = {}
    for node in ast.parse((ROOT / relative).read_bytes()).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            values[target.id] = value
        elif (isinstance(target, ast.Tuple) and isinstance(value, tuple)
              and len(target.elts) == len(value) and all(isinstance(n, ast.Name) for n in target.elts)):
            values.update({n.id: v for n, v in zip(target.elts, value)})
    return values


def verify_kernel_profile_provenance(contract):
    """Reconstruct ONE reviewed config file, not the stopped full Image build."""
    import subprocess
    name = kernel_sources.CONFIG_FILE
    patch_name = "runtime_sparse_a2a.patch"
    patch = (ROOT / "sllm_store/vllm_patch" / patch_name).read_bytes()
    if audit.sha(patch) != kernel_sources.PATCH_PROVENANCE[patch_name] or (
            contract["patch_sha256"][patch_name] != audit.sha(patch)):
        raise RuntimeError("reviewed_sparse_patch_provenance_drift")
    originals = {n: subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"),
                 "show", audit.PIN + ":vllm/" + n]) for n in kernel_sources.EXPECTED}
    if {n: audit.sha(raw) for n, raw in originals.items()} != kernel_sources.SOURCE_PROFILES[kernel_sources.UPSTREAM_PROFILE]:
        raise RuntimeError("pinned_upstream_kernel_source_drift")
    rebuilt = audit.apply_file_hunks(originals[name], patch, name)
    if audit.sha(rebuilt) != kernel_sources.EXPECTED[name]:
        raise RuntimeError("sparse_config_reconstruction_does_not_match_reviewed_tuple")
    before, after = ast.parse(originals[name]), ast.parse(rebuilt)
    cls = next(n for n in after.body if isinstance(n, ast.ClassDef) and n.name == "FusedMoEParallelConfig")
    added = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "use_spotserve_sparse_kernels"]
    if len(added) != 1:
        raise RuntimeError("only_reviewed_sparse_property_required")
    expected = ast.parse("""@property
def use_spotserve_sparse_kernels(self):
    return self.use_all2all_kernels and self.all2all_backend == 'spotserve_sparse'
""").body[0]
    if ast.dump(added[0], include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise RuntimeError("unexpected_sparse_property_semantics")
    cls.body.remove(added[0])
    if ast.dump(before, include_attributes=False) != ast.dump(after, include_attributes=False):
        raise RuntimeError("other_config_semantics_changed")
    return dict(pinned_commit=audit.PIN, patch_sha256=dict(kernel_sources.PATCH_PROVENANCE),
                reconstructed_config_sha256=audit.sha(rebuilt),
                config_AST_delta="only_FusedMoEParallelConfig.use_spotserve_sparse_kernels",
                all_other_config_AST_unchanged=True)


def package(output):
    contract = gate.load_contract(ROOT / "deploy/cscc-ray")
    rebuilt = audit.build_contract(ROOT, contract["roots"], [])
    if rebuilt != contract:
        raise RuntimeError("reviewed_startup_contract_drift_do_not_package")
    provenance = verify_kernel_profile_provenance(contract)
    kernel = literal_constants("deploy/cscc-ray/qwen_candidate_kernel_probe.py")
    protocol = literal_constants("deploy/cscc-ray/qwen_loaded_tensor_protocol_r4.py")
    if (protocol["RPC_REVISION"] != wire_gate.PACKAGE_REVISION
            or (protocol["KERNEL_RPC_TIMEOUT_S"], protocol["KERNEL_UTILITY_TIMEOUT_S"]) != (180, 150)
            or (kernel["CASES"], kernel["RTOL"], kernel["ATOL"]) != ((1, 4), .02, .002)):
        raise RuntimeError("unreviewed_detached_kernel_policy_do_not_package")
    sources = {k: v for k, v in R2_SOURCES.items() if k not in ("qwen_loaded_import_gate.py",
        "qwen_loaded_tensor_protocol.py", "qwen_loaded_tensor_rpc.py")}
    sources.update({
        "run_qwen_loaded_tensor_candidate.py": "deploy/cscc-ray/run_qwen_loaded_tensor_candidate_r4.py",
        "qwen_loaded_import_gate_r4.py": "deploy/cscc-ray/qwen_loaded_import_gate_r5.py",
        **{name: "deploy/cscc-ray/" + name for name in (
            "qwen_loaded_tensor_protocol_r4.py", "qwen_loaded_tensor_rpc_r4.py",
            "qwen_candidate_kernel_probe.py", "inspect_qwen_candidate_kernel.py")},
        "qwen_startup_dependency_audit.py": "scripts/qwen_startup_dependency_audit.py",
        gate.CONTRACT_FILE: "deploy/cscc-ray/" + gate.CONTRACT_FILE,
        "README.md": "deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE_R5.md",
    })
    sources["inspect_qwen_candidate_kernel.py"] = "deploy/cscc-ray/inspect_qwen_candidate_kernel_r5.py"
    sources.update({r["path"]: r["path"] for r in contract["modules"].values()})
    files = {}
    for name, source in sources.items():
        path = ROOT / source
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("regular_candidate_source_required:" + source)
        data = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(data, filename=name)
        files[name] = data
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        files[name] = b'"""Isolated canary payload; no serving initialization."""\n'
    manifest = dict(revision=REVISION, package_revision=gate.PACKAGE_REVISION,
        entrypoint="run_qwen_loaded_tensor_candidate.py",
        sha256={n: hashlib.sha256(d).hexdigest() for n, d in files.items()},
        runtime_dependency=dict(module=legacy.MODULE, sha256=legacy.EXPECTED_SHA256,
                                required_APIs=legacy.REQUIRED_APIS),
        startup_dependency_contract_sha256=gate.CONTRACT_SHA256,
        startup_dependency_module_count=len(contract["modules"]),
        startup_dependency_scope=contract["scope"],
        maximum_GPU_demand=2, maximum_engine_loads=1, additional_GPU_Actors_for_transfer=0,
        source_rank=0, source_expert=0, target_candidate_rank=1, candidate_model_binding=False,
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        detached_kernel_revision=kernel["REVISION"], kernel_source_sha256=kernel_sources.EXPECTED,
        kernel_source_profile=kernel_sources.PATCHED_PROFILE,
        kernel_patch_sha256=kernel_sources.PATCH_PROVENANCE,
        kernel_profile_provenance=provenance, wire_protocol_revision=protocol["RPC_REVISION"],
        reused_r4_runtime_unchanged=True,
        kernel_RPC_timeout_s=protocol["KERNEL_RPC_TIMEOUT_S"],
        kernel_utility_timeout_s=protocol["KERNEL_UTILITY_TIMEOUT_S"],
        detached_kernel_cases=list(kernel["CASES"]), kernel_rtol=kernel["RTOL"], kernel_atol=kernel["ATOL"],
        explicit_kernel_buffer_budget_bytes=32 * 1024**2,
        minimum_free_GPU_bytes_before_kernel=512 * 1024**2,
        native_kernel_workspace_or_JIT_peak_guaranteed=False,
        engine_startup_timeout_s=1800, automatic_retry=False, selected_projection_byte_limit=64 * 1024**2,
        user_inference_requests=0, source_checkpoint_reconstruction=False,
        scope="private_idle_EP2_NIXL_candidate_detached_single_Expert_kernel_not_model_rebinding",
        image_build_required=False, job_submitted=False, formal_ready=False)
    files["payload-manifest.json"] = json.dumps(manifest, indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(data), 0o644, 0
            archive.addfile(item, io.BytesIO(data))
    return dict(archive=str(Path(output).resolve()), member_count=len(files),
                sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(),
                package_revision=gate.PACKAGE_REVISION, job_submitted=False, formal_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
