"""CPU source reconstruction/AST audit only; no installed image or GPU proof."""

import ast
import copy
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import inspect_qwen_runtime_contract as source
import run_qwen_ep2_layout_probe as runner

PIN = "275de34170654274616082721348b7edd9741d32"
MODEL = "model_executor/models/qwen2_moe.py"
METHOD = "model_executor/layers/fused_moe/unquantized_fused_moe_method.py"
LAYER = "model_executor/layers/fused_moe/layer.py"
PROFILES = (source.UPSTREAM_PROFILE, source.PATCHED_PROFILE)


def apply_reviewed_file_hunks(original, name, patch_name):
    """Strict in-memory reconstruction, no git/installed source modifications."""
    raw = (ROOT / "sllm_store/vllm_patch" / patch_name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.PATCH_PROVENANCE[patch_name]:
        raise AssertionError("reviewed patch provenance changed")
    lines = raw.decode().splitlines(keepends=True)
    start = lines.index(f"diff --git a/vllm/{name} b/vllm/{name}\n")
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("diff --git ")), len(lines))
    section = lines[start:end]
    result, i = original.decode(), 0
    while i < len(section):
        if not section[i].startswith("@@ "):
            i += 1
            continue
        old, new = [], []
        i += 1
        while i < len(section) and not section[i].startswith("@@ "):
            line = section[i]
            if line.startswith(" "):
                old.append(line[1:])
                new.append(line[1:])
            elif line.startswith("-"):
                old.append(line[1:])
            elif line.startswith("+"):
                new.append(line[1:])
            elif line == "\n":
                old.append(line)
                new.append(line)
            else:
                raise AssertionError("unsupported patch syntax")
            i += 1
        before, after = "".join(old), "".join(new)
        if result.count(before) != 1:
            raise AssertionError("hunk must match exactly once without fuzz")
        result = result.replace(before, after, 1)
    return result.encode()


class ReviewedSourceProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = ROOT.parent / "vllm"
        actual = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "v0.11.2^{commit}"], text=True).strip()
        if actual != PIN:
            raise AssertionError("wrong pinned upstream commit")
        cls.upstream = {name: subprocess.check_output(
            ["git", "-C", str(repo), "show", PIN + ":vllm/" + name])
            for name in source.EXPECTED}
        cls.patched = dict(cls.upstream)
        for name, patch_name in ((MODEL, "runtime_elastic_ep.patch"),
                                 (METHOD, "runtime_moe_metadata.patch")):
            cls.patched[name] = apply_reviewed_file_hunks(cls.upstream[name], name, patch_name)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qwen-reviewed-loader-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write(self.patched)

    def write(self, files):
        for name, raw in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)

    def installed(self, profiles=PROFILES, version="0.11.2"):
        with patch.object(source, "package_root", side_effect=lambda p: (
                self.root if p == "vllm" else None)), \
                patch.object(source, "version", return_value=version):
            return source.inspect(allowed_profiles=profiles)

    def test_reconstructs_exact_observed_Head_hashes_and_pinned_upstream(self):
        self.assertEqual(hashlib.sha256(self.patched[MODEL]).hexdigest(),
            "a84e2a651a9805d8db36a4fe80541cb46a5da3d789a1b1079fcb71b998bb5157")
        self.assertEqual(hashlib.sha256(self.patched[METHOD]).hexdigest(),
            "1417865a33ecb3897c594f5488d19a395bbf4413f9bb95c02c58c7b8e538de81")
        for profile, files in ((source.UPSTREAM_PROFILE, self.upstream),
                               (source.PATCHED_PROFILE, self.patched)):
            self.assertEqual({n: hashlib.sha256(b).hexdigest() for n, b in files.items()},
                             source.SOURCE_PROFILES[profile])

    def test_seven_selected_mapping_loader_and_postprocess_method_ASTs_unchanged(self):
        def method(raw, cls, name):
            tree = ast.parse(raw)
            c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
            fn = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)
            return ast.dump(fn, include_attributes=False)
        for file, cls, name in (
            (MODEL, "Qwen2MoeModel", "get_expert_mapping"),
            (MODEL, "Qwen2MoeModel", "load_weights"),
            (MODEL, "Qwen2MoeForCausalLM", "load_weights"),
            (MODEL, "Qwen2MoeSparseMoeBlock", "forward"),
            (METHOD, "UnquantizedFusedMoEMethod", "create_weights"),
            (METHOD, "UnquantizedFusedMoEMethod", "_maybe_pad_weight"),
            (METHOD, "UnquantizedFusedMoEMethod", "process_weights_after_loading"),
        ):
            with self.subTest(method=cls + "." + name):
                self.assertEqual(method(self.upstream[file], cls, name),
                                 method(self.patched[file], cls, name))
        self.assertEqual(self.upstream[LAYER], self.patched[LAYER])

    def test_complete_patched_tuple_passes_without_active_model_claims(self):
        report = self.installed()
        self.assertTrue(source.installed_profile_matches(report, source.PATCHED_PROFILE))
        self.assertFalse(source.installed_profile_matches(report, source.UPSTREAM_PROFILE))
        self.assertEqual(report["reviewed_patch_sha256"], source.PATCH_PROVENANCE)
        self.assertFalse(report["loader_sources"][MODEL]["upstream_source_match"])
        self.assertTrue(report["loader_sources"][MODEL]["pinned_source_match"])
        for flag in ("active_model_layout_verified", "runtime_rebinding_verified",
                     "GPU_requests_added", "formal_ready"):
            self.assertIs(report[flag], False)

    def test_existing_default_stays_upstream_only(self):
        report = self.installed(profiles=None)
        self.assertEqual(report["status"], "blocked_source_or_version")
        self.assertIsNone(report["matched_source_profile"])
        self.assertEqual(report["allowed_source_profiles"], [source.UPSTREAM_PROFILE])

    def test_complete_upstream_also_passes_when_explicitly_allowed(self):
        self.write(self.upstream)
        report = self.installed()
        self.assertTrue(source.installed_profile_matches(report, source.UPSTREAM_PROFILE))
        self.assertFalse(report["reviewed_patch_sha256"])
        self.assertEqual(self.installed((source.PATCHED_PROFILE,))["status"],
                         "blocked_source_or_version")

    def test_every_upstream_patched_combination_requires_a_whole_profile(self):
        for model_patched, method_patched in itertools.product((False, True), repeat=2):
            self.write(dict(self.upstream,
                **{MODEL: (self.patched if model_patched else self.upstream)[MODEL],
                   METHOD: (self.patched if method_patched else self.upstream)[METHOD]}))
            report = self.installed()
            with self.subTest(model=model_patched, method=method_patched):
                self.assertEqual(report["status"] == "passed_pinned_loader_source_only",
                                 model_patched == method_patched)

    def test_unknown_source_change_in_each_file_is_rejected(self):
        for name in self.patched:
            self.write(self.patched)
            path = self.root / name
            path.write_bytes(path.read_bytes() + b"\n# unreviewed byte change\n")
            report = self.installed()
            with self.subTest(file=name):
                self.assertEqual(report["status"], "blocked_source_or_version")
                self.assertIsNone(report["matched_source_profile"])

    def test_missing_or_invalid_source_is_rejected(self):
        path = self.root / MODEL
        path.unlink()
        self.assertEqual(self.installed()["status"], "blocked_source_or_version")
        path.write_text("def invalid(\n")
        report = self.installed()
        self.assertEqual(report["status"], "blocked_source_or_version")
        self.assertEqual(report["loader_sources"][MODEL]["error"], "SyntaxError")

    def test_wrong_or_missing_installed_version_is_rejected(self):
        for version in (None, "0.11.1", "0.11.2+unknown", "0.12.0"):
            report = self.installed(version=version)
            with self.subTest(version=version):
                self.assertEqual(report["status"], "blocked_source_or_version")
                self.assertFalse(source.installed_profile_matches(report, source.PATCHED_PROFILE))

    def test_unknown_empty_duplicate_or_freeform_hash_profiles_rejected(self):
        for profiles in ((), [], "upstream_vllm_0_11_2", ("unknown",),
                         (source.PATCHED_PROFILE,) * 2, ({MODEL: "0" * 64},)):
            with self.subTest(profiles=profiles), self.assertRaises(ValueError):
                self.installed(profiles)

    def test_offline_root_does_not_establish_installed_Image_identity(self):
        report = source.inspect(self.root, allowed_profiles=PROFILES)
        self.assertEqual(report["status"], "passed_pinned_loader_source_only")
        self.assertEqual(report["source_origin"], "explicit_offline_root")
        self.assertFalse(source.installed_profile_matches(report, source.PATCHED_PROFILE))

    def test_status_or_profile_name_alone_cannot_forge_complete_source_evidence(self):
        report = self.installed()
        mutations = [lambda r: r.update(matched_source_profile=source.UPSTREAM_PROFILE),
            lambda r: r.update(source_origin="explicit_offline_root"),
            lambda r: r.update(versions=None),
            lambda r: r.update(loader_sources={}),
            lambda r: r["loader_sources"][MODEL].update(sha256="0" * 64),
            lambda r: r["loader_sources"][MODEL].update(expected_sha256="0" * 64),
            lambda r: r["loader_sources"][MODEL].update(pinned_source_match=False)]
        for mutate in mutations:
            row = copy.deepcopy(report)
            mutate(row)
            self.assertFalse(source.installed_profile_matches(row, source.PATCHED_PROFILE))
        self.assertFalse(source.installed_profile_matches(report, []))
        self.assertFalse(source.installed_profile_matches(None, source.PATCHED_PROFILE))

    def test_real_Head_gate_accepts_reconstructed_profile_and_persists_failed_report(self):
        captured = []
        with patch.object(source, "package_root", side_effect=lambda p: (
                self.root if p == "vllm" else None)), \
                patch.object(source, "version", return_value="0.11.2"):
            report = runner.source_check(captured.append)
            self.assertEqual(report["matched_source_profile"], source.PATCHED_PROFILE)
            self.assertEqual(captured, [report])
            path = self.root / MODEL
            path.write_bytes(path.read_bytes() + b"\n# unknown\n")
            with self.assertRaisesRegex(RuntimeError, "installed_loader_source_gate_blocked"):
                runner.source_check(captured.append)
        self.assertEqual(captured[-1]["status"], "blocked_source_or_version")

    def test_stdlib_only_CLI_allows_named_profile_not_arbitrary_hashes(self):
        script = ROOT / "deploy/cscc-ray/inspect_qwen_runtime_contract.py"
        code = (
            "import builtins,runpy,sys; old=builtins.__import__; "
            "blocked={'torch','vllm','ray','nixl'}; "
            "builtins.__import__=lambda name,*a,**k: "
            "(_ for _ in ()).throw(AssertionError(name)) "
            "if name.split('.')[0] in blocked else old(name,*a,**k); "
            "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        )
        args = [sys.executable, "-S", "-c", code, str(script), "--vllm-root", str(self.root),
                "--source-profile", source.PATCHED_PROFILE]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["matched_source_profile"], source.PATCHED_PROFILE)
        self.assertTrue(all(v is None for v in report["versions"].values()))
        result = subprocess.run(args[:-1] + ["arbitrary"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
