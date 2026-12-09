"""Run directly with unittest; no pytest, Ray, CUDA or vLLM import required."""

import ast
import importlib.util
import os
from pathlib import Path
import unittest
import uuid


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "dp_names_check", ROOT / "deploy/cscc-ray/check_dp_placement_names.py"
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)
PATCH_PATH = ROOT / "sllm_store/vllm_patch/runtime_ray_dp_unique_names.patch"


def name_expressions():
    return [
        ast.parse(line[1:].strip()[len("name="):].rstrip(","), mode="eval")
        for line in PATCH_PATH.read_text().splitlines()
        if line.startswith("+") and line[1:].strip().startswith("name=")
    ]


class PlacementNameTests(unittest.TestCase):
    def test_old_rank_name_reproduces_collision(self):
        registry = CHECK.RayRegistry()
        registry.create(name="dp_rank_0", strategy="PACK", bundles=[])
        with self.assertRaisesRegex(ValueError, "already exists: dp_rank_0"):
            registry.create(name="dp_rank_0", strategy="PACK", bundles=[])

    def test_two_initial_ep2_engines_have_distinct_names(self):
        initial, _ = name_expressions()
        registry = CHECK.RayRegistry()
        for _ in range(2):
            groups = []
            for _ in range(2):
                name = eval(compile(initial, "<initial-name>", "eval"), {
                    "uuid": uuid, "placement_groups": groups,
                })
                groups.append(registry.create(name=name, strategy="PACK", bundles=[]))
        self.assertEqual(len(registry.groups), 4)

    def test_elastic_rank_reuse_and_other_engine_are_isolated(self):
        _, elastic = name_expressions()
        registry = CHECK.RayRegistry()

        def add():
            name = eval(compile(elastic, "<elastic-name>", "eval"), {
                "uuid": uuid, "rank": 2,
            })
            return registry.create(name=name, strategy="PACK", bundles=[])

        a, b = add(), add()
        registry.remove(a)
        retry = add()
        self.assertNotEqual(a.name, retry.name)
        self.assertEqual(set(registry.groups), {b.name, retry.name})

    def test_patch_and_cpu_check_are_part_of_image_build(self):
        for filename in ("patch.sh", "check_patch.sh"):
            body = (PATCH_PATH.parent / filename).read_text()
            self.assertIn('"$SCRIPT_DIR/runtime_ray_dp_unique_names.patch"', body)
            self.assertIn("uuid.uuid4().hex", body)
        dockerfile = (ROOT / "deploy/cscc-ray/Dockerfile").read_text()
        self.assertIn("python /app/deploy/cscc-ray/check_dp_placement_names.py &&", dockerfile)
        packaging = (ROOT / "scripts/package_cscc_ray_image.py").read_text()
        self.assertIn('"deploy/cscc-ray/check_dp_placement_names.py"', packaging)
        verification = (ROOT / "deploy/cscc-ray/verify_image.py").read_text()
        self.assertIn('name=f"dp_rank_{len(placement_groups)}_{uuid.uuid4().hex}"', verification)
        self.assertIn('name=f"dp_rank_{rank}_{uuid.uuid4().hex}"', verification)

    def test_incremental_build_preserves_r6_environment(self):
        body = (ROOT / "deploy/cscc-ray/Dockerfile.dp-names-fix").read_text()
        self.assertIn("2.58.0-vllm0.11.2-roce-r6", body)
        self.assertIn("patch --batch --fuzz=0 --dry-run", body)
        self.assertIn("python /app/deploy/cscc-ray/check_dp_placement_names.py", body)
        self.assertNotIn("pip install", body)
        self.assertTrue(body.rstrip().endswith("USER ray\nWORKDIR /app"))

    @unittest.skipUnless(os.getenv("SPOTSERVE_VLLM_TEST_UTILS_SOURCE"), "patched vLLM source not supplied")
    def test_real_patched_methods_with_mocked_ray(self):
        result = CHECK.check_source(Path(os.environ["SPOTSERVE_VLLM_TEST_UTILS_SOURCE"]).read_text())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["unique_dp_group_names"], 9)

    @unittest.skipUnless(os.getenv("SPOTSERVE_VLLM_TEST_UTILS_SOURCE"), "patched vLLM source not supplied")
    def test_missing_uuid_import_is_not_masked_by_harness(self):
        source = Path(os.environ["SPOTSERVE_VLLM_TEST_UTILS_SOURCE"]).read_text()
        with self.assertRaisesRegex(NameError, "uuid"):
            CHECK.check_source(source.replace("\nimport uuid\n", "\n"))

    @unittest.skipUnless(os.getenv("SPOTSERVE_VLLM_R6_UTILS_SOURCE"), "r6 vLLM source not supplied")
    def test_real_r6_methods_fail_on_second_engine(self):
        with self.assertRaisesRegex(ValueError, "already exists: dp_rank_0"):
            CHECK.check_source(Path(os.environ["SPOTSERVE_VLLM_R6_UTILS_SOURCE"]).read_text())


if __name__ == "__main__":
    unittest.main()
