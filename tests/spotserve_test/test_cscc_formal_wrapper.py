import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest


def load_wrapper():
    root = Path(__file__).resolve().parents[2]
    path = root / "deploy" / "cscc-ray" / "run_formal_f1_f2.py"
    spec = importlib.util.spec_from_file_location("cscc_formal_wrapper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phase_commands_cover_the_gated_one_job_pipeline():
    wrapper = load_wrapper()
    args = argparse.Namespace(
        model="/models/qwen",
        force_smoke=False,
        force_profile=False,
        force_core_probe=False,
    )
    base = ["python", "driver.py", "--single-pass"]

    assert wrapper.command_for_phase(base, "smoke", args) == [
        *base,
        "--phase",
        "smoke",
        "--model-path",
        "/models/qwen",
    ]
    for phase in ("profile", "core-probe", "formal", "report"):
        assert wrapper.command_for_phase(base, phase, args) == [
            *base,
            "--phase",
            phase,
        ]


def test_only_explicit_force_flags_rerun_prior_diagnostic_stages():
    wrapper = load_wrapper()
    args = argparse.Namespace(
        model="/models/qwen",
        force_smoke=True,
        force_profile=True,
        force_core_probe=True,
    )

    assert wrapper.command_for_phase([], "smoke", args)[-1] == "--force-smoke"
    assert wrapper.command_for_phase([], "profile", args)[-1] == "--force-profile"
    assert wrapper.command_for_phase([], "core-probe", args)[-1] == "--force-core-probe"


def test_result_status_reuse_requires_valid_json_and_exact_status(tmp_path):
    wrapper = load_wrapper()
    evidence = tmp_path / "evidence.json"

    assert not wrapper.result_has_status(evidence, "passed")
    evidence.write_text("not-json", encoding="utf-8")
    assert not wrapper.result_has_status(evidence, "passed")
    evidence.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")
    assert not wrapper.result_has_status(evidence, "passed")
    evidence.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    assert wrapper.result_has_status(evidence, "passed")


def test_default_profile_policy_measures_this_job_and_cache_resume_is_explicit(tmp_path):
    wrapper = load_wrapper()
    base = ["wrapper", "--model", "/models/qwen", "--output-dir", str(tmp_path), "--repeats", "3"]
    with patch("sys.argv", base):
        assert wrapper.parse_args().profile_policy == "measure_this_job"
    with patch("sys.argv", base + ["--profile-policy", "matching_cache"]):
        assert wrapper.parse_args().profile_policy == "matching_cache"


def test_profile_collection_ids_are_new_per_invocation_and_recorded_in_runtime_config(tmp_path):
    wrapper = load_wrapper()
    args = argparse.Namespace(dry_run=False, profile_policy="measure_this_job",
        config=wrapper.DEFAULT_CONFIG, model="/models/qwen", port=8343, repeats=3, experiment_selection="f1")
    first = wrapper.prepare_profile_collection(args, tmp_path)
    second = wrapper.prepare_profile_collection(args, tmp_path)
    assert first["collection_id"] != second["collection_id"]
    args.profile_collection = first
    config = json.loads(wrapper.runtime_config(args, tmp_path).read_text())
    assert config["experiment"]["profile_collection"] == first
    assert config["experiment"]["selection"] == "f1"


def test_measure_this_job_rejects_previous_evidence_before_any_overwrite_or_GPU_use(tmp_path):
    wrapper = load_wrapper()
    previous = tmp_path / "cscc-wrapper-state.json"
    previous.write_text('{"status":"passed"}')
    before = previous.read_bytes()
    args = argparse.Namespace(dry_run=False, profile_policy="measure_this_job", output_dir=tmp_path)
    with patch.object(wrapper, "parse_args", return_value=args), patch(
        "sllm.spot.model_context.formal_model_context_readiness", return_value={"formal_ready": True}
    ), patch.object(wrapper, "runtime_config", side_effect=AssertionError("must not write")), patch.object(
        wrapper, "hold_eight_gpu_nodes", side_effect=AssertionError("must not use GPUs")
    ):
        with pytest.raises(RuntimeError, match="fresh output directory"):
            wrapper.main()
    assert previous.read_bytes() == before


def test_explicit_cache_policy_keeps_resume_available_without_faking_a_new_collection(tmp_path):
    wrapper = load_wrapper()
    (tmp_path / "old-profile.json").write_text("{}")
    args = argparse.Namespace(dry_run=False, profile_policy="matching_cache")
    assert wrapper.prepare_profile_collection(args, tmp_path) == {"policy": "matching_cache"}
