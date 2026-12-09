"""Conservative clock-domain guard for the existing absolute-monotonic ABI.

This does not fix cross-host deadlines. Until that protocol is revised, the
remote pilot must reject incomparable source/target/controller clocks BEFORE
freezing any source. A shared wall clock or hostname is not sufficient proof.
"""

from pathlib import Path

from sllm.spot.model_context import ModelContextError


def clock_domain():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        offsets = Path("/proc/self/timens_offsets").read_text().split()
    except OSError as exc:
        raise ModelContextError("resident_clock_domain_unavailable_no_remote_handoff") from exc
    if not boot or len(offsets) != 6 or offsets[0] != "monotonic" or offsets[3] != "boottime":
        raise ModelContextError("resident_clock_domain_invalid")
    return {"linux_boot_id": boot, "monotonic_offset_s_ns": offsets[1:3]}


def require_same_clock_domains(controller, bindings):
    for binding in bindings:
        domains = binding.get("native_clock_domains")
        if not domains or any(domain != controller for domain in domains):
            raise ModelContextError("resident_cross_host_monotonic_deadline_protocol_not_supported")
