"""Clock-origin-independent durations; no automatic renewal or resource release.

Only an owner compares its own absolute monotonic timestamps. Durations on the
wire never authorize release: native source ownership/receipt checks still do.
This dependency-free module is also shipped byte-for-byte in the Ray canary.
"""

import math

LEASE_PROTOCOL = "source_owned_duration_v2"
MAX_LEASE_S = 30.0


class LeaseError(ValueError):
    pass


def finite_seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise LeaseError("finite_numeric_local_time_required")
    return float(value)


def lease_duration(value):
    value = finite_seconds(value)
    if not 0 < value <= MAX_LEASE_S:
        raise LeaseError("lease_duration_outside_positive_bounded_grace")
    return value


def descriptor_duration(descriptor):
    if (not isinstance(descriptor, dict) or descriptor.get("lease_protocol") != LEASE_PROTOCOL
            or "deadline_monotonic_s" in descriptor):
        raise LeaseError("duration_protocol_required_no_foreign_absolute_deadline")
    return lease_duration(descriptor.get("lease_duration_s"))


def local_deadline(started_at, duration, *, hard_deadline=None):
    deadline = finite_seconds(started_at) + lease_duration(duration)
    if hard_deadline is not None:
        deadline = min(deadline, finite_seconds(hard_deadline))
    return deadline


def expired(deadline, now):
    return finite_seconds(now) >= finite_seconds(deadline)


def require_duration_bindings(bindings):
    for binding in bindings:
        protocols = binding.get("native_lease_protocols")
        if not protocols or any(protocol != LEASE_PROTOCOL for protocol in protocols):
            raise LeaseError("all_native_cores_must_advertise_duration_protocol")
