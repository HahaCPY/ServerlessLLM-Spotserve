#!/usr/bin/env python3
"""WSL-only hidden-token configuration and one bounded public-Ray preflight."""

import argparse
import getpass
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import warnings

ADDRESS = "https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
IMAGE = ("192.168.110.1:30003/p26000110/"
         "spotserve-moe-ray:2.58.0-vllm0.11.2-roce-r8-dp-names")


def make_headers(token):
    token = token.strip()
    if token.startswith("Bearer "):
        token = token[7:].strip()
    if not token.startswith("cscc_") or any(c.isspace() for c in token):
        raise ValueError("invalid API token format")
    return {"Authorization": "Bearer " + token, "X-CSCC-GPUs": "4",
            "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Gang": "true",
            "X-CSCC-Image": IMAGE}


def check():
    import requests

    if version("ray") != "2.58.0":
        raise ValueError("local Ray must be 2.58.0")
    if os.environ.get("RAY_ADDRESS", "").rstrip("/") != ADDRESS:
        raise ValueError("unexpected RAY_ADDRESS")
    ca = os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca or not Path(ca).is_file() or os.environ.get("SSL_CERT_FILE") != ca:
        raise ValueError("both CA environment variables must point to the same existing file")
    headers = json.loads(os.environ["RAY_JOB_HEADERS"])
    if headers != make_headers(headers.get("Authorization", "")):
        raise ValueError("headers do not match the four-GPU r8 protocol")
    print("CLIENT_CONFIG_CHECK: PASSED", flush=True)
    print("PUBLIC_API_CHECK: one attempt, initial session creation may take up to 150s", flush=True)
    for path, wait in (("/api/version", 150), ("/api/jobs/", 30)):
        response = requests.get(ADDRESS + path, headers=headers,
                                timeout=(5, wait), allow_redirects=False)
        print("HTTP:", path, response.status_code, flush=True)
        if response.status_code != 200:
            raise ValueError("public API rejected the request; no retry")
        data = response.json()
        if path == "/api/version":
            if data.get("ray_version") != "2.58.0":
                raise ValueError("unexpected remote Ray version")
            print("SESSION:", data.get("session_name"), flush=True)
        else:
            active = [{"submission_id": row.get("submission_id"), "status": row.get("status")}
                      for row in data if row.get("status") in ("PENDING", "RUNNING")]
            print("ACTIVE_JOBS:", json.dumps(active), flush=True)
            if active:
                raise ValueError("other active jobs exist; do not submit concurrently")
    print("WSL_PREFLIGHT: PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--headers", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        if args.headers:
            warnings.simplefilter("error", getpass.GetPassWarning)
            token = getpass.getpass("Same CSCC API Token (hidden): ")
            # stdout is captured into RAY_JOB_HEADERS, never printed by instructions.
            print(json.dumps(make_headers(token), separators=(",", ":")))
        else:
            check()
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print("STOP:", type(exc).__name__, file=sys.stderr)
        print("No automatic retry; do not paste tokens or full headers.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
