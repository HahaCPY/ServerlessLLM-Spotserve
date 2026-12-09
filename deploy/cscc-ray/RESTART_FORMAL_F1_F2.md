# CSCC F1/F2：從 WSL 重新提交的完整步驟

本流程使用已同步到 CSCC 的新版實驗程式。無須再次解壓更新包。需要在 CSCC Workspace
確認程式時使用 `python3`；提交後的 Ray image 已確認可使用 `python`。

Job runtime env 同時傳遞 `SLLM_ALLOW_RAY_NODE_ID_WORKERS=1` 和
`SLLM_DIRECT_VLLM_NO_STORE=1`，修正遠端 scheduler 沒有收到 Managed Ray 設定的問題。
同一份 runtime env 的 `PYTHONPATH` 指向共享 checkout，避免 actors 載入 image 中較舊的
`sllm`。共享 checkout 本身也必須具有 Managed Ray fallback；原五檔更新包不包含此 source。

## 0. 開始前

連上 CSCC VPN。若要建立全新的 gang session，先在平台 P26000110 → Ray 確認舊工作已
失敗或不再需要，然後選 End session。這會停止該 session 的所有工作，但保留 `/home`
中的模型與結果。仍有需要保留的工作時，不要結束該 session。

目前該專案 Ray 頁面列出的 queue 是 `rtx-5090-preemptible-queue`。這是可搶佔 queue，
gang 不保證執行期間不會被平台回收；若真的發生回收，不能直接把該次當作原定固定
logical trace 的有效結果。若平台稍後提供 non-preemptible queue，需改成實際允許的
完整名稱，並在新 session 生效。

## 1. Windows PowerShell：進入 WSL

```bash
wsl
```

## 2. WSL：啟動既有 client 與登入

下列步驟都在同一個 WSL terminal 執行。

```bash
source /home/nose/.venvs/cscc-ray-client/bin/activate

ray --version
cscc-ray-login
cscc-ray-use 8

export RAY_ADDRESS="https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
```

Ray client 預期為 2.58.0。保留 helper 設好的 token、image 和 GPU model，只覆寫已確認的
queue、GPU 數與 gang：

```bash
export RAY_JOB_HEADERS="$(
python3 - <<'PY'
import json
import os

headers = json.loads(os.environ["RAY_JOB_HEADERS"])
headers["X-CSCC-Queue"] = "rtx-5090-preemptible-queue"
headers["X-CSCC-GPUs"] = "8"
headers["X-CSCC-Gang"] = "true"
print(json.dumps(headers, separators=(",", ":")))
PY
)"
```

之後不要再呼叫 `cscc-ray-use 8`，以免重新覆蓋 queue。

## 3. WSL：確認憑證與非敏感設定

若 helper 已設定其中一個憑證變數，讓另一個沿用；兩個都沒有時輸入本機 PEM 的實際
完整路徑，例如 Windows Downloads 在 WSL 中的 `/mnt/c/Users/USER/Downloads/...`：

```bash
if [ -n "${REQUESTS_CA_BUNDLE:-}" ]; then
  export SSL_CERT_FILE="${SSL_CERT_FILE:-$REQUESTS_CA_BUNDLE}"
elif [ -n "${SSL_CERT_FILE:-}" ]; then
  export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
else
  read -r -p "CSCC root CA PEM 在 WSL 的完整路徑: " CSCC_CA_CERT_PATH
  export REQUESTS_CA_BUNDLE="$CSCC_CA_CERT_PATH"
  export SSL_CERT_FILE="$CSCC_CA_CERT_PATH"
fi

python3 - <<'PY'
import json
import os
from pathlib import Path
import ray

assert ray.__version__ == "2.58.0", "請使用 Ray client 2.58.0"
headers = json.loads(os.environ["RAY_JOB_HEADERS"])
assert headers.get("Authorization", "").startswith("Bearer "), "缺少 API token"
assert headers.get("X-CSCC-Image"), "缺少 SpotServe image，先檢查 cscc-ray-use 設定"
assert headers.get("X-CSCC-Queue") == "rtx-5090-preemptible-queue"
assert headers.get("X-CSCC-GPUs") == "8"
assert headers.get("X-CSCC-Gang") == "true"
for key in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
    assert Path(os.environ[key]).is_file(), key + " 的憑證檔不存在"
print("RAY_ADDRESS:", os.environ["RAY_ADDRESS"])
for key in ("X-CSCC-Queue", "X-CSCC-GPUs", "X-CSCC-Gang", "X-CSCC-Image"):
    print(key + ":", headers.get(key))
print("CLIENT_CONFIG_PASSED")
PY
```

只在顯示 `CLIENT_CONFIG_PASSED` 後繼續。

## 4. WSL：設定完整 runtime env 與本次識別

```bash
export CSCC_FORMAL_RUNTIME_ENV_JSON='{
  "env_vars": {
    "N_GPUS": "8",
    "WAIT_SECONDS": "3600",
    "SLLM_ALLOW_RAY_NODE_ID_WORKERS": "1",
    "SLLM_DIRECT_VLLM_NO_STORE": "1",
    "PYTHONPATH": "/home/ps2026004/ServerlessLLM-Spotserve"
  }
}'

export CSCC_RUN_TAG="$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)"
export CSCC_VERIFY_ID="verify-managed-env-${CSCC_RUN_TAG}"
export CSCC_SUBMISSION_ID="formal-f1-f2-${CSCC_RUN_TAG}"
export CSCC_OUTPUT_DIR="/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_${CSCC_RUN_TAG}/formal_f1_f2_r3"

printf 'Verify Job: %s\nFormal Job: %s\nResults: %s\n' \
  "$CSCC_VERIFY_ID" "$CSCC_SUBMISSION_ID" "$CSCC_OUTPUT_DIR"
```

保存輸出的 Formal Job 與 Results。查看同一次提交時沿用原本的變數；只有要建立全新的
實驗時才重新產生 `CSCC_RUN_TAG`。

## 5. WSL：零 GPU 的遠端 actor 驗證

不讀模型，不計算 checkpoint checksum，也不啟動 inference。驗證 actor 環境與當時的
worker discovery：

```bash
ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_VERIFY_ID" \
  --runtime-env-json "$CSCC_FORMAL_RUNTIME_ENV_JSON" \
  -- \
  python -u -c '
import json
import ray

ray.init(address="auto", namespace="managed-env-check")

@ray.remote(num_cpus=0, num_gpus=0)
class EnvironmentCheck:
    def check(self):
        import os
        from pathlib import Path
        import sllm.utils as utils

        flags = {
            key: os.getenv(key)
            for key in (
                "SLLM_ALLOW_RAY_NODE_ID_WORKERS",
                "SLLM_DIRECT_VLLM_NO_STORE",
            )
        }
        expected_source = Path("/home/ps2026004/ServerlessLLM-Spotserve/sllm/utils.py").resolve()
        actual_source = Path(utils.__file__).resolve()
        fallback_available = hasattr(utils, "_managed_ray_fallback_enabled")
        before = {
            node["NodeID"] for node in ray.nodes()
            if node.get("Alive")
            and node.get("Resources", {}).get("GPU", 0) > 0
        }
        workers = utils.get_worker_nodes()
        after = {
            node["NodeID"] for node in ray.nodes()
            if node.get("Alive")
            and node.get("Resources", {}).get("GPU", 0) > 0
        }
        discovered = {
            row.get("ray_node_id") for row in workers.values()
        }
        if not all(value == "1" for value in flags.values()):
            status = "flags_missing"
        elif actual_source != expected_source:
            status = "wrong_source"
        elif not fallback_available:
            status = "source_outdated"
        elif before != after:
            status = "nodes_changed"
        elif discovered != after:
            status = "discovery_mismatch"
        else:
            status = "passed"
        return {
            "env_check": status,
            "flags": flags,
            "utils_file": utils.__file__,
            "managed_fallback_available": fallback_available,
            "ray_node_ids_before": sorted(before),
            "ray_node_ids_after": sorted(after),
            "workers": workers,
            "live_gpu_workers": len(after),
            "discovered_workers": len(workers),
        }

actor = EnvironmentCheck.remote()
try:
    print(json.dumps(ray.get(actor.check.remote(), timeout=30), indent=2))
finally:
    ray.kill(actor, no_restart=True)
'
```

必須顯示 `env_check: passed`，兩個開關均為 `1`，`utils_file` 必須來自共享 checkout，且
`managed_fallback_available=true`。`wrong_source` 表示仍載入 image 的套件，
`source_outdated` 表示共享 checkout 也欠缺 fallback，需先同步 source。比對的是 worker metadata 中的
`ray_node_id`，不能把自訂 worker key 直接當成 Ray Node ID；查詢前後的 Ray 清單也必須
一致。`nodes_changed` 表示查詢期間節點有變動，`discovery_mismatch` 表示穩定清單下仍有
發現差異；這兩種情況都先保留完整輸出，不啟動正式實驗。若 live/discovered workers
兩者都是 0，只代表這次沒有驗證八個 worker 的 readiness；下一步的正式 wrapper
仍須等待全部八個 GPU bundles 到齊。任何驗證錯誤都先停止，不啟動正式矩陣。

## 6. WSL：提交正式 Job

使用共享目錄中的絕對 script 路徑，wrapper 會自行替 subprocess 設定 repository 工作目錄：

```bash
ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_SUBMISSION_ID" \
  --no-wait \
  --runtime-env-json "$CSCC_FORMAL_RUNTIME_ENV_JSON" \
  -- \
  python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_formal_f1_f2.py \
    --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
    --repeats 3 \
    --output-dir "$CSCC_OUTPUT_DIR"
```

`--no-wait` 在接受後返回，不需要 nohup 或本機背景 PID。若 submit 的接受狀態不明，先查
同一個 submission ID，避免另建第二份正式實驗。503 不等同已提交失敗；先查平台 session
與同一個 Job 的狀態，再依回應處理。

## 7. WSL：查看狀態與 log

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
```

預期依序為 GPU provisioning → smoke → profile → core-probe → formal → report。
有 18 次唯一 formal runs。模型 checksum 階段 GPU 0% 可能正常，但不能只靠 0% 判斷是否
有進度。若出現 blocked/FAILED，保留 stage logs、原結果目錄與第一個錯誤，不直接重跑。

## 8. 結果與停止

結果會放在步驟 4 印出的 `CSCC_OUTPUT_DIR`；在 CSCC Workspace 中可查看：

- `cscc-wrapper-state.json` 與 `state.json`：最終都需為 `passed`。
- `results.md` / `experiment_results.md`：F1/F2 各組的 Valid n 都需為 3。
- `run-ledger.json`：配對、重複與 F1/F2 reuse 證據。
- `smoke-driver.log`、`profile-driver.log`、`core-probe-driver.log`、`formal-driver.log`。

**只有確定要停止本次正式 Job 時**才執行下列指令；不要和提交命令整段一起執行：

```bash
ray job stop --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
```

工作結束後，可在 Ray 頁面 End session 釋放 session 資源。新 terminal 需重新登入、設定
headers/runtime env，並使用先前保存的 Job ID 查詢原工作；不要為了查詢原工作建立新 run tag。
