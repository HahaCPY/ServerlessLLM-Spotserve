# CSCC Ray 正式 F1/F2（三次配對重複）

> 2026-11-11：正在修正 resident model-context 重用。正式入口目前會以
> `FORMAL_RUNTIME_BLOCKED` 停止，不會先預留 GPU。新的 inventory／交易契約
> 尚未接通 GPU 權重與 KV 交接；請先看
> [實作狀態](../../docs/model-context-implementation-status.md)，不要依下列舊指令重跑正式實驗。

> 2026-11-09：使用者指定 F1／F2 分開跑，請改用
> [分批執行說明](SPLIT_F1_F2.md) 的 `--experiment f1`／`f2`，每批獨立目錄、
> 各 12 次正式 runs，F2 在自己的時段重測共同對照。以下保留的是舊版合併
> 18-run 模式，不是目前建議的兩批提交方式。新功能尚未進行 GPU 整合測試；
> EP4 初始化診斷與 recovery gates 仍須先通過。

## 固定設計

- Model：`/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat`
- GPU pool：8 個 Ray GPU workers；每個 worker 1 張 RTX 5090
- 初始服務：2 個 DP2/EP2 instances（共 4 張 active GPU，保留 migration headroom）
- Workload：24 個不同 prompt；每個 8192 input tokens、最多 2048 output tokens
- Preemption target：request 約生成 512 tokens；grace period 30 秒
- Logical capacity：`8 → 7 → 8 → 6 → 7 → 8`
- Trace timing：570 秒單 GPU notice、690 秒恢復；1170 秒雙 GPU notice、1260/1320 秒逐步恢復
- 正式 configuration：每組 3 次配對重複
- Deduplicated single-pass 在每個 repetition 實際執行 6 個 unique cells；F1/F2 共用的
  off/off 與 on/on 不重跑。每輪六組以固定 seed 一起隨機排序，避免 F2-only
  configurations 永遠最後執行；總計 `6 × 3 = 18` 次 formal GPU runs

F1：

1. `rerouting`
2. `reparallelization`
3. `original_spotserve`（MoE-aware reconfiguration 與 migration 都關閉）
4. `moe_spotserve`（兩者都開啟）

F2 是同一 protocol 下的 2×2 ablation：

| Configuration | MoE-aware Reparallelization | MoE-aware Migration |
| --- | --- | --- |
| Original SpotServe | off | off |
| Reparallelization only | on | off |
| Migration only | off | on |
| Full MoE-SpotServe | on | on |

F2 的 off/off 與 on/on 和 F1 的第 3、4 組完全相同，因此在每個 repetition 直接引用同一列
結果；三輪合計是 18 次唯一 formal GPU runs，而分析表仍有每輪 F1 四格與 F2 四格。報告以
p95 latency 為主要 F2 指標，同時輸出平均值 ± sample standard deviation、mean latency、
throughput、formal wall-clock、KV restore、physical expert movement、runtime A2A counters、
planner 與 EP readback 證據。

## 從 WSL 提交

依目前 P26000110 設定從頭操作，請使用
[完整重新提交步驟](RESTART_FORMAL_F1_F2.md)，包含 queue、憑證、遠端 actor 驗證與新的結果目錄。

此 protocol 使用 CSCC 的 gang session。`X-CSCC-Gang` 只在建立 Ray session 時讀取；若
Ray 分頁仍有舊 session，確認沒有需要保留的工作後，再按「結束工作階段」，等它完全消失後
再提交。8-GPU quota、足夠的 session 執行時間與 SpotServe image 必須都已核准。目前此
專案 Ray 頁面列出的是 `rtx-5090-preemptible-queue`；要使用不可搶佔 queue，需另外確認
plan 實際允許的完整名稱，不能直接從 plan 描述推測。正式 Job
會依序執行 `smoke → profile → core-probe → formal → report`；任一 correctness/evidence
gate 失敗就停止，不會用不完整資料繼續填滿矩陣。

先確認 Ray client 版本是平台要求的 2.58.0，再建立 8-GPU Ray session headers（會要求輸入
API token）：

```bash
ray --version
cscc-ray-login
cscc-ray-use 8
```

保留既有 token、queue 與 image，加入 gang header：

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

不要印出 Authorization token；只檢查 address 與非敏感欄位：

```bash
test -n "$RAY_ADDRESS" && printf 'RAY_ADDRESS: configured\n'

python3 - <<'PY'
import json
import os

headers = json.loads(os.environ["RAY_JOB_HEADERS"])
for key in ("X-CSCC-GPUs", "X-CSCC-Queue", "X-CSCC-Image", "X-CSCC-Gang"):
    print(f"{key}: {headers.get(key)}")
PY
```

確認 `cscc-ray-use 8` 顯示的 image 是：

```text
192.168.110.1:30003/p26000110/spotserve-moe-ray:2.58.0-vllm0.11.2-roce
```

使用新的 submission ID 與新的結果目錄提交正式 Job。程式碼、模型和結果都已位於平台的
persistent storage，因此這裡不使用 `--working-dir` 上傳整個 repository：

```bash
export CSCC_SUBMISSION_ID="formal-f1-f2-20261103-01"

ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_SUBMISSION_ID" \
  --no-wait \
  --runtime-env-json '{"env_vars":{"N_GPUS":"8","WAIT_SECONDS":"3600","SLLM_ALLOW_RAY_NODE_ID_WORKERS":"1","SLLM_DIRECT_VLLM_NO_STORE":"1","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' \
  -- \
  bash -lc 'cd /home/ps2026004/ServerlessLLM-Spotserve && python -u deploy/cscc-ray/run_formal_f1_f2.py --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat --repeats 3 --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01'
```

`X-CSCC-Gang: true` 讓平台在 8 張 GPU 尚未同時可用時一張都不啟動；8 張到齊後，程式內
的 8-bundle `STRICT_SPREAD` placement group 會再確認八個不同 Ray worker nodes。
`WAIT_SECONDS=3600` 是 Job 已開始後的第二層防呆；平台 gang queue 才是等待八張 GPU
all-or-none 啟動的主要機制。平台的 project、queue 與 session 上限仍然有效；若 Ray 頁面
顯示的結束時間不足以完成全部 18 次 formal runs，請不要提交這個 one-job protocol。

`SLLM_ALLOW_RAY_NODE_ID_WORKERS` 和 `SLLM_DIRECT_VLLM_NO_STORE` 必須放在 Ray Job 的
`runtime_env.env_vars`。wrapper 給本機 subprocess 的環境不會自動成為遠端 scheduler、
store manager 與 backend actors 的 runtime environment。缺少前者時，即使 Ray worker
仍是 Alive，scheduler 仍可能發現不到任何 workers，並報
`distributed_target_node_not_found:<NodeID>`。可重用的設定位於
[`formal-runtime-env.json`](formal-runtime-env.json)。

此外，`PYTHONPATH` 必須在同一份 job runtime env 指向共享 checkout，確保遠端 actors
使用與實驗 scripts 相同版本的 `sllm` source。若 `utils_file` 指向 image 的
`site-packages/sllm/utils.py` 且 `managed_fallback_available=false`，表示即使開關為 `1`，
actor 仍使用不支援 Managed Ray fallback 的舊程式。這時先驗證共享 checkout 的
`sllm/utils.py` 支援 fallback，再用新的 runtime env 驗證來源路徑；若共享 source 也舊，
需同步相容版本的 source，不能只靠設定開關或放寬節點比對。

若遇到此錯誤，先查 target node 是否仍 Alive，再確認 scheduler actor 的 runtime env。
修正後先用零 GPU 的遠端 task 呼叫 `sllm.utils.get_worker_nodes()`，確認能發現當前全部八個
GPU workers，再啟動正式矩陣。不要只在 WSL `export` 開關，也不要直接重用失敗 output
目錄或替換 frozen trace 的 Node IDs。

`--no-wait` 會在平台接受工作後回到 shell，所以不需要 `nohup`、背景 PID 或 `kill` 本機
submit process。第一次建立 session 若回 `503`，先用同一個 submission ID 查狀態；只有在
平台確認找不到該 Job 時，才依 `Retry-After` 重送同一個 submit 命令，避免重複實驗。

查看與控制 Job：

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
ray job stop --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
```

這是一個長時間工作。若 WSL log WebSocket 中斷，先執行 `ray job status`；WebSocket close
1006 不代表遠端 Job 已停止。只有狀態明確為 `FAILED` 或 wrapper 顯示 `blocked` 時，才依
第一個失敗 stage 的 log 和 artifacts 做最小診斷。

## 結果

平台 shared storage 上的主要檔案：

```text
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/results.md
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/experiment_results.md
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/state.json
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/cscc-wrapper-state.json
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/run-ledger.json
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/{smoke,profile,core-probe,formal,report}-driver.log
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01/serverlessllm.log
```

成功條件是 `state.json` 與 `cscc-wrapper-state.json` 都為 `passed`，F1 四列與 F2 四列的
`Valid n` 都是 3。F2 每輪兩列會標記為由同輪 F1 reuse，這不是額外樣本，也不應重複計數。

## 解讀限制

- 每組有 3 次配對重複；回報平均值與 sample standard deviation。樣本數仍小，信賴區間與
  顯著性檢定只作輔助，不取代 effect size、逐輪 paired deltas 與機制證據。
- 這是 logical trace：Ray workers 在 Job 期間仍被保留，只是 scheduler 在指定時間把 GPU
  標成 preempting/dead/ready；不能宣稱 K8s 實際刪除了 worker Pod。
- 第一輪 recovery 與第二輪雙 GPU churn 已分開，避免第二個 notice 在第一輪 grace deadline
  後僅 30 秒便發生。
- Cross-worker KV restore 使用已通過 canary 的 experimental NIXL direct API opt-in；正式
  stateful 組仍要求 raw-response restored blocks、native completion receipt、零 fallback，
  並確認 source 只在 receipt 後且 grace deadline 前釋放；失敗就中止而不降級。此 receipt
  是完成 request 的證據，不是 early connector transfer ACK。
- distinct Ray Node ID 證明是不同 worker pods，不等於已證明在不同 physical hosts。
- 若某組 fail-closed，先用該組 log 找出第一個 evidence gate；不要直接重跑整個矩陣。
