# 下一個 Ray 實驗：完整 Qwen EP2 → fresh EP4 peer-load + 推論

## 本輪交付與範圍

已將之前的完整模型 peer loader 接成獨立可提交 Runner；不再提交選定 Expert／detached
kernel 的獨立重測。**尚未提交此實驗，沒有新 GPU、Session 或 HTTP 使用紀錄。**
之前已實測成功的兩卡 r5 維持原有範圍，不能用來證明本輪的完整 EP4 路徑已通過。

實驗同時需要 Source EP2 兩卡 + fresh Target EP4 四卡，即至少六卡。
新建此規模的 Session／執行整合測試仍需使用者確認；不能沿用原兩卡工具提交。
若六卡 Gang 不受 CSCC 支援，須先確認平台限制，再決定是否核准八卡 Session 使用六卡；
不得自行用 422 作為自動升級資源或重送理由。

## 已完成的程式

| 檔案 | 主要接線 |
|---|---|
| `deploy/cscc-ray/run_qwen_ep2_ep4_peer_experiment.py` | 六卡 reservation/探查 → 原生 EP2 Source → 原生 EP4 peer loader → 推論 → receiver-first Cleanup；Worker 等待無預設上限、PG 600 秒 |
| `deploy/cscc-ray/qwen_peer_experiment.py` | 單次控制順序、錯誤立即停止、stage/request CSV、固定 prefix 數值門檻 |
| `deploy/cscc-ray/qwen_peer_experiment_worker.py` | named RPC、實際 native rank identity、warmup 後實際 model 內容/allocations 與 WeightReceipt 比對、BF16 CPU export guard |
| `deploy/cscc-ray/qwen_peer_experiment_install.py` | 每個 Target worker 在原生 model load 前顯式註冊 peer loader |
| `deploy/cscc-ray/qwen_peer_experiment_gate.py` | 新封包身分與檔案 SHA；沿用 r5 21-module startup closure、六個模型/kernel source pins、隔離 CPU Coordinator constructor |
| `sllm/vllm_qwen_peer_loader.py` | 新增可選的 pre-READ / post-load receiver ownership journal；原生遷移核心與原有 opt-in 介面不變 |
| `scripts/package_qwen_peer_experiment.py` | deterministic archive、完整 sllm import closure 與 API 檢查、匯出獨立 WSL 工具 |
| `scripts/submit_qwen_peer_experiment.py` | 預設零 HTTP；顯式提交旗標、HTTPS/CA/Headers/SHA、Session/Head/衝突檢查、HTTP 前防重紀錄、唯一一次 CLI submit |
| `tests/spotserve_test/test_qwen_peer_experiment.py`、`test_qwen_peer_submit.py` | CPU 控制順序、等待、數值、清理、封包與單次提交測試 |

本輪沒有修改正式 Serving、F1/F2 入口或 `formal_ready`。
先前未完成的 KV／router helper 不被此 Runner 啟用，不假設 Image 已有未確認的新增 Core hooks。
此實驗使用原生 model-loader / named collective_rpc 入口；任何 Image source gate 不符合即在
昂貴 model load 之前停止，不在現有 Pod 上套 patch。

## 可產生的真正實測數據（待 GPU 執行）

- `stages.csv`：註冊／Source 冷載入／Source 完整 publication／Target peer load／各組推論／稽核／Cleanup 的 wall duration。
- `requests.csv`：兩個 prefix × 兩次 × EP2/EP4，共八個 next-token capture 的 token 與耗時。
- `source/inference.json`、`target/inference.json` 及逐 capture JSON：每個完整 vocab logits。
- `inference-comparisons.json`：repeat/cross-EP 六個比較的 max/mean/RMS 差異、top1 margin、chosen token。
- `source-manifests.json`、`target-peer-receipts.json`：完整模型 routed/nonrouted 權重收據、logical/unique peer bytes、零 Target checkpoint fallback。
- `source-preservation.json`、逐 rank ownership journal、state 的 cleanup_evidence：Source pins、六個 native GPU Actor DEAD、原生 PG removal。
- 原有 nodes/autoscaler/PG 的每十秒持久化診斷與失敗階段。

Source 額外產生一次 16-token 歷史，耗時單獨記錄，Target 重用相同 token prefix。
不把不等長的整體 frontend duration 相除當作 speedup。
capture timing 含 full-vocab CPU export，stage timing 含 digest、控制、warmup；均不是純 NIXL
頻寬、streaming TTFT、正式服務 downtime 或歷史 KV 恢復時間。

數值回歸條件在實測前固定：完整有限 logits、正確 greedy argmax、相同 chosen token、
逐元素 `abs(EP2-EP4) <= .002 + .02*abs(EP2)`，失敗不調寬重跑。
這是回歸門檻，並非獨立參考模型正確性。

## 本輪實際測試

```text
env CUDA_VISIBLE_DEVICES= \
 PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest \
 test_qwen_peer_submit test_qwen_peer_experiment test_qwen_peer_load \
 test_qwen_ep4_handoff test_qwen4_source test_qwen4_target \
 test_qwen_ep2_baseline test_qwen_ep2_bf16_export

Ran 149 tests in 3.712s
OK (skipped=3)
```

**146 passed、0 failed、3 skipped**。三項是既有 pinned Image patch fixture 測試，
不是 GPU 通過。測試的 Fake Ray／HTTP／CLI 不會送出真實請求。

另已從最終封包解壓目錄，以系統 `python3 -S -B`（不載入 site-packages）執行 dry-run、
完整 payload SHA、Python 3.11 AST 檢查，確認未 import/初始化 torch、Ray、vLLM、NIXL。
`git diff --check` 通過。封包 48 members，SHA 對應 repo 原始碼，不包含模型 checkpoint。

## 封包

Archive：`/work/containers/s112060021/qwen-full-peer-ep2-ep4-inference-20261201-r1.tar.gz`

```text
0c6593bd19814db798d054b0d1fc5d87b3902ef505ecfd3303a1c9e21e85e560
```

WSL 工具：`/work/containers/s112060021/submit-qwen-full-peer-inference-20261201-r1.py`

```text
edfab8e0990e8cb376561a089c2782b92371fbb399b1e4dd9003a59de047677e
```

原 r5 archive SHA `e0f3c4274fc27c63048794ab1fa52c73a7323718ef0fa2fce5555af020cf8974`
及其提交工具 SHA `d722aac64ce77f12af3a4a86774064cf95ccb0ba7574d0f2a2248702006fef2b`
均再次確認未改變。

## 下一步與尚未證實的部分

1. 先確認使用者同意一次至少六卡整合，確認 CSCC 支援配額／Gang、Image 與持久化目錄。
2. WSL 僅執行新版工具的預設本機檢查；確認後才加顯式提交旗標，準備 Session 並提交一次。
3. 依序讀 Worker → Source load → Target receipts → EP4 推論／數值 → Cleanup。
   若失敗，以 state、CSV、log、逐 Actor journal 定位，不盲目重跑。
4. 若網頁 Session 已消失，停止 Jobs CLI 查詢／自動輪詢，不靠 `/api/version` 查舊 Job
   而意外建立新 Session。記錄取自個人持久化 results。

未證實：此完整模型 Native NIXL 路徑、四 Target warmup、EP4 推論、六個 GPU Actor 清理、
六卡 Gang 是否可用；CPU 測試不能保證上述實際環境成功。

即使此實驗成功，仍不宣稱 live EP2→EP4 serving transition。尚缺 KV 接續、batch/HTTP
結果歸屬、router epoch/commit、Source retirement 與失敗 rollback 的同一次實際整合；
正式 F1/F2 workload/控制組/重複次數也未執行。
`active_model_rebound=false`、`gpu_transition_verified=false`、`formal_ready=false` 保持原狀。
Cross-host 缺可信 Physical Host Mapping 仍 blocked，不以 Ray Node/GPU UUID 代替。
