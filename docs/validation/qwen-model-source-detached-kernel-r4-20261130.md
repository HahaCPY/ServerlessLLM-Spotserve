# Model-source r4：獨立 Expert kernel 整合與 CPU 驗證

日期：2026-11-30（Asia/Taipei）。本輪沒有 CSCC HTTP、Session 建立、GPU Job、
本地 Ray Runtime、Image build 或 F1/F2 執行。沒有重跑已成功的 r3 GPU 實驗。

## A. 已有 GPU 證據與本輪範圍

| 能力 | 證據／狀態 | 限制 |
| --- | --- | --- |
| 真實 Qwen EP2 load、已載入 Expert layout | 使用者提供的 r3 GPU 結果已通過 | 不代表 EP2→EP4 切換 |
| Model-owned Expert0 → 獨立 CUDA Candidate | r3 三份 native UCX/NIXL receipts，17,301,504 bytes，獨立 checkpoint SHA 一致 | 只選 layer0 Expert0 三個 projection |
| Source 保留、Candidate discard、精確 Actor/PG cleanup | r3 已有真實 GPU 證據 | 本輪沒有重跑 |
| 收到的權重供低階原生 Expert kernel 計算 | r4 已接通；本輪只有 CPU／Mock 驗證 | 實際 CUDA、Triton/JIT、誤差尚未量測 |
| Runtime rebinding／完整 Qwen 推論／EP resize | 尚未驗證；相關 flags 仍為 false | 不能進入正式 F1/F2 |
| 跨實體主機 | blocked | 缺可信任 physical host mapping |

本輪不是修正已成功的 NIXL READ；新假設是：獨立接收 buffers 能否在不接管
active 模型、不改 process groups 的情況下供 pinned 低階 Expert kernel 使用。
Target 原有 Expert30–59 不擁有 Expert0；禁止直接覆寫 Target 原 slot0。

## B. 修改檔案與函式

| 檔案 | 主要函式／變更 |
| --- | --- |
| deploy/cscc-ray/qwen_loaded_tensor_rpc_r4.py | 獨立具版本 JSON RPC；加入 kernel_probe、kernel_discard；phase 先消耗再執行、不重試；run_kernel 檢查 CUDA／VRAM，保存逐 Worker kernel 狀態 |
| deploy/cscc-ray/qwen_loaded_tensor_protocol_r4.py | execute 在 dispatch 前持久化 kernel_may_be_active；validate_kernel_report 核對身分、receipts、原生來源、數值 cases、固定誤差門檻及完成狀態；拒收 NaN／非 JSON／過大回覆，避免污染最後保存 |
| deploy/cscc-ray/run_qwen_loaded_tensor_candidate_r4.py | 保留 r3 架構，改接 r4 RPC／協定；Head／Probe 提前 kernel source gate；READ 或 kernel 不明時都先精確 receiver-DEAD reconciliation |
| deploy/cscc-ray/qwen_loaded_import_gate_r4.py | 獨立 r4 package identity 與子程序入口；21 模組 startup contract 與既有門檻不變 |
| scripts/package_qwen_loaded_tensor_candidate_r4.py | 獨立、拒覆寫封裝；只用 AST 讀取 kernel policy，不匯入 canary／serving runtime |
| deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE_R4.md | 範圍、deadline、安全清理及實際 GPU 限制 |
| tests/spotserve_test/test_qwen_model_source_kernel_r4.py | CPU/FakeRay/FakeNIXL，完整 Runner、RPC、deadline、異常清理、source gates、獨立 CLI 與封裝測試 |

既有 qwen_candidate_kernel_probe.py／inspect_qwen_candidate_kernel.py 被收入新封包，
這一輪未改其內容。qwen_loaded_tensor_core.py、原 r3 Runner／RPC／協定、21 個
startup modules、NIXL 核心、Expert Placement、KV Recovery、正式 Serving／F1/F2
與 formal_ready 門檻皆未因本輪修改。工作樹原有 unrelated dirty changes 保留。

## C. 新流程與安全條件

1. Payload、既有 startup／loader gate、三個 kernel source SHA gate。
2. 兩個 Worker 等待（預設無固定上限，可明確設定 wait cap），PG Ready 600 秒。
3. 原 Probe 清理／PG 移除後，才載入唯一 fresh EP2 engine；總 GPU demand 仍為 2。
4. 核對原生 GPU Actor 身分、已載入 layout 與獨立 checkpoint digest。
5. 原本三個 NIXL READ → 三份 DONE receipts／allocation／bytes 驗證。
6. Driver 先保存 kernel_may_be_active=true，再送唯一 kernel_probe action。
7. Target 以新的 w13／w2／private map 執行 1-token、4-token 低階 fused_experts。
   不改 active Parameter、Expert ownership 或 process groups；不發送 user inference。
8. 原生 CUDA 完成與固定 CPU reference 比對（RTOL=.02、ATOL=.002）及 allocation／
   內容未變證據全通過，Driver 才清除 uncertain flag。
9. 丟棄 detached helper refs → Source ACK／deregistration（model owners/pins 仍持有）
   → 原 Candidate discard → Source、兩個 active 模型 expert layout 再稽核。
10. 逐 Actor DEAD 與 PG removal 確認；不宣稱 Session GPU 配額已釋放。

Kernel utility 的有限上限為 150 秒，Driver wait_rpc 為 180 秒，monotonic deadline；
沿用 10 秒輪詢節奏更新診斷／主結果（API／Storage 延遲仍影響實際間隔）。Engine startup 預設 1800 秒，PG deadline
仍為 600 秒，與 Worker registration 分開。Kernel 或 READ 不明時不重試、不普通
discard、不先顯式 teardown Source；先依 ownership manifest 移除 receiver core／PG，
必須實際觀測精確 receiver GPU Actor ID 為 DEAD。API 失敗／查無 Actor 不等於 DEAD。

無法確認 receiver death 時保留 cleanup_unconfirmed。這只描述應用程式的顯式
清理順序；Job／Ray owner／平台的 cascading teardown、SIGKILL、Storage 失效不受
本工具保證。最後快照與清理證據仍須人工檢視。

32 MiB 是明確新增 buffers 的上限；kernel 前另要求至少 512 MiB free VRAM。
不保證 Triton/JIT/native workspace 峰值，不能排除 OOM，也不證明 allocator 釋放量。

## D. CPU 驗證及發現

完整回歸輸出：/tmp/qwen-model-source-kernel-r4-final-regression.log。
637 tests，636 passed、0 failed、1 skipped，33.278 秒；r4 新增 suite 有 31 項測試
（含沿用的生命週期案例）全數通過。這些是 CPU／Mock 測試，不是 GPU 結果。
執行時明確設 CUDA_VISIBLE_DEVICES 為空，使用 ../vllm/.venv/bin/python，
PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts。
回歸涵蓋 r4、新舊 kernel／binding、startup closure、r1/r2/r3 submit guards、
loaded source、layout、checkpoint tensor、EP2 baseline／RPC／BF16 export、fixed history、
numerics metadata、dynamic topology、8-GPU/4-GPU smoke、diagnostics、model context、
resident peer、retained rollback、Qwen8 weight stage／endpoint／transition plan。

- 單輪 READ、單次 kernel RPC、helper refs discard 在原 Candidate discard 之前。
- Driver dispatch 前 flag 已保存；收到完整 evidence 以前不得清除。
- 180 秒虛擬 monotonic clock，18 次每 10 秒保存，沒有第二次 RPC。
- kernel Timeout、錯誤／缺漏／CPU scope／NaN／非 JSON／過大回覆、安全停止。
- SIGTERM、SIGINT、receiver exact-DEAD 與 UNKNOWN/API failure 的不同清理結果。
- 既有 READ failure、receipt corruption、Actor liveness、模型 layout／Source owner gates。
- 原生入口拒絕 CPU，VRAM 不足在 launch 前停止；單次 action、跳步／重播拒絕。
- startup closure／Coordinator constructor 子程序、Python 3.11 grammar、無 site runtime imports。
- 完整 49 members／48 SHA、必要 helper／依賴與 checkout bytes 一致。
- 舊 r3 封包與提交工具 SHA 不變。

初次新測試有一個測試辨識錯誤：將 kernel 後的 60 秒 topology RPC 誤認為 active
kernel；依實際呼叫順序修正測試，不改執行門檻。獨立封裝 CLI 則暴露原測試
PYTHONPATH 掩蓋的 runtime import 依賴；改用 AST 讀 policy，新增無 PYTHONPATH、
無 site、任意 cwd 的獨立 CLI 測試後通過。沒有因此修改正式部署／重建 Image。

## E. 封包與下一個最小實驗

檔案：/work/containers/s112060021/qwen-real-model-source-detached-kernel-20261130-r4.tar.gz

SHA-256：c7c7907ded152d221d91150e8bdf30ddb79fa5e5806bbd2d4aaa3feb2c110c30

獨立 release audit 已核對 archive SHA、49 members、48/48 payload SHA、Python 3.11
語法、checkout 與封包 Runner/RPC/helper 一致；21 個 startup modules 未變。
解壓出的實際 release 在 -I -S 下可核對 integrity，沒有匯入 torch/Ray/vLLM/NIXL。

原 r3：2af354d9a52867bc88b862832f0ff8fb98551cb16258aee94ef4958eb885c1bb。
原 r3 提交工具：4e9dc73b25b10698885cd181b77ee40e5567a91d8c0474fe7fe0c3bc091c10a8。

下一步先下載／核對 r4，不沿用 r3 submit 工具或防重紀錄。若有已存在、健康且無
衝突的相容 Session，可先在該 Image 內做唯讀 kernel source audit；沒有 Session 時
先回報，不能把 CSCC /api/version GET 當成保證不建立 Session 的診斷。
取得 GPU 執行確認後，才安排一次 TWO-GPU r4 Canary，不重跑獨立 r3、8-GPU 或 F1/F2。
實際 source 不符就停止，先保存三個實測檔案 SHA／介面，不放寬 source pin 或自動重送。

即使 r4 未來通過，仍只證明 detached 單 Expert 計算，不是完整 Qwen top-4 router／
shared expert／model logits、active model rebinding、EP2→EP4 transition、歷史 KV 或
跨實體主機。正式 F1/F2 仍需這些獨立 correctness、切換及失敗回復驗證。
