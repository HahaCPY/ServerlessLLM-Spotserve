# Qwen Model-owned Candidate r3：啟動依賴修正與驗證

日期：2026-11-29。範圍：診斷、必要修正、CPU-only 測試與獨立封裝。
本輪沒有呼叫 CSCC HTTP、建立 Session、提交 GPU Job、啟動本地 Ray 或執行 F1/F2。

## A. r2 的已確認失敗原因

Job：`qwen-model-source-r2-20261129T143818Z-30902`。
使用者提供的完整啟動日誌及 `qwen-loaded-candidate-state.json` 為遠端證據；
沒有假裝直接讀到遠端檔案或查到目前 Session。

| 項目 | 實際證據 | 判讀與限制 |
| --- | --- | --- |
| Native checkpoint 載入 | 兩個 RayWorkerWrapper 各載入約 40.7 秒、15.0960 GiB，之後完成 warmup | 證明該次有真正載入與內部暖機；不是整體 engine READY 的確認 |
| Coordinator | Frontend 子程序 `VLLM_DP_Coordinator` 在 coordinator.py:117 匯入 `sllm.vllm_context_fence` 時拋出 ModuleNotFoundError | 已確認的首要阻塞原因；不是只看 Exit Code 推測 |
| Engine Cores | 兩個 Core 反覆等待 READY，最後被既有 1800 秒 startup RPC deadline 中止 | 等待訊息是上游 Coordinator 已退出的後果；不是延長 Worker 等待可以解決 |
| r2 import gate | expert-remap source/API gate 通過，但沒有涵蓋 Coordinator 依賴 | gate 覆蓋不足，不能代表完整啟動依賴可匯入 |
| NIXL model-owned READ | `native_model_owned_transfer_verified=false`、`READ_may_be_active=false` | 此次尚未到達 READ；沒有新增模型權重遷移成功證據 |
| Cleanup | probe 2/2、Frontend 1/1 死亡確認，初始及 native PG 移除確認，cleanup_confirmed=true | 啟動失敗前尚未建立完整 GPU worker topology 記錄；native owned_actor_count=0 不等於逐 GPU worker 死亡證據 |

本地使用封存 r2、`python -S` 重現：舊 gate 通過，但 ContextFence 及後續
IdleTailFence 模組均不存在。獨立 `sllm` payload 遮蔽 Image 的同名套件，
因此只補一個最先報錯檔案仍不足。這是有支持證據的依賴閉包缺漏，不是
已證明的 GPU 效能、NCCL 網路或 checkpoint 問題。

## B. r3 修改

| 新檔案 | 函式／用途 | 修改理由 |
| --- | --- | --- |
| scripts/qwen_startup_dependency_audit.py | patch_inventory、closure、build_contract、AST_sha | 讀取 16 個現有 base/r12 patch，稽核完整及相對 sllm 匯入；釘選 21 個模組與 23 個 installed vLLM source targets |
| deploy/cscc-ray/qwen_loaded_startup_contract_r3.json | 來源 SHA、匯入圖、API、Coordinator AST 身分 | 固定審查範圍，未知依賴不得自動放行 |
| deploy/cscc-ray/qwen_loaded_import_gate_r3.py | payload_audit、installed_audit、checked_constructor、coordinator_probe、inspect | Head／Probe 在模型載入前檢查實際來源及閉包；隔離 CPU child 執行已釘選的實際建構子 AST |
| deploy/cscc-ray/run_qwen_loaded_tensor_candidate_r3.py | 僅改用 r3 import gate | 各函式／類別 AST 與 r2 相同；不修改 NIXL、receipt、等待、actor 或 cleanup 邏輯 |
| scripts/package_qwen_loaded_tensor_candidate_r3.py | package | 產生獨立封包、排他建立輸出、來源漂移即停止，不覆寫 r1/r2 |
| scripts/submit_qwen_model_source_candidate_r3.py | validate_local、preflight、submit_once | r3 SHA 與 contract 專屬檢查、獨立持久化防重紀錄，預設僅本機檢查 |
| tests/spotserve_test/test_qwen_startup_closure_r3.py | 27 項 CPU 測試 | 缺模組重現、閉包、真實建構子、來源 gate、FakeRay/NIXL lifecycle |
| tests/spotserve_test/test_qwen_model_source_submit_r3.py | 21 項 CPU 測試 | 真實封包驗證、Fake HTTP／CLI 單次提交與各種安全停止 |
| deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE_R3.md | 封包內說明 | 明確說明執行限制、未驗證範圍與停止方式 |

21 個既有 sllm 模組完整複製、位元組不變；不啟用新 EP remap、KV、
rebind 或 serving 行為。正式 Serving、F1/F2、formal_ready 沒有因本次修改而改動。
工作樹原本已有大量其他修改；未清除、覆蓋或將其算成本次成果。

隔離 child 使用 `-I -S`，不傳 CSCC 認證環境。執行實際、已比對的
Coordinator initializer／EngineState AST，使用真正的 ContextFence／IdleTailFence
類別；只替代 ZMQ Context 與 process title，不建立 sockets。
這不是真正的 Coordinator 多程序 READY 握手。

## C. 未改變的實驗語意

- 最多 2 GPU、1 次全新 EP2 模型載入；TP1／PP1／DP2／EP2。
- Worker Registration 預設無固定期限；PG Ready 獨立 600 秒；engine startup
  RPC 仍是獨立 1800 秒，沒有改成無限 engine 啟動等待。
- 初始 STRICT_SPREAD PG 與 Probes 確認清理後，才交接給 native per-rank PG；
  不宣稱 native engine 全程只有一個 PG。沒有額外傳輸 GPU Actor／資源需求。
- rank 0 的實際 model-owned layer-0 expert-0 gate／up／down views，送至
  rank 1 的三個獨立 CUDA Candidate buffers，合計 17,301,504 bytes。
- 三個 CUDA／UCX DONE receipts 與獨立 checkpoint SHA 必須正確；
  ACK、source deregistration、owner/pin 保留、Candidate discard 與 cleanup 維持原設計。
- 不是 active Parameter 重綁、完整 EP2→EP4、服務切換、推論、歷史 KV 或 F1/F2。
- 未確認的 READ 必須先取得精確 receiver GPU Actor DEAD 證據；否則
  cleanup_unconfirmed，不能把缺少狀態當成已死或宣稱 Session 額度釋放。

## D. 實際執行的檢查

| 檢查 | 結果 |
| --- | --- |
| r3 專用閉包與 gate／lifecycle | 27 passed，8.800 秒 |
| r3 專用加 guarded client | 48 passed，15.007 秒 |
| 最終相關完整回歸 | 553 run，552 passed，0 failed，1 skipped；28.839 秒 |
| 實際封存 r3 解壓及完整性 | 47 regular members、46 SHA、contract 21 modules 全通過 |
| 實際封存 r3 `python -I -S` 檢查與 dry-run | 通過，未匯入 torch／Ray／vLLM／NIXL |
| Python 相容性 | 全部 payload 通過 Python 3.11 語法；CPU 建構子在 3.12／3.13 執行通過 |
| r1／r2 舊封包與 r2 提交工具 | SHA 未變 |
| git diff --check | 通過 |

唯一 skip 是原有選用 `SPOTSERVE_PINNED_SOURCE_FIXTURE` 檢查，並非 GPU 測試通過。
測試日誌中的 absent-model FileNotFoundError 是預期的失敗路徑測試，suite 為 OK。
CPU Torch 測試禁止 CUDA lazy initialization／distributed init；FakeRay、FakeNIXL、
Fake HTTP／CLI 不可解讀成 GPU、UCX 或 CSCC 平台驗證。

測試涵蓋缺少 ContextFence、IdleTail、相對依賴及 sparse 模組、錯誤 SHA／來源、
未知 installed API、AST 不符、child 超時或失敗、Head／Probe gate 停止、
SIGTERM／SIGINT、receipt 損毀、READ 不確定、receiver-before-source 清理、
重複提交、Session 變更、衝突 Job／PG、State API 不完整、HTTP 失聯、
CLI 非零／結果不明、保留舊紀錄及認證遮蔽。

最終回歸命令：

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest \
 test_qwen_startup_closure_r3 test_qwen_model_source_submit_r3 \
 test_qwen_model_source_submit_r2 test_qwen_loaded_import_fix test_qwen_model_source_submit \
 test_qwen_loaded_tensor_candidate test_qwen_loaded_expert_candidate \
 test_qwen_layout_prepare_submit test_qwen_layout_backend_guard \
 test_qwen_layout_existing_submit test_qwen_layout_source_profiles \
 test_qwen_ep2_layout_probe test_qwen_expert_packing test_qwen_runtime_layout_contract \
 test_qwen_checkpoint_tensor_smoke test_qwen_ep2_baseline test_qwen_ep2_topology_rpc \
 test_qwen_ep2_bf16_export test_qwen_fixed_history_runner test_qwen_numerics_preflight \
 test_dynamic_topology test_qwen8_weight_node_canary test_weight_node_diagnostics \
 test_qwen4_weight_smoke test_model_context test_resident_peer_plan \
 test_retained_ep_installation.InstallationTests.test_rollback_failure_is_acknowledged_and_does_not_free_sources \
 test_qwen8_weight_stage test_qwen8_weight_endpoint test_qwen8_transition_plan
```

### 檢查過程遇到的問題與停止點

最初 AST fingerprint 使用 ast.dump，CPU 自查發現 Python 3.13／3.12 的空欄位
輸出不同。比對實際差異後，改為版本穩定的 canonical AST encoding；仍拒絕
未審查非空 generic type parameters，沒有放寬建構子身分。兩個版本已通過。

完整 Image source reconstruction **尚未通過**：嘗試過全 patch 的精確 in-memory
套用、零 fuzz GNU patch，以及確認 Dockerfile／patch.sh 後加入完整 base patch
順序，仍有 metadata hunks 與本地 pinned upstream 不相符。依 anti-loop 規則
已停止這條路徑，沒有第四次嘗試、沒有增加 fuzz、沒有重建 Image 或 GPU 碰運氣。
原因可能是本地 patch/base snapshot 與實際 Image 差異，尚未證明。

因此只有 Coordinator 來源可精確重建。其餘 23-file scanner 測試使用明確標記的
synthetic import-site fixtures，不能冒充實際 Image 相容性測試。r3 在實際環境
會讀 installed sources、保存 SHA／依賴並 fail closed；仍不構成整個 Image 證明。

## E. 封包與提交工具

封包（47 members／46 hashes）：

`/work/containers/s112060021/qwen-real-model-source-nixl-candidate-startup-closure-20261129-r3.tar.gz`

SHA-256：
`2af354d9a52867bc88b862832f0ff8fb98551cb16258aee94ef4958eb885c1bb`

獨立工具（與 repository scripts/submit_qwen_model_source_candidate_r3.py 位元組相同）：

`/work/containers/s112060021/submit-qwen-model-source-r3-integrated.py`

SHA-256：
`4e9dc73b25b10698885cd181b77ee40e5567a91d8c0474fe7fe0c3bc091c10a8`

本機預設執行只核對 archive／nested hashes／contract／headers／CA／Ray CLI 版本，
不連 CSCC、不建立 Session、不提交 Job。只有另外取得同意後，才可使用其
`--create-or-connect-and-submit` 明確旗標進行一次二卡準備及提交；本報告不執行它。

新 guard：
`~/.local/state/cscc-qwen-model-source-candidate/model-source-r3-integrated-2af354d9a52867bc/submission.json`

舊 r1／r2 guards 不刪除。新工具在第一次 proxy GET 前排他建立 guard；
任何錯誤或結果不明都不自動重送、不自動重建。預約 Job ID 不代表已提交成功。
CSCC proxy GET 可能建立 Session，沒有證據支持 API 具原子 Session pin；
兩次身分檢查及 Driver expected Head gate 只能降低競態，不能消除平台競態。

結果仍保存：
`/home/ps2026004/ServerlessLLM-Spotserve/results/NEW_JOB_ID/qwen-loaded-candidate-state.json`。
Head／worker-source 報告包含 runtime_import_gate。Worker 無限等待可能持續占用
Session 額度，需人工監控；SIGTERM／SIGINT 盡力保存與清理，強制 kill 無法保證。

所有對外 status／logs／stop 均使用 CSCC HTTPS Jobs API，不使用 GCS :6379。
Ray 2.58 `logs` 不加 --follow 即單次讀取；不存在 --no-follow。

## F. 尚未確認與最小下一步

已排除本地封包缺漏並通過 CPU 邊界檢查，**不能保證 GPU 執行沒有其他問題**。
尚缺實際 Image Python 3.11 下的完整啟動、Coordinator READY 握手、原生 CUDA／UCX
相容性、model-owned READ 三 receipts、source preservation 與真實 GPU cleanup 的
r3 實測。物理跨主機、active model rebinding、EP2→EP4、服務推論切換與 F1/F2
均未因本次修正而通過；formal_ready 保持 false。

最小下一步：先下載並執行 r3 工具的預設本機檢查，確認要沿用的 Image 與二卡
環境。若有既存 Image terminal，優先取回 read-only installed-source gate 報告；
沒有環境則先取得一次二卡整合測試同意，不為診斷自動建立 Session。
之後僅一次 r3、一次全新 EP2 load：先看 startup gate，再看 engine READY，
最後才看三個實際 NIXL receipts 與 cleanup。不因 READY 卡住直接延長期限或重送。
