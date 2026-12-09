# Qwen EP4：全模型 Receipt → Native KV Receiver 與已確認中止回復

日期：2026-12-01。本輪只開發正式切換所需的 Runtime 元件；
沒有 CSCC HTTP、Session／GPU Job／Image build、本地 Ray Runtime 或 F1／F2。
沒有重跑已成功的 Model-source r5 GPU 驗證。

## 已確認的缺口與本輪取捨

- `Qwen4SourceFence`／`vllm_qwen4_source` **已存在**：可以在明確 opt-in 的
  Native EP2／NIXL 模式中暫停兩個 Source Rank、等待共同 idle reduction，再匯出 KV。
  不重寫 coordinator，也不把單一 Core 暫停當成全 Rank quiescence。
- 原 `Qwen4TargetMixin`／TargetClient 限定既有 EP2。直接將 size 改為 4
  會失去前一階段全模型 peer-load 的 provenance；本輪增加獨立 opt-in EP4 模式。
- Source export 後原本拒絕 resume，理由是 receiver 狀態未解。
  本輪只新增「四個 Target 已完成 native receive 並在 commit 前中止」的可證明回復；
  不放寬部分 READ／部分 commit／ACK 遺失的停止條件。

## 本輪程式

### `sllm/vllm_qwen_peer_loader.py`

在 native post-load／digest 驗證後，模型保留原生 `WorkerModelContext` Owner
及完整 Parameter／persistent-buffer 的 allocation metadata。
這讓之後的 KV Receiver 可以重用已驗證權重，不在活躍 EP 單 Rank 重做 CUDA
digest、`expert_map.cpu()` 或 blocking copy，避免干擾其他 Rank 的 collective 進度。

### `sllm/vllm_qwen_ep4_target.py`

- `spotserve_qwen_ep4_peer_target=true` 與
  `load_format=spotserve_qwen_ep2_to_ep4_peer` 必須同時明確選用。
- 只接受 native CUDA NIXL 全模型 loader 的 post-load Receipt；CPU fixture、
  checkpoint cold-load 或只有 selected Expert Receipt 均不構成此身分。
- 權重 Owner／GPU／allocation、transaction、兩 Source manifest digests 必須一致。
- KV Export 的 Source rank／GPU／model fingerprint／publication digest
  與 Target 載入的同一組權重綁定；不接受來自另一輪實驗的 KV。
- Source publication identity 來自實際 worker ledger；KV pin 的 transaction
  在副作用前核對，不能由 caller 任意填入 GPU／owner mapping。
- `reconcile_source_after_abort` 只接受四個 Target 的完整、held-receipt-bound
  native abort ACK。清除的只有 Source 此交易的 KV export metadata／pins，
  不刪請求、不清模型 pins、不自行開 admission、不授權 Source retirement。
- Source KV unpin RPC 在送出前記錄 unknown phase；失去 ACK 禁止再送一次。

### 沿用並擴充的元件

- `sllm/vllm_qwen4_target.py`：既有 EP2 預設行為保留；獨立 EP4 mode
  驗證四 Rank 與 peer provenance。Native receive→held→prepare→commit／abort
  狀態機沿用，不新增 recompute fallback。空 Rank 仍需提供實際 Owner／KV 身分及 ACK。
- `sllm/spot/qwen4_target_client.py`：顯式 `ep_size=4`，全部四 Rank prepare
  與 commit ACK 完整後，只送一次 native `FIRST_REQ(None)` 喚醒全組。
  `commit_dispatched` 在 RPC 前置 true，不能把 lost ACK 當成未提交來 rollback。
- `sllm/vllm_qwen4_source.py`：新路徑匯出實際 publication identity；增加受控
  `reconcile_EP4_received_abort` action。其餘舊 EP2→EP2 Source 邏輯不變。
- `sllm/spot/qwen4_target_scheduler.py`：沿用相同 native Scheduler.add_request
  leaf；只有 explicit mode／native target controls 決定可用幾何。

### `sllm/spot/qwen_ep4_rollback.py`

前端串接確定的 precommit rollback：

1. Source 必須仍由同一個全 Rank fence 擁有；Target 不得已 dispatch commit。
2. 四個 Target 分別確認 native receive 後已中止、匯入請求已釋放。
3. 兩個 Source 各自核對同一批 ACK／本地所有 Export，確認只清除本交易 KV pins。
4. 全部 ACK 完整後，呼叫既有全 Rank ordered resume。

每個副作用前呼叫 caller 必須提供的持久化 phase recorder；共用顯式 monotonic
deadline、不重啟預算、不重試。任一 ACK／resume 結果不明，Frontend admission
保持關閉並記錄 reconciliation_required，不把 rollback 或 cleanup 誤報成功。
平台／SIGKILL／Storage 故障仍可能阻止最後一次記錄，沒有無條件清理保證。

## CPU 驗證

新增 18 項直接必要的 CPU tests；連同既有 Source、Target、全模型 peer-load 回歸：
**78 run，75 passed、0 failed、3 skipped，2.350 秒**。

涵蓋四 Rank／空 Rank ACK、兩 Source 權重與 KV 同交易、錯誤配置／provenance、
不在活躍 Rank 重雜湊 CUDA 權重、held KV 不提前解碼、部分 commit／wake 失敗、
原生 received-abort、Source snapshot 改變、KV unpin ACK 遺失、只清除 owned pins，
以及四 Target → 兩 Source → 一次 ordered resume 的順序。

新回復測試首次失敗是沿用的舊 Source-only mock 只匯出 request/block IDs，
缺少實際 `runtime_kv_restore.patch` exporter 的 remote engine、token count、
do_remote_prefill 等欄位。只修正 mock wire 格式，沒有降低 Native Target admission。
其後五項 Source rollback 測試與最終回歸均通過。

三項 skip 是既有可選 pinned Image source／patch fixture 測試，**不是 GPU pass**；
沒有重做先前已停止的整套 Image patch reconstruction。

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest \
 test_qwen_ep4_handoff test_qwen4_source test_qwen4_target test_qwen_peer_load
```

CPU tests 的 native-wire fixture 是明確的模擬資料，不是已保存的 CUDA Receipt。
本輪不能據此宣稱 KV 跨 GPU 恢復、切換後推論、服務可用性或正式 F1／F2 已驗證。

## 尚未完成及下一個必要工作

1. 成功路徑的 Router epoch publication、批次原 HTTP 回應結果交接、Source
   實體 Actor／PG retirement 尚未接上此新路徑。既有 `ResidentRequestResult.claim`
   刻意只允許單一 non-streaming／explicit-token 請求，不能原樣拿來代表正式並發負載。
2. Source retirement 仍需同交易的完整 Target weight／KV ownership、commit、
   routing publication 與精確 owned-process death／PG removal 證據；本輪沒有新增
   未受約束的 release API。`formal_ready`、正式 Runner／排程與 F1／F2 protocol 不變。
3. 目前 r12 Image 是否具備 `qwen4_source_control`／`qwen4_target_control`、EP2
   Source fence dispatch 與 Target utility guard **尚未確認**。原 r5 的 21-module／
   16-patch startup contract 未包含這兩個 Qwen source/target patches，不能從
   r5 成功推論這些 Native hooks 已部署。整合 Runner 須在 GPU 模型載入前檢查。
4. 不發布半成品提交封包、不另開獨立 KV Canary。接下來完成真正 Router／退役接線，
   再準備包含必要切換、推論正確性、KV 證據、rollback／cleanup 的整合驗證。
5. 全模型 Target 準備時間不得從正式 preemption/recovery 成本中偷偷排除；
   cross-host 仍需可信 mapping，與上述功能證據分開。

原 r5 archive SHA 仍為
`e0f3c4274fc27c63048794ab1fa52c73a7323718ef0fa2fce5555af020cf8974`，
原 r5 提交工具 SHA 仍為
`d722aac64ce77f12af3a4a86774064cf95ccb0ba7574d0f2a2248702006fef2b`。
新建大型 GPU 環境／新的八 GPU 整合提交仍需事前確認。
