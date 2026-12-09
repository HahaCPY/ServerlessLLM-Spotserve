# Qwen Candidate Binding：CPU-only 接入與回復驗證

日期：2026-11-30（Asia/Taipei）。本輪沒有 CSCC HTTP、GPU Job、Session、
本地 Ray Runtime 或 F1/F2。本報告區分使用者提供的 GPU 證據與本地 CPU fixture。

## A. 已實際驗證的上一階段，不重跑

Job `qwen-model-source-r3-20261129T160356Z-260` 的使用者提供日誌與結果顯示：

- package_revision=`qwen_model_source_candidate_r3_reviewed_startup_closure`；
  status=`passed_selected_model_owned_CUDA_NIXL_candidate_only`，phase=completed。
- 真實 Qwen EP2 冷載入與已載入 Expert layout 通過；Coordinator READY 路徑已走通。
- rank 0 的 layer-0 Expert-0 gate/up/down model-owned CUDA views 傳至 rank 1
  的獨立 Candidate，三份 CUDA_NIXL_UCX DONE receipts、共 17,301,504 bytes。
- 三份 digest 與前次獨立 checkpoint 選取 SHA 相符；Candidate fallback 0 bytes。
- Source 保留與 Candidate discard 已確認，READ_may_be_active=false。
- 傳輸兩端精確 Actor ID 對應 2/2 DEAD；初始 PG 移除已確認，native 兩個 PG
  已不在 registry，cleanup_confirmed=true，沒有 cleanup_errors。
- 1.509467785 秒是 RPC／同步／digest 等都包含在內的 transfer stage，
  不是純 UCX 傳輸耗時，不用它宣稱已測得鏈路頻寬。

本地只對保存的上述資料做一致性稽核，沒有重新讀 GPU 或重新雜湊遠端 tensor。
native cleanup 的零 named handles 不拿來當死亡證據；實際 GPU_worker_cleanup
的明確 DEAD 記錄才支持 2/2 結論。PG／Actor cleanup 不等於 Session 額度釋放。

## B. 新確認的接入缺口

1. `PackedCPUExpertCandidate` 已提供獨立 `[gate; up] / down` packing 及 hash
   驗證；`LoadedCPUExpertCandidate` 已提供來源 owner／storage 稽核，兩者都沒有
   Runtime install API。原測試中的 contextmanager 只是未完整受控的 fixture 示範。
2. `RetainedExpertBinding`／`VllmEPGroupCandidate` 及 frozen binding 路徑存在，
   但目前明確限定 EP4→EP3 與其 quiescence/stager/metadata；不可把它們當成
   EP2→EP4 或 r3 Candidate 接入已實作。這一輪沒有改它們。
3. r3 的 rank 1 原本擁有 Expert 30–59，收到的是 Expert 0。直接寫入 local
   slot 0 會取代 Expert 30，或破壞 ownership／dispatch。收到正確 bytes 不表示
   可以接進目前模型；還需要完整的新配置、其他 Expert、metadata 與跨 rank 交易。
4. shape/dtype 相同也不足以證明相同 checkpoint revision、layer 或 layout。

因此採取最小且獨立的 CPU-only 交易參考，不修改正式 allocator、Expert Placement、
NIXL、KV、服務 Runtime 或舊 GPU Canary，不把 fake fixture 提升成真實接入。

## C. 本輪實作

### sllm/spot/qwen_candidate_binding_probe.py

新增 `CPUCandidateBindingProbe`，沿用既有 packer、CPU tensor contract helpers
與 tensor_digest；不重寫 packing 或 transport。

- 只接受精確 bare `torch.nn.Module`、明確 CPU fixture 標記、eval 模式、無子模型／
  模型 hooks、兩個 frozen BF16 Parameters 與一個 int32 expert_map。
- 需明確的 CPU checkpoint revision／layer／layout；shape 相同不能代替身分。
- 拒絕 CUDA、meta、autograd、非連續 storage、未知 Candidate、aliasing、EPLB、
  不完整或改變 global ownership。允許同一批完整 Experts 使用不同的明確 slot 順序。
- 來源 backing storage 與 Candidate 各沿用 64 MiB CPU 上限；不是總 process RAM
  或 CUDA VRAM 上限。完整真實 EP2 layer 不在這個 CPU probe 的支援範圍。
- 先保存舊 Parameter／storage／map Owner、全量 fixture hashes、loader attributes、
  metadata 與 buffer persistence。以 `.data` 暫時綁定獨立 Candidate，不替換 Parameter。
- 比較逐 Expert 的 FP32 CPU SiLU(gate) × up → down 公式與獨立未 packed projections；
  要求 finite 與 exact equality。這不是 vLLM CUDA kernel、router、full-model logits。
- 不論成功或失敗都嘗試 rollback，確認原始 Parameter 身分、allocation、內容、map、
  metadata、buffer persistence 與原始公式輸出。只有 rollback 後才回傳成功。
- 安裝中斷／驗證失敗可回復時仍拋出原錯誤，不把它當成功。
- 若舊 storage 被破壞、rollback 失敗、外部 Parameter／allocation／map owner 被換掉，
  標記 `rollback_unconfirmed_keep_CPU_owners`、cleanup_unconfirmed=true；
  保留所有舊 Owner，不覆蓋不屬於本交易的新 Owner、不自動重試。
- 不提供 commit／install／activate／release_sources API，不決定 NIXL READ 生命週期，
  也不消費或偽造 NIXL Receipt。fixture 標記與取樣 hashes 不是 live-engine admission fence。

### tests/spotserve_test/test_qwen_candidate_binding_probe.py

25 項新 CPU 測試。包括對 r3 真實 mapping 衝突的拒絕、部分 coverage、未知 revision／
layer／layout、slot 重排、三個部分寫入失敗點、錯誤計算結果、Candidate 損毀、
來源 Owner／allocation／metadata 變更、KeyboardInterrupt／SystemExit 注入、
rollback 失敗、第三方 Parameter／map 保護、source retention、非 persistent buffer、
非 finite 計算、單次使用與支援 Python 3.11 語法。

使用真實 2048×1408 geometry 的測試仍是 synthetic CPU values，不是再次讀實際模型。
該 Candidate 為 17,301,504 projection bytes 加 240-byte map = 17,301,744 bytes。
測試禁止 CUDA lazy init 與 distributed init；沒有 GPU／Ray／NIXL／完整 vLLM import。

## D. 測試結果

最終完整相關回歸：**582 run、581 passed、0 failed、1 skipped，29.521 秒**。
包含新的 25 項 probe 測試、既有 frozen binding core 4 項，以及先前 r3 的
553 項完整相關回歸。唯一 skip 仍是既有選用 `SPOTSERVE_PINNED_SOURCE_FIXTURE`
檢查，不是 GPU pass。stdout 的 absent-model FileNotFoundError 是刻意測試失敗
結果保存的既有案例；suite 最終為 OK。

執行環境：既有 Python 3.12 CPU Torch venv、`CUDA_VISIBLE_DEVICES=`，沒有建立
本地 Ray 或 distributed process group。新程式的 Python 3.11 grammar 檢查通過，
但未在實際 CSCC Python 3.11 Image 執行新 probe。

可從 repository 執行新的獨立 CPU suite：

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest test_qwen_candidate_binding_probe
```

本輪完整命令是在 `qwen-model-source-candidate-startup-closure-20261129-r3.md`
記載的完整回歸 module list 前加入 `test_qwen_candidate_binding_probe` 與
`test_frozen_binding.FrozenBindingCoreTests`，其餘保留。

`git diff --check` 及兩個新增 Python 檔案的 `git diff --no-index --check` 均通過。
成功 r3 archive SHA 未變；獨立提交工具 SHA 也仍為
`4e9dc73b25b10698885cd181b77ee40e5567a91d8c0474fe7fe0c3bc091c10a8`。

## E. 尚未通過與正式 F1/F2 阻礙

| 範圍 | 狀態 |
| --- | --- |
| real model-owned selected Expert → NIXL Candidate | r3 的實際 GPU 證據已通過 |
| CPU packing／可逆 binding／rollback 契約 | 本輪 CPU fixture 驗證；不是 native Runtime |
| Candidate → 實際 vLLM GPU kernel／模型參數接入 | 尚未驗證 |
| 變更 Expert ownership／EP2→EP4 全模型接入 | 尚未接通；本輪刻意拒絕 |
| 跨 rank 可回復 commit、前端／EngineCore／group 協調 | EP2→EP4 尚缺完整交易 |
| 新配置 full-model logits／推論、歷史 KV／失敗時服務保留 | 尚未因 Candidate 接入驗證 |
| 跨實體主機 | blocked，缺可信 host mapping |
| formal_ready | 保持 false |

## F. 最小下一階段

不重跑同一 r3、不直接套用 EP4→EP3 adapter、不寫入 rank1 的 Expert30 slot。
下一個 GPU 驗證應先設計成私有 detached Expert kernel probe：保持既有模型、
Expert ownership 與所有 process groups 不變，對 Candidate 的 packed buffers
做實際支援 backend 的 GPU 計算，與相同輸入／權重的參考數值比較；這仍不叫
active model rebind。需先核對 installed backend API 與 lifetime，完成 CPU mocks
與資源／清理方案後，再取得一次小規模 GPU 測試同意。

真正 EP2→EP4 接入還需完整全域 ownership、每個 rank 的所有權重 coverage、
kernel metadata、memory overlap 預算、跨 rank quiescence、交易與 rollback、
新配置推論正確性與安全 source release，不能跳過這些以開放 F1/F2。

本輪不產生新的 GPU 提交封包。成功 r3 封包仍為：
`2af354d9a52867bc88b862832f0ff8fb98551cb16258aee94ef4958eb885c1bb`。
它不包含新的 CPU probe，也不會被 CPU 程式變更偷偷改成執行 rebinding。
