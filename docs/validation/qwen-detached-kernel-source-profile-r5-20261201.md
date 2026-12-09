# Detached Expert kernel r5：修正有來源證據的 kernel source profile

日期：2026-12-01（Asia/Taipei）。沒有 CSCC HTTP、Session 建立、GPU Job、Image build
或 F1/F2 執行；只有原始碼分析、離線重建、CPU 測試、封裝與提交工具製作。

## A. 實際失敗與新增證據

Job：qwen-model-kernel-r4-20261201T093837Z-29840。
使用者提供完整 qwen-loaded-candidate-state.json，以及原 Head
ray-session-head-79sfx 的三個檔案唯讀 SHA。vLLM 0.11.2。

| Gate／階段 | 已確認結果 |
| --- | --- |
| r4 Payload SHA | 通過 |
| 21 模組 startup dependency／隔離 Coordinator constructor | 通過 |
| Qwen loader source profile | 通過，spotserve_loader_elastic_ep_moe_metadata_v1 |
| 低階 fused_moe.py | 符合 upstream SHA |
| config.py | r4 不接受已套用 runtime_sparse_a2a.patch 的 SHA |
| moe_align_block_size.py | 後續於原 Head 唯讀檢查，符合 upstream SHA |
| 本次模型載入、PG/GPU Actor、NIXL、kernel | Runner 尚未進入這些階段 |
| Cleanup | cleanup_confirmed=true，cleanup_errors=[]；不代表 Session GPU 配額已釋放 |

原錯誤不是 NIXL／CUDA 執行失敗，不是 Worker 等待或 PG Timeout，也不是先前的
Coordinator module missing。舊 r3 的 model-owned NIXL GPU 成功證據不因此失效。

## B. 支持根因的離線重建

Pinned vLLM commit：275de34170654274616082721348b7edd9741d32。
runtime_sparse_a2a.patch SHA：
0b0cae049aa236ea943de0e7ec88af4e838a5a3932ed37fb268e3ee30a95dd1b。

只重建 config.py，一次精確 hunk 比對，沒有重試已停止的全 Image patch 重建。
重建 SHA 與原 Head 的完整檔案 SHA 相同。AST 唯一差異是
FusedMoEParallelConfig.use_spotserve_sparse_kernels property；其餘 config AST 一致。
該 property 只判斷 use_all2all_kernels 與 all2all_backend == spotserve_sparse。

| 檔案 | r5 固定 SHA-256 |
| --- | --- |
| fused_moe.py | fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829 |
| config.py | 742f8ead74fa2fb9a90b8222e6d50fa595a63fb0eb3d86a321de1da4b4fbbd89 |
| moe_align_block_size.py | 4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6 |

這足以建立有 provenance 的精確 source profile，不是 GPU 相容性／native kernel
成功證明，不涵蓋整個 Image、CUDA binary 或 Worker 尚未觀測的檔案。

## C. 最小修正

- deploy/cscc-ray/inspect_qwen_candidate_kernel_r5.py：新增完整三檔案 named profile。
  Runtime 預設只接受 spotserve_r12_sparse_config_kernel_tuple_v1；核對完整 tuple、
  metadata 版本、installed origin、commit、profile identity 與 patch provenance。
  未知 SHA、缺檔、symlink、錯誤版本、偽造／不完整 report 均拒絕。一次收集三個
  檔案的證據，避免 fail-fast 讓後續檔案 SHA 遺失。Stdlib-only，不匯入 GPU runtime。
- deploy/cscc-ray/qwen_loaded_import_gate_r5.py：只更新 package identity 與子程序
  自身檔名解析。既有 21 模組 contract、23 source targets 與 constructor gate 不變。
- scripts/package_qwen_loaded_tensor_candidate_r5.py：封裝前驗證 patch SHA、重建
  config 全檔 SHA、唯一 property AST 差異與其餘 AST 不變；新增 profile provenance。
  拒絕覆寫已有封包，不匯入 serving／GPU runtime。
- deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE_R5.md：範圍與限制。
- tests/spotserve_test/test_qwen_kernel_profile_r5.py：17 項新增 CPU 測試。
- /work/containers/s112060021/submit-qwen-model-kernel-r5-profile-integrated-20261201.py：
  獨立 r5 客戶端，固定新封包 SHA／package revision／profile provenance，新的單次
  guard；保留所有舊 guard。預設 LOCAL only。明確啟用後才準備一次並提交一次。

最終 r5 與 r4 的 tar 成員集合相同，49 members／48 hashed members。只有四個
members 不同：README.md、payload-manifest.json、inspect_qwen_candidate_kernel.py、
qwen_loaded_import_gate_r4.py。後者在 r5 封包中裝入 r5 identity gate；Inspector 的
通用檔名裝入 r5 policy，讓既有 Head／Worker／helper／Driver 的相同 import 路徑
一致使用新 policy。這些 mapping、identity、child-process lookup 已測試。

Runner、RPC/wire、NIXL、source／candidate ownership、detached kernel 計算、容差、
deadline、SIGTERM/SIGINT、receiver-first cleanup 全部 byte-identical to r4。
因此部分 payload module 名稱仍含 _r4；這是明確的 runtime reuse，不是舊 r4 封包。
package_revision 為 qwen_model_source_candidate_r5_reviewed_sparse_config。
wire_protocol_revision 刻意保留 qwen_model_source_candidate_r4_detached_kernel。

沒有修改原 r3／r4 程式與封包，也沒有修改正式 Serving、F1/F2、Expert Placement、
NIXL core、KV Recovery 或 formal_ready；工作樹中既有 unrelated changes 保留。

## D. CPU 驗證

- 新 source/profile/package tests：17 passed。
- 完整相關回歸：654 tests，653 passed、0 failed、1 skipped，37.893 秒。
  Log：/tmp/qwen-r5-profile-full-regression.log。
- r5 提交工具：另 21 項 CPU/mock HTTP／CLI tests 通過，6.670 秒。
  Log：/tmp/qwen-r5-submit-cpu-tests.log；測試程式位於
  /tmp/test_qwen_model_kernel_r5_submit.py。
- 重現真實 r4 gate 失敗，再以精確 reconstructed tuple 通過 r5 source gate。
- 實際解壓 payload 的 gate alias／helper／Driver imports、package identity、隔離
  Coordinator child、startup closure、Python 3.11 grammar、無 site imports 通過。
- 最終 release SHA、49 members、48/48 payload SHA、四個變更 members 與所有
  runtime byte identity 核對通過。
- r4 舊 archive SHA 仍為 c7c7907ded152d221d91150e8bdf30ddb79fa5e5806bbd2d4aaa3feb2c110c30。

第一輪 CPU 測試發現封裝用 AST 範本的換行 escaping 錯誤，封包建立前已停止；
修正為多行 literal 後，新測試及完整回歸通過，未放寬任何 pin 或數值門檻。

這些不是 GPU 測試。Head 實測來源可匹配 profile，不代表 Worker 來源、CUDA/JIT、
BF16 誤差、VRAM 峰值、r5 NIXL/kernel 執行或 GPU Cleanup 已被驗證。

## E. 產物與下一步

封包：/work/containers/s112060021/qwen-real-model-source-detached-kernel-profile-20261201-r5.tar.gz

SHA-256：e0f3c4274fc27c63048794ab1fa52c73a7323718ef0fa2fce5555af020cf8974。

提交工具：/work/containers/s112060021/submit-qwen-model-kernel-r5-profile-integrated-20261201.py

工具 SHA-256：d722aac64ce77f12af3a4a86774064cf95ccb0ba7574d0f2a2248702006fef2b。

先下載與 LOCAL-only 核對，不使用舊 r4 提交工具；確認目前 Session／資源狀態後，
經確認才提交一次 r5，不自行重送 r4。Client API GET 仍可能由 CSCC proxy 建立
Session，不能把它當成保證唯讀的查詢。若 Session 已消失，先回報，不盲目重建。

維持總 GPU demand=2、唯一 fresh model load、Worker 預設無固定等待上限、
PG Ready 600 秒、kernel utility 150 秒／Driver 180 秒、無自動重試。
新 Job 必須先通過 Head 與 Worker 完整 source profiles，才進入真正 CUDA kernel。

即使未來 r5 通過，仍只證明 detached single-Expert kernel，不是 active model
rebinding、完整 Qwen top-4／shared-expert/logits、EP2→EP4 resize、KV recovery、
跨實體主機或正式 F1/F2。相關 flags 及 formal_ready 保持 false。
