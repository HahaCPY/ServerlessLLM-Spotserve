# Qwen EP2→EP4：全模型 Peer-load Runtime 實作進度

日期：2026-12-01。這是必要 Runtime 功能開發，不是新增 GPU Canary。
本輪無 CSCC HTTP、Session、GPU Job、本地 Ray Runtime 或正式 F1/F2。

## 已有 GPU 證據，不重跑

使用者提供 Job `qwen-model-kernel-r5-20261201T105948Z-15499` 的日誌、
部分結果及後續完整精簡摘要：

- package_revision=`qwen_model_source_candidate_r5_reviewed_sparse_config`。
- status=`passed_model_owned_NIXL_and_detached_Expert_kernel_only`，completed，error=null。
- 真實 Qwen EP2 冷載入、選定已載入 Expert layout、model-owned CUDA 權重傳輸通過。
- 三份 Receipt，17,301,504 peer bytes；Target checkpoint fallback 0 bytes。
- Native CUDA `fused_experts`：1／4 token、2,048／8,192 元素，全部 finite；
  最大絕對誤差均為 0.0001220703125，rtol=0.02、atol=0.002 未變更。
- Source 保護、Candidate／detached references discard 通過；READ/kernel 無未解狀態。
- 精確兩個 GPU Actor 均 DEAD，PG 不在 registry；cleanup_confirmed=true、errors=[]。
- stage 1.4805768869700842s、kernel RPC 1.4212573660188355s，不是純網路／kernel 耗時。
- Cross-host blocked，缺可信 Physical Host Mapping；active_model_rebound、
  gpu_transition_verified、formal_ready 均 false。

以上是使用者提供的遠端證據，本輪沒有再次讀取遠端 GPU 或重新執行 r5。

## 支持本輪修改的原因

1. `sllm/vllm_resident_peer.py::_plain_granite` 限定 Granite／EP1→EP2；
   `joining_peer_plan` 限定單一 EP1 Source。不能直接填入 Qwen 的兩 Source／四 Target。
2. r5 僅接收一個 layer 的一個 Expert，刻意不覆蓋 Target 原本 Expert 30；
   它沒有完整 Target 模型的 loader。不能把成功的 detached 計算當成模型已接入。
3. Native vLLM `BaseModelLoader.load_model` 在 `load_weights` 後執行
   `process_weights_after_loading`。因此 DONE 後、post-load 前的摘要不足以宣告模型可用。
   本輪直接閱讀本地 Git object 中 pinned commit
   `275de34170654274616082721348b7edd9741d32` 的 loader、registry、worker extension
   injection 及 MoE postprocessing 原始碼，不依賴旁邊較新版本的工作樹介面。

## 必要功能實作

### `sllm/spot/qwen_peer_load.py`

- 兩份不可混用的 transaction／model fingerprint／config SHA／manifest digest。
- Source 必須為完整 EP2、24 layers×60 Experts，線性分區，w13／w2 完整成對；
  每個 Source 都有相同的非 routed 權重集合且 replicated digests 相同。
- 依 Target 原生 EP4 inventory 要求每 rank 完整 15 Experts／layer，以及全部
  attention、shared experts、embedding／head／norm 等非 routed 權重。
- 重用 `plan_model_context`／`WeightReceipt`；只接受 peer moves，無 checkpoint 回退。
- 四個 Target 的 post-load Receipts 必須覆蓋所有 rank／全部所需 shards；
  此 ACK 只證明權重 coverage，**不授權 Source release 或 route commit**。

### `sllm/vllm_qwen_peer_loader.py`

- 獨立、明確 opt-in `spotserve_qwen_ep2_to_ep4_peer` load format。
- Source extension 對實際 model-owned full CUDA views 建立 inventory／pins／NIXL publication，
  提供全內容與 allocation 的 read-only audit；不提供任意 unpin／Source release。
- Target 由原生 vLLM 建構新的 EP4 模型／process groups，NIXL READ 直接填入其參數，
  不是把 Expert 0 覆蓋到既有 rank1 的 Expert30 slot，也不在活躍模型上交換 `.data`。
- 僅接受 pinned vLLM 0.11.2、已稽核六個 loader/kernel 檔案及實際 import origin、
  CUDA BF16 TP1／PP1、plain linear EP2／EP4，未知 layout／backend fail closed。
- geometry 在模型 allocation 前檢查；postprocessing 後重新核對完整 inventory、
  allocation 及每個 shard digest，才產生模型 Receipt。
- 一次性 publication／load，禁止 retry；READ 時限為顯式 `peer_load_timeout_s`，
  monotonic、有限、兩 Source 共用一個 deadline，並非 Worker／PG／端到端 recovery 時限。
- READ 完成不明、同步失敗或取消時保留 agent／handles／registrations／Target owners；
  不在 finally 盲目釋放，交給未來 controller 的精確 owned-process death reconciliation。
- 已完成 READ 的 cleanup 失敗也不宣告成功、不自動重試。
- CPU／injected transport 只能回傳 fixture status、native_NIXL_DONE=false；
  不能滿足四 rank native Receipt gate。

### `sllm/vllm_qwen_peer_install.py`

只供明確批准的 frontend／worker extension 選用。前端先 import 此模組，
worker_extension_cls 使用 `sllm.vllm_qwen_peer_install.QwenPeerWorkerExtension`，
使各 native worker 在模型建立前註冊 loader。不修改 Image 或默默啟用正式 serving。

## 直接相關 CPU 驗證

新增 17 項必要測試，涵蓋完整四 rank coverage、真實幾何 metadata（不配置模型）、
非 routed 漏載、stale identity、Source preservation、Native postprocessing 順序、
內容損毀／allocation 替換、READ timeout、取消、sync／cleanup 失敗、禁止 retry、
CPU fixture 不得提升成 GPU 成功、明確 registry／worker-extension entrypoint。

連同所用 inventory／peer-plan／weight-stage／transition-plan 的直接回歸：
**70 run，69 passed、0 failed、1 skipped，2.617 秒**。
skip 為既有可選 `SPOTSERVE_PINNED_SOURCE_FIXTURE/moe_layer.py` 測試，不是 GPU pass。
沒有重跑數百項無關測試，也沒有重跑已通過的 GPU Canary。

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest \
 test_qwen_peer_load test_resident_peer_plan test_worker_model_context \
 test_qwen8_weight_stage test_qwen8_transition_plan -v
```

Python 3.11 grammar／本地 diff whitespace 檢查通過。原 r5 archive／提交工具 SHA 未改變。

## 尚未完成，不能先跑正式矩陣

- 本輪 loader 尚無真實 EP4 CUDA／NIXL 全模型 GPU 證據，無完整模型推論結果。
- 尚未將新的兩 Source／四 Target 模型 Receipt 接至 Router、admission／epoch、
  跨 rank quiescence、commit／rollback 及歷史 KV 恢復。
- `ResidentRouterTransaction`／`ResidentHandoffAdapter`、`vllm_nixl_handoff.validate_core`
  仍限制 EP1→EP2。Source EP2 有 DP coordinator／group，不能只把條件中的 1 改成 2；
  暫停單一 source core 可能破壞 MoE collective 的共同進度。
- 此路徑是兩個 Source 保留、四個不同 Target 的 fresh-engine 交易，最少同時六 GPU；
  不是八 GPU 池內原址／存活 rank reuse，也不自動證明原正式 resource-placement protocol。
  不能為它直接修改正式排程／對照語意。
- 沒有 Source-release／KV ACK／formal-ready override；Source 需由正式 controller
  在 commit 後回收，或在失敗後先確認全部 Target READ owners 已死亡再清理。
- 未建立可提交的新整合 Runner 或封包。本輪不建議單獨再提交一次 loader 測試。

最短後續工作是接通上述真正交易缺口，將 full-model peer-load、切換後推論、
必要 KV 證據、rollback／cleanup 合併於必要的端到端整合驗證；通過後才進 F1／F2。
新建大型 GPU 環境／八 GPU 提交仍需事前確認。
