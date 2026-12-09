# Detached Expert GPU Kernel：介面實作與 CPU 契約驗證

日期：2026-11-30（Asia/Taipei）。本輪沒有 CSCC HTTP、Session、GPU Job、
本地 Ray Runtime、GPU kernel 執行或 F1/F2。沒有重跑成功的 r3。

## A. 已有證據與本輪問題

r3 Job `qwen-model-source-r3-20261129T160356Z-260` 已有使用者提供的真實 GPU
證據：Qwen EP2 load、model-owned Expert 0 三個 projection 的 native CUDA/UCX
READ、獨立 checkpoint SHA 一致、17,301,504 peer bytes、Source 保留、Candidate
discard、兩個精確 GPU Actor DEAD 與 PG cleanup。這不是全模型 rebinding。

前一輪 CPU binding probe 只支援 fixture、相同完整 ownership 與 rollback，
也沒有建立 vLLM CUDA 計算證據。尤其 Target 的 Expert 30–59 不擁有 Expert 0，
不能把接收的 Expert 0 寫進原 slot 0。

本輪要確認：可否先在不接管模型／不切換 process groups 的情況下，驗證
received Candidate 的獨立 packed buffers 能供 pinned vLLM 低階 GPU kernel 使用。

## B. 原始碼調查結論

讀取本地 vLLM v0.11.2 pinned commit
`275de34170654274616082721348b7edd9741d32` 的原始碼：

- UnquantizedFusedMoEMethod.forward_cuda 的一般分支會傳入 layer w13/w2、
  topk weights/IDs、expert_map，呼叫低階 `fused_experts`。
- 該函式接受獨立 tensors，不必建構 FusedMoE model layer。
- `inplace=False` 走 outplace dispatch；quant_config=None 選未量化預設設定；
  關閉 DeepGemm／CUTLASS block-scaled 分支，固定 SiLU、router weight on output。
- moe_align_block_size 使用傳入 global expert IDs 及 private expert_map；
  不必呼叫 get_ep_group、建立群組或重綁模型。
- private w13 [1,2M,H]／w2 [1,H,M]、global_num_experts=60、只有指定 Expert→0
  的獨立 map，可以表達單一 Expert 計算，不代表 Target active EP ownership 改變。

這是對 pinned 來源與呼叫契約的結論，不是實際 Image／CUDA ABI 可運行的證明。
低階 direct kernel probe 不是原模型的 active backend、router、shared expert、
top-4 MoE block 或 full-model forward。沒有重試先前被停止的完整 Image patch
重建；本輪只釘選／稽核三個低階 kernel 來源，不放寬舊 loader／startup gates。

## C. 修改檔案與行為

### deploy/cscc-ray/inspect_qwen_candidate_kernel.py

Stdlib-only source gate，讀 installed distribution metadata 與三個來源：

| 檔案 | SHA-256 |
| --- | --- |
| fused_moe/fused_moe.py | fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829 |
| fused_moe/config.py | b799674d7f4dcc1d98771e4f8f2bf807cff97d86c9d68c9c972c2243333c104c |
| fused_moe/moe_align_block_size.py | 4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6 |

還檢查 fused_experts 的 13 個明確參數。正式 GPU 入口只接受 installed origin、
vLLM 0.11.2 與完整 SHA tuple；明確 offline --vllm-root 不構成 CUDA 授權。
缺來源、symlink、未知來源、版本／介面不符都 fail closed。不匯入 torch／Ray／
vLLM／NIXL，不建立網路連線。這不涵蓋整個 Image 或所有 native binary。

### deploy/cscc-ray/qwen_candidate_kernel_probe.py

新增 opt-in `probe_received_candidate`，**沒有接入 r3 RPC／Runner**。

- 公開入口僅接受真實 LoadedTensorEndpoint、目前唯一 owned CUDA device；
  不支援 CPU fallback 或注入 fake kernel。CPU 測試只明確呼叫 private `_Probe`。
- 先核對 target phase=received、READ handles 空、原 bound epoch／plan／
  transaction／source／target 身分與三份原有 receipts，並重新比對目前 buffer
  allocation、shape、BF16、內容 digest。Target 不讀 checkpoint payload。
- 建立獨立 w13/w2/map，gate/up/down packing 後再次比對獨立 checkpoint digest。
  不接觸模型 Parameters／Expert map／process groups，不新增 PG 或 GPU Actor。
- 明確 packed/scratch buffer 預算預設 32 MiB、最大 64 MiB，配置前檢查；
  **不包含 Triton/JIT/native workspace，不表示已確認可用 VRAM 足夠**。
- 固定 1-token、4-token 兩個非零輸入案例，top-1 指定該 Expert、weight=1；
  不是實際 Qwen top-4 routing。輸入在明確 CPU device 上產生，再複製至 Target，
  不受 worker default device 影響。
- CPU 參考由未 packed received projections 計算，FP32 accumulation 並明確
  模擬 BF16 projection／activation／output rounding。固定 RTOL=.02／ATOL=.002，
  呼叫端不能任意調整。它不是 full-model logits 的正確性門檻。
- 公開原生呼叫先確認 imported callable 的來源路徑／signature；實際使用低階
  fused_experts，outplace、SiLU、未量化，不使用模型層或新的 communicator。
- 檢查輸出 BF16、shape、finite、獨立完整 storage，禁止 alias 原 Candidate、
  packed buffers、input、routing 或先前輸出。重新驗證 input／routing／packed
  weights／map／原 Candidate 未變；保存 output/input/reference hashes、max/mean
  absolute delta、RMS、dtype 與 case coverage，而非只看 API return。
- packing copy 與 kernel 工作開始前先將 phase 設為 in doubt、保存 owner；
  synchronize 成功且 phase 仍屬本 probe，才允許一般 discard。
- 若 kernel／copy 失敗，僅嘗試 completion barrier，不重發 kernel。同步未確認，
  則保留所有 buffers、phase=in doubt、cleanup_unconfirmed；既有 endpoint.discard
  會因 phase 不符而拒絕。遇到外部 phase 變更不覆蓋，epoch/device 漂移也不接受。
- `discard_detached_buffers` 只在確認完成後移除 probe 自己的引用；不 deregister
  原 NIXL 記憶體、不宣稱外部 aliases 或 VRAM 已釋放。舊 Target Candidate 仍由
  endpoint 擁有，之後走原本 discard。helper 不延長已丟棄 Candidate 的 aliases。

成功 private CPU body 只回報 injected_CPU_contract_only，native_kernel_verified=false。
只有 CUDA-only 公開入口在真實 kernel、數值與 invariants 全通過後才可回報
native_kernel_verified=true；**本輪沒有執行該入口的 CUDA 路徑**。
active_model_rebound、gpu_transition_verified、formal_ready 始終 false。

### 其他新增檔案

- tests/spotserve_test/test_qwen_candidate_kernel_probe.py：24 項 CPU 測試。
- scripts/package_qwen_candidate_kernel_audit.py：排他建立的純來源稽核封包。
- deploy/cscc-ray/QWEN_CANDIDATE_KERNEL_SOURCE_AUDIT.md：封包使用方式與限制。

沒有修改成功 r3、其 RPC ACTIONS／Runner／NIXL 核心、正式 Serving、Expert
Placement、KV Recovery、F1/F2、Image 或 formal_ready。原工作樹其他變更保留。

## D. 實際驗證

最終完整相關回歸：**606 run、605 passed、0 failed、1 skipped，30.572 秒**。
包含本輪 24 項、新增之前的 CPU binding 25 項、既有 frozen binding core 4 項與
先前 r3 完整 553 項。唯一 skip 是既有選用 SPOTSERVE_PINNED_SOURCE_FIXTURE，
不是 GPU pass。stdout 的 absent-model FileNotFoundError 是既有錯誤保存測試的
預期輸出，suite 最終為 OK。

執行命令沿用 `qwen-model-source-candidate-startup-closure-20261129-r3.md` 的
完整 module list，前面加入下列三個測試目標：

```bash
test_qwen_candidate_kernel_probe
test_qwen_candidate_binding_probe
test_frozen_binding.FrozenBindingCoreTests
```

可單獨重現本輪 CPU suite（既有 Python 3.12 CPU Torch venv，非 CSCC Image）：

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest test_qwen_candidate_kernel_probe
```

沒有 CUDA lazy initialization／新 distributed group；新來源通過 Python 3.11
grammar，沒有實際在 Image Python 3.11 中執行 GPU helper。`git diff --check`
無 whitespace errors。實際來源稽核 release 解壓、全部 manifest hashes、
no-site import 檢查通過；成功 r3 archive SHA 保持不變。

CPU 測試涵蓋 pinned file hashes／signature、installed vs offline、未知來源／
callable、no-site 無 Runtime import、三 receipts／allocation／epoch 核對、budget、
packing 與 source preservation、兩個案例、wrong output／nonfinite／dtype／shape／
alias／input mutation／weight mutation、單次使用、KeyboardInterrupt、copy/kernel
同步不確定、禁止一般 discard、保留原 Source publication、獨立 ACK/discard、
epoch／phase 漂移、Python 3.11 grammar 與 CPU default device 隔離。

測試還執行從 pinned source 提取的真實 fused_experts／dispatch function bodies，
確認走 outplace／未量化分支；custom op dispatch 使用明確 CPU stub。不是執行
完整 fused_experts_impl、Triton kernel、CUDA／UCX 或實際 Image 內的函式。
CPU `_reference` 另以獨立矩陣公式驗證 gate/up 順序與 BF16 rounding。

## E. 唯讀來源稽核封包

`/work/containers/s112060021/qwen-detached-kernel-source-audit-only-20261130-r1.tar.gz`

SHA-256：`b60469b9305b7da1a371bd498aeb57370a6a51b8d36f801b4a40426850b100fe`

4 個 regular files，manifest 含 3 個 SHA。包含 source inspector、其 stdlib-only
依賴、README、manifest；**不包含 kernel probe 或 GPU Job entrypoint**。
實際 release 重新解壓，所有 SHA／Python 3.11 grammar／-I -S 無 Runtime import
檢查通過。本機沒有 installed vLLM，預設來源檢查為 blocked_kernel_sources，
不是 actual Image gate 通過；offline pinned source fixture 在 CPU 測試通過。

只在已存在的 Ray Image Terminal 使用。不應在沒有 vLLM 的 Workspace IDE 或
WSL 執行後，把 missing distribution 當成新的 GPU 錯誤；也不為此另建 Session。
沒有 Image Terminal 時先保留封包，不呼叫 CSCC proxy 嘗試取得環境。

成功 r3 archive SHA 仍為
`2af354d9a52867bc88b862832f0ff8fb98551cb16258aee94ef4958eb885c1bb`。

## F. 尚缺工作與最小下一步

本輪完成的是低階介面／安全契約，不是可提交的新 GPU Canary。正式測試前，
尚需獨立新版本 RPC／Runner 整合：

1. Head 與 Worker 的來源預檢，取得實際 installed kernel report，未知來源先停。
2. receive DONE 後、原 close/discard 前加入單次 detached probe action；不改 r3。
3. Driver 在發出 kernel RPC **之前**持久化 kernel-in-doubt，設獨立有限 RPC
   deadline，定期保存持久化診斷。不把 Worker 無限等待套用到 native kernel。
4. Timeout／連線中斷不能假定 kernel 未執行；保留來源及 Target，沿用精確 receiver
   GPU Actor DEAD reconciliation，完成後才進行其餘 teardown；不自動重試。
5. 拒絕與其他 Job／PG 衝突，重驗同一 Session／Head、實際可用 VRAM 與 workspace
   headroom，驗證成功／各失敗路徑後，才封裝可提交的新版本並取得 GPU 測試同意。

以上尚未接通，故不提供把此 helper 當 Job 執行的指令，也不重新提交 r3 冒充
kernel 驗證。之後即使 detached GPU kernel 通過，仍缺完整新 Expert ownership／
metadata、active rebinding／跨 rank commit/rollback、推論與 KV／服務狀態驗證。
跨實體主機仍需可信 host mapping；正式 F1/F2 尚不可開放。
