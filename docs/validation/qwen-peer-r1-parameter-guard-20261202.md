# EP2 → EP4 r1 失敗診斷及 r2 修正（未 GPU 重試）

Job：`qwen-peer-EP2-EP4-r1-20261202T140638Z-14866`。

## 證據與尚未確認項目

已取得使用者貼回的完整持久化 state JSON 與 Ray status traceback；未直接存取遠端
results 或 CSV。state 確認 `failure_phase=publish_full_model_source_weights`，
`cleanup_confirmed=true`、`cleanup_unconfirmed=false`、`cleanup_errors=[]`。

traceback 位於 `export_qwen_ep2_peer_weights()` 的 `_plain_qwen()`，在 `_agent()`、
NIXL memory registration 與 READ 之前。這不是 UCX READ 失敗，也不是顯示 Worker/PG timeout。
本次 state 確認 Source EP2 native cold load 與 fixed-prefix inference 階段均返回；
Target 尚未啟動，沒有完整 peer transfer 或 EP2/EP4 數值比較。
未取得逐 capture 原始 logits，不能以階段返回或舊 r5 數據代替那些數值證據。

| 本次階段 | wall time（秒） | outcome |
| --- | ---: | --- |
| 六 Worker 註冊及預留 | 108.021 | returned |
| Source EP2 native cold load | 108.885 | returned |
| Source fixed-prefix inference | 74.673 | returned |
| 完整 Source 權重發佈 | 0.043 | failed_or_interrupted |
| owned receiver-first cleanup | 0.318 | returned |

這些是階段 wall time，不是純傳輸時間、頻寬、TTFT 或正式 F1/F2 指標。
Worker 從初始 3 個到 6 個，單獨註冊等待為 78.918 秒；六 bundle 的 STRICT_SPREAD PG
已 CREATED、各 bundle 已分配不同 Ray Node。`pg_ready_wait_elapsed_s=0` 表示進入該步時
已 ready，不表示 PG 建立不耗時，也不代表不同實體主機。

Cleanup 的後續證據確認：

- 六個 reservation GPU probe Actor 全部觀察到死亡，初始 PG removal 已 acknowledged。
- Source Frontend 1/1 死亡；兩個 native core 名稱及兩個 Source PG 名稱已不在 registry。
- 實際 Source GPU Actor `0ca7af9e60ec59ec09b6896a02000000` 與
  `df38e7d8af1a53575651e75902000000`，以各自 actor_id/node_id 配對確認 2/2 DEAD。
- 六個 CPU keeper Actor 全部觀察到死亡；Target 未建立，不能宣稱四個 Target Actor 已驗證。

`last_RPC_snapshot` 中 CREATED 的 Source PG 是 cleanup 前快照，不能覆蓋後續清理證據。
清理範圍只包含本 Job 擁有的 Actors/PGs，不代表 Session GPU quota 已釋放。
本次結果中的 Session/Head 是歷史資料，目前網頁 Session 狀態仍未知。

r1 最後一條 guard 合併了 CUDA、BF16、contiguous、requires_grad=False、單一 GPU。
錯誤未指出是哪個參數／哪個條件，所以**僅靠這個訊息無法證明唯一的實際 offending field**。

已確認的程式缺陷：整個模型都要求 `requires_grad=False` 並非原生 Qwen inference 的契約。
本地 Git primary source（vLLM 0.11.2，commit `275de34170654274616082721348b7edd9741d32`）：

- `qwen2_moe.py` 的 `shared_expert_gate = torch.nn.Linear(...)` 沒指定 requires_grad=False。
- `layernorm.py` 的 RMSNorm 使用 `nn.Parameter(self.weight)`。
- BaseModelLoader 最後呼叫 `.eval()`；default_weight_loader 複製 `.data`，不統一凍結 flags。

CPU 最小重現：BF16 `nn.Linear(2048, 1)` 與 norm Parameter，在 inference mode 下建立並 eval：

```text
grad_enabled=false
inference_mode=true
shared_expert_gate_requires_grad=true
norm_requires_grad=true
gate_grad_is_none=true
norm_grad_is_none=true
CUDA_initialized=false
```

這支持 r1 guard 對普通 inference Parameter 的誤判假說，不證明 r1 只有這一種不符項。
原 CPU 完整模型 fixtures 將參數一律建立成 requires_grad=False，故未涵蓋這個原生構造差異。
舊 r5 只驗證 frozen routed Expert projections，通過不代表全模型都有同樣的 flag。

## 最小修正

- `sllm/vllm_qwen_peer_loader.py`：新增 lazy `inference_only`，顯式保護 Source
  publication/audit、Target load_model/load_weights；不改任何 Parameter 的 requires_grad。
- `_plain_qwen()` 使用具名 `parameter_contract()`：仍要求單一 CUDA、全部 BF16、contiguous、
  沒有已累積 gradient、inference mode 開啟、grad tracking 關閉；Source 另須 eval。
  不做 cast、copy、freeze、clear gradients 或 CPU fallback。
- Source/Target 在拒絕前保存 `source-parameter-contract-{rank}.json` /
  `target-parameter-contract-{rank}.json`，包含 shape、stride、device、dtype、flags 及逐項檢查。
  此檔是 metadata，不是權重傳輸／GPU inference 成功證據。
- `qwen_peer_experiment_worker.py`：warmup 後實際模型/receipt audit 也在 inference mode。
- Runner 對 Source 及 Target 都傳入同一個已確認共享的持久化診斷目錄。
- Controller、gate、WSL tool 的 revision 更新為
  `qwen_EP2_to_fresh_EP4_peer_inference_r2_inference_parameter_contract`，Job prefix 為 r2。

不改傳輸計畫、Native NIXL、receipt/digest、數值門檻、GPU demand（6）、Worker 等待政策、
PG 600 秒、receiver-first Cleanup、正式 F1/F2 或 formal_ready。
r1 archive / submit tool 的 SHA 再次確認未變，沒有刪除任何防重紀錄。

## 實際驗證

```text
env CUDA_VISIBLE_DEVICES= \
 PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest \
 test_qwen_peer_parameter_contract test_qwen_peer_submit test_qwen_peer_experiment \
 test_qwen_peer_load test_qwen_ep4_handoff test_qwen4_source test_qwen4_target \
 test_qwen_ep2_baseline test_qwen_ep2_bf16_export

Ran 163 tests in 3.885s
OK (skipped=3)
```

160 passed、0 failed、3 skipped；全為 CPU，skip 為既有 pinned Image fixture。
新增 14 項 guard regression，涵蓋 Parameter factories、非修改 inference context、
中斷後恢復 caller grad mode、CPU／FP32／非 contiguous／已有 gradient／Source train 的拒絕、
拒絕前保存具名診斷、Source guard 前不建立 agent、空模型及 import-time 無 runtime 初始化。

r2 最終解壓封包以 `python3 -S -B` dry-run、逐檔 SHA、Python 3.11 AST 檢查通過，
沒有 import/初始化 torch/Ray/vLLM/NIXL，沒有 HTTP、Session 或 GPU Job。
`git diff --check` 通過。

## 新封包

`/work/containers/s112060021/qwen-full-peer-ep2-ep4-inference-20261202-r2.tar.gz`

```text
31474f2797a656b4b9372aa67ae88c0357aa405833a37db0eb0edf988028d5ff
```

`/work/containers/s112060021/submit-qwen-full-peer-inference-20261202-r2.py`

```text
a1449b45aa2255ce4b906d45eddcc0227270db45d52859e18a233bbc3fb3c1c2
```

## 下次嘗試的假設與安全前置

r1 的 failure phase、stage timings 與完整 cleanup status/evidence 已由使用者貼回並確認。
不重送 r1。下一步可先下載、驗證 r2 封包，再確認目前網頁 Session 狀態及六卡 quota。
若 Session 已消失，不做查舊 Job 的 CSCC `/api/version` GET 來意外重建 Session；
建立／連線及一次提交仍須明確授權。Source captures 不另開 GPU Job 重取。

若允許再次實測：只用 r2、只提交一次同樣六卡實驗，不另外提交 metadata／selected Expert
或 detached kernel GPU Job。新假設是「原生 inference Parameter 的 flag 被舊 blanket guard
誤判」；與 r1 的實質差異是 inference-mode 保護及具名、逐條 metadata gate，不是增大 timeout
或放寬 dtype/device/內容稽核。新 GPU 執行尚未獲得實際結果。

若仍擋在參數檢查，先讀新增 metadata 找出真正的不符項；沒有新證據不得再次嘗試。
最終仍須完整權重 receipts、EP4 推論及 Cleanup 全部通過；不將本修正或 CPU 通過視為
完整 Weight Migration、KV handoff、跨主機或 F1/F2 成功。
