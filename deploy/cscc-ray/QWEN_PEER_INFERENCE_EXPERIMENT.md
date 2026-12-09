# 真實 Qwen EP2 → fresh EP4 完整 peer-load 與推論實驗 r2

目的：一次 Ray Job 產生完整權重 NIXL 收據、實際 EP4 推論、數值差異與耗時。
不是 detached kernel、Synthetic Canary、線上服務切換或正式 F1/F2。

r2 修正完整模型 guard 的錯誤假設：Qwen 原生 nn.Linear/RMSNorm Parameter 即使
處於 eval/inference mode 仍可 `requires_grad=True`，不能當成「模型不適合推論」的證據。
Source publication/audit、Target loader 與 warmup 後 receipt audit 均顯式進入
`torch.inference_mode()`，不修改 Parameter 的 requires_grad、dtype、內容或 allocation。
仍要求單一 CUDA device、全 BF16、contiguous、沒有已累積 gradient；Source 必須 eval。
新增 `source-parameter-contract-{rank}.json` / `target-parameter-contract-{rank}.json`，
包含具名參數 metadata 與逐條檢查結果，在拒絕前持久化。
CPU 重現與測試不是 r1 實際 offending parameter 的逐項 GPU 證據；r1 舊錯誤未記錄名稱。

## 資源與執行

同時需要 **6 個不同的一卡 Ray Worker**：Source EP2（2）+ fresh Target EP4（4）。
需使用者另行核准此資源規模。不得把既有兩卡提交工具的 Headers 直接拿來提交。
允許在已核准的八卡 Session 使用其中六卡，但不會載入第二個 EP2 Sentinel instance；
不能把此實驗視為正式八卡 workload。此封包不會建立 Session 或自動重試。

先建立唯一六 bundle CPU1/GPU1 STRICT_SPREAD PG，以保留 Autoscaler demand。
Worker 註冊預設無固定上限，每十秒寫診斷；可指定
`--worker-registration-max-wait-s`。六 Worker 首次到齊才開始 600 秒 PG deadline。
探查完六張 GPU、Image source 與共享儲存後，確認探查 Actor 終止、移除初始 PG，
才讓原生 vLLM 建立 Source/Target 各 rank 的 PG。沿用已驗證的指定 Node IP 接線，
在 native PG/actual GPU Actor 拓樸重新驗證兩群共六張獨立 GPU。不是兩份重疊六卡 demand。

Driver 必須 `--expected-head-node-id`，只 `ray.init(address="auto")`，
不建立本地 Ray、不連線或重新建立另一個 Session。
Head、六個 Probe 均檢查已審核 r5 的 startup closure/Coordinator AST、六個模型/kernel
source SHA。缺依賴即在 model load 前停止；不套用/修改 Image patch。

順序：

1. 原生 EP2 冷載入一次；產生 prompt 與固定 continuation16 的基準。
2. 發佈兩個 Source 的完整模型 CUDA views/digests 並持有原權重及 pin。
3. 四個新 Target 透過 Native NIXL UCX READ 填入原生 EP4 model allocations。
   全部 routed/shared/attention/dense 權重必須覆蓋；Target 無 checkpoint fallback。
4. Native post-load 後重新驗證每個 allocation/digest；engine warmup 完再核對實際
   model allocations/內容與四 rank 全部 WeightReceipt，而不是只採信載入時的 cached ACK。
5. EP4 執行與 EP2 相同的兩個固定 token prefix、各兩次完整 vocab raw logits。
   每個值有限、argmax 正確、chosen token 相同，逐元素 `atol=.002 + .02*abs(EP2)`。
   這是預先固定的回歸門檻，不是獨立參考模型正確性；失敗不放寬、不重試。
6. 確認 Source 內容、allocation、pins 未變。
7. 先移除 Target 原生資源並確認四個 GPU Actor DEAD，再清 Source 的兩個 GPU Actor。
   Target 在 READ 前寫 ownership journal，即使 start RPC 沒回傳亦可清查。
   狀態 API 不可用、死亡證據不完整或 PG 移除不明時，維持 `cleanup_unconfirmed`；
   不主動釋放 Source，並要求人工檢查。Driver/平台退出的 cascading teardown 無法保證。

## 結果

`--output-dir` 必須在 `/home/ps2026004/ServerlessLLM-Spotserve/results/` 的全新子目錄。

- `qwen-peer-experiment-state.json`：狀態、失敗階段、拓樸、Cleanup、有限範圍成功旗標。
- `stages.csv`：各階段 wall duration（含控制、digest、RPC，**不是純網路吞吐或正式 downtime**）。
- `requests.csv`：八次 next-token capture 的 EP、case、repeat、prefix length、token、耗時。
  耗時包含 native generate 與 full-vocab CPU export，不是 streaming TTFT。
  Source 額外生成 16-token 參考歷史，單獨保存 history_generation_elapsed_s；不能把
  Source/Target 的整個 frontend_elapsed_s 直接相除當作推論加速比。
- `source/inference.json`、`target/inference.json`、各 prefix-r*.json：實測完整 logits/token。
- `source-manifests.json`、`target-peer-receipts.json`：完整權重與傳輸量證據。
- `inference-comparisons.json`：六個 comparison、最大/平均/RMS delta、top1 margin。
- `target-load-owner-{rank}.json`、`source-preservation.json`：清理及保留證據。
- 沿用每十秒的 nodes/PG/autoscaler/resources 診斷。

未 GPU 執行前不能宣稱上述成功。即使成功，`formal_ready`、`active_model_rebound`、
`gpu_transition_verified`、`KV_handoff_verified`、`historical_KV_verified` 仍為 false。
Cross-host 缺可信 Host Mapping 仍 blocked。下一個正式整合缺口是 KV 接續、router commit、
HTTP 結果歸屬與 Source retirement，不再重跑已通過的選定 Expert transport/kernel。

## 指令（此文件不授權提交）

本機檢查（不需要 torch/ray/CUDA，不發 HTTP）：

```bash
python3 run_qwen_ep2_ep4_peer_experiment.py --dry-run
```

獨立 WSL 工具 `submit_qwen_peer_experiment.py` 同樣預設只有本機檢查；完整驗證 tar
SHA/各檔案 SHA、認證欄位、CA、Ray 2.58、GPU/Gang/Queue/full Image。
SHA 由封包產生工具輸出，不接受舊 r5 的 archive/SHA。

```bash
source "$HOME/.venvs/cscc-ray-client/bin/activate"
# 另行載入既有 CSCC 環境，不重設 API Key、不輸出完整 Headers。
# RAY_ADDRESS 是 HTTPS Jobs API；Headers 的 GPUs 必須與 --session-gpus 相同。
python3 submit_qwen_peer_experiment.py \
  --archive qwen-full-peer-ep2-ep4-inference-20261202-r2.tar.gz \
  --archive-sha256 "$EXPERIMENT_SHA256" --session-gpus 6
```

只有使用者已核准資源與一次整合測試後，才在相同指令增加
`--create-or-connect-and-submit`。可選 `--session-gpus 8` 使用已核准八卡 Session 的六卡，
不得偷偷修改 Header 或擴增資源。**CSCC 是否允許六卡 Gang 以及當下資源可用性尚未驗證**。
工具先獨占建立 `~/.local/state/cscc-qwen-peer-inference/<archive-sha>/submission.json`，
才發第一個可能建立 Session 的 `/api/version` GET；核對 Head、衝突 Jobs/PGs、Session
前後一致後，僅呼叫一次 Ray submit。可以在六 Worker 尚未到齊時提交，交給 Runner 等待。
HTTP/身分/資源衝突/模糊 CLI 結果都停止，保留 guard，不刪除、不重送。

經資源與 Session 前置確認、使用者同意一次六卡整合後，Ray Job entrypoint 為：

```bash
python -u run_qwen_ep2_ep4_peer_experiment.py \
  --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/UNIQUE_JOB_ID \
  --expected-head-node-id APPROVED_HEAD_ID --gpu-wait-timeout-s 600
```

Jobs status/logs/stop 一律指定
`--address https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray`，不是 GCS :6379。
`ray job logs` 不加 `--no-follow`。SIGTERM/SIGINT 會走 receiver-first cleanup。
平台 SIGKILL、Session 消失、共享儲存掛載中斷不能保證 finally 執行；最後狀態預設未確認，
未完成 Cleanup 沒有「成功」結論。長期 Worker 無進展先檢查 Image pull/健康狀態，人工 stop，
不要重送 Job 或偷偷新增等待上限。
