# SpotServe F1/F2 實驗待辦（截至 2026-12-08）

## 目標與範圍

目標是以 repo 正式 F1/F2 定義為準，盡量少跑額外驗證，完成可產生正式實驗數據的 serving、preemption/recovery 與 planner 比較。

正式 F1/F2 是 **8 張 GPU、兩個同時運作的 EP2 serving instance**，並測試 worker preemption 與動態重新配置。候選形狀包含 EP2／EP3／EP4。近期 CSCC Ray 的 `EP2 source → EP4 target` 單一模型權重傳輸與推論，是另一條實驗路徑；它不能代替雙 instance 的正式 serving、planner 或 recovery 驗證。

2026-12-09 環境確認：目標是 8 GPU Ray，使用者已澄清「最多 3 個節點」指底層實體主機，
各主機分配的 GPU 數量可以不同，例如 4／3／1；不要求平均分配，也不把此說明解讀為
只有 3 個 Ray workers。現有 CSCC 正式入口仍要求 8 個單 GPU Ray workers／Pods，
`STRICT_SPREAD` reservation 分散的是 Ray nodes，不保證分散至 8 台實體主機。
CPU 合成 inventory 已覆蓋 8、4／4、3／3／2、4／3／1、6／1／1 分布；這只驗證設定接受度，
不是跨主機通訊或效能驗證。正式執行仍須讀回 Ray worker、GPU UUID 與可信 host 映射；
映射未讀回前不宣稱跨實體主機驗證，也不從 Pod IP 推定 host。

正式定義與實作細節見 [F1/F2 實驗指南](spotserve-performance-experiment-guide.md)、[K8s smoke 驗收](spotserve-k8s-smoke-verification.md) 及 [K8s 實作狀態](spotserve-k8s-implementation-status.md)。

## 已有證據：不必重跑成獨立 smoke

- Qwen 模型 metadata、checkpoint headers 與 EP2 cold-load／固定 prefix 推論已檢查。
- 真實 checkpoint tensor 的 NIXL 傳輸，以及完整模型權重 EP2→EP4 傳輸、target 推論與清理，已有成功紀錄。
- 原生 CUDA kernel smoke 也已有成功紀錄。
- 以上都不是正式 F1/F2 的雙 instance serving／preemption／planner 實驗；應重用其證據，不要再排一串低階 GPU 測試。
- 最近 EP2/EP4 r2 的全詞彙 logits 比較未通過 `rtol=0.02, atol=0.002`；這表示該跨 EP 門檻不成立，**不能單獨據此判定權重傳輸錯誤**。不同 EP 的 logits 不應被要求逐元素相等，也不應在看到結果後才調整門檻。正式實驗須先定義適用於比較目的的 correctness 判準。

## 目前待辦（依序）

### 1. 凍結正式實驗範圍（不需 GPU）

- [ ] 確認執行目標是 repo 正式 F1/F2 的 K8s／Ray serving 路徑，而非 CSCC Ray Jobs 上的單一 EP2→EP4 peer experiment。
- [ ] 凍結模型與 checkpoint、request workload／trace、到達率、preemption 時點、warm-up、超時、結果目錄及每個 treatment 的 flags。
- [ ] 凍結 correctness、服務不中斷／請求完成、recovery、清理與效能指標的判定方式；不得事後依結果改門檻。
- [ ] 確認目標環境有正式 runner 所需的 serving、Kubernetes 與 Ray 整合能力；如果環境或路徑不同，先記錄差異，不把另一條路徑的成功外推為正式 F1/F2 通過。
- [ ] 本機 repository 不等於遠端 checkout／image。提交前核對完整執行封包的 revision、
  payload SHA 與實際 image hooks；以明確封包更新遠端，不假設遠端已有本機修改。
  若需要 `git push`，先告知使用者；目前未執行 push、遠端同步或部署。

### 2. 先完成 planner／F2 靜態審核（不需 GPU）

- [ ] 用相同候選與 profile 輸入，比較 MoE optimization ON/OFF 時的 candidate ranking、選定形狀及 planner 決策紀錄。
- [ ] 確認正式 F2 所需的 MoE-aware re-parallelization 差異，實際進入 planner 的決策路徑，而不只是設定旗標或搬移程式碼存在。
- [ ] 若 ON/OFF 的排名或決策沒有可觀察差異，先停止「MoE movement cost 改變 planner 選擇」的因果主張；需先釐清並修正實作／實驗定義，不能靠多跑 profile 或 GPU run 補足。

目前有一項明確風險：`spotserve_algorithm1` 會在吞吐量／latency 排序分支提早返回，不會走後面的 weighted-cost 排序；正式 runner 建立的 profile capability 又把 expert weight movement cost 設為未知（`None`）。因此，目前程式證據不足以支持「F2 因 expert movement penalty 而改變形狀選擇」。參考 [planner 選擇程式](../sllm/spot/reparallelization.py)、[正式 runner](../scripts/run_k8s_moe_f1_f2.py) 與 [paper parity review](spotserve-paper-parity-review.md)。

2026-12-09 本機接線更新：Qwen config 已明訂 `moe_selection_policy=spotserve_algorithm1_moe`
與 `transition_amortization_requests=24`。MoE re-parallelization ON 的 cells 使用此 extension，
OFF 仍使用原 Algorithm 1；不能把 extension 稱為未修改的原版 Algorithm 1。
ON 在吞吐量可行候選內最小化 `profile latency + movement_cost_ms / 24`（weight=1），
無可行候選時仍先最大化 throughput，成本僅參與同吞吐量的排序。
CPU 合成測例驗證正式 config 的 ON/OFF 接線差異，不是實測 profile 或 GPU 效能結果。
實際成本仍須有 source-aware placement 及可信成本參數；shape profiles 中的 `None` 保持未知，
不能當成零，也不以 TCP proxy 冒充 NIXL 成本。formal runtime readiness 門檻保持關閉。

### 2a. 正式 runtime 接線診斷（2026-12-09；尚未提交 GPU Job）

- 在 8 個單 GPU workers／4、3、1 三主機的合成 inventory 上，直接呼叫
  `assess_resident_transition`：保留原 EP2 且 source 全部 READY 時可通過；
  改成 EP3、EP4 或 source worker 已 preempting 時均為
  `resident_serving_transition_not_connected`。這是 CPU eligibility 診斷，不是 GPU recovery。
- `resident_handoff_adapter.py`／`resident_router_transaction.py` 的 prepared 路徑限定
  Granite EP1→EP2，不能直接拿來接正式 Qwen 雙 EP2。
- Qwen 已有獨立的全模型 EP2→EP4 peer loader、source fence、四 target KV ownership／
  commit controls；不應重寫成另一條 Granite 路徑或重跑權重 smoke。
  但 `Qwen4TargetClient` 目前只接受 EP2／EP4，尚無 EP3 target 接線。
- `qwen_kv_smoke_runtime.py` 只允許單一 live request，沒有正式並發請求的原 HTTP
  結果交接／router publication；`qwen_kv_release.py` 的證據也不等於 actor／PG 已退役。
- 本機已新增 `QwenRequestBatch` 與正式 router 的顯式 claim 入口：在 source admission
  關閉、planner lock 持有、prepared target 尚未路由的條件下，原子接管受影響 instance 的
  完整 inflight 集合。支援手則 workload 的非串流 greedy `messages`，從 actor-bound
  source export 沿用實際 prompt／output tokens，不重新 tokenize；壞資料、未知結果或
  client 取消不觸發 replay，也不接管另一個 EP2 的請求。
  此介面現由下述 Qwen native runtime 呼叫；它本身不驗證 target KV completion、
  不 publish router、不授權 source retirement，不得藉此開啟 formal readiness。
  真實 router coroutine＋注入 backend 的相關 CPU 回歸：93 tests／21 subtests 通過；
  不是 GPU、跨主機或完整雙 EP2 recovery 證據，遠端尚未同步此修改。
- 本機已新增 prepared `QwenRecoveryTransaction` 控制入口，順序為：驗證完整 held KV
  receipts → 兩個 source rank 的 native retirement permit → 四個 target rank commit ACK
  與 progress → 只替換受影響 instance 的 router publication → source Ray actors 死亡
  及 PG `REMOVED` 讀回確認。permit 本身不是 actor 死亡證據；target commit 前不切路由，
  路由切換前不殺 source。另一個 EP2 handle／全域 backend shape 設定保持不變。
  原始 HTTP 結果由 batch 交回，已 commit 的 target decode 不因等待結果逾時而取消。
  所有控制階段沿用原 notice 的絕對 monotonic deadline，包含準備時間且不得重啟 30 秒 grace。
  缺 ACK、journal 寫入失敗、epoch／backend 身分改變等未知結果保留 ownership，
  不自動重試、重播請求、恢復 source admission 或樂觀釋放容量。
- source retirement 使用事前捕獲的精確 source handles，不以 Pod IP／host 數量推導 ownership。
  目前限定 frontend＋兩個 core＋兩個 GPU actors、兩個 PG，且須與 target／healthy
  保護清單分離；這個 inventory contract 仍須核對實際遠端 image。
  每個 actor kill／PG remove 最多請求一次；PG 狀態由零 GPU、零重試觀察 task 讀取。
  未確認 actor death 或 PG removal 不回報成功，也不結束 Session。
  僅使用 prepared controller、未提供 accounting endpoint 時，輸出仍為
  `scheduler_reservation_release_verified=false`；下述 native runtime 已接可核對的 scheduler ACK，
  不將 Ray PG removal 本身外推成 scheduler 釋放成功。
- 此次控制流程與既有相關 CPU 回歸共 **106 tests／21 subtests 通過**。
  測試使用真實 router／Qwen target-client 控制碼，但 Ray／native 回覆為注入資料；
  本機測試 venv 為 Ray 2.56.0，目標 CSCC 為 2.58.0，不是實際 image 或 CUDA 驗證。
  這是前一階段 prepared 入口的驗證；下一段記錄後續 native endpoint／preemption 接線。
  mixed-instance deployment 的後續 transition、EP3 與 GPU gate 仍未完成；`formal_ready` 保持 false。
  本次未 push、未同步遠端、未建立 Session、未提交 Ray Job。
- 最小實作順序：先沿用 Qwen EP2→EP4 零件，接上受影響 instance 的批次請求
  ownership、target held ACK、router publication 與精確 source retirement，保持另一個
  EP2 instance 不重啟；再補 EP3 target。未接通的形狀不得只因有 profile 就標為可執行。
- 下一次 GPU 執行應是上述接線完成後的整合 pilot，不是既有六 GPU smoke 的重試。
  notice-to-ready 的 target 準備、傳輸與切換均須計入成本；不得重啟 30 秒 grace。
  若改成 replay 以先產生探索數據，須先明確變更實驗語義，不能冒稱正式 stateful F1/F2。

### 2b. Qwen native serving 接線（2026-12-09；本機完成，遠端／GPU 未驗證）

- `VllmBackend.qwen_recovery_open/command/admit` 已接 actor-local `QwenBackendSession`，
  不把 engine、socket 或另一個程序的 monotonic 時間傳回 controller。
  source 使用既有兩 rank fence／exports／receipt-bound permits；target 在 actor 內使用
  `Qwen4TargetClient`，收齊四 rank held ACK、commit ACK 與 progress 後才准許 router publication。
- source 權重 publication 會同步 CUDA／雜湊，因此先由 native ordered fence 暫停受影響的 EP2，
  再透過 named frozen-source control 發布權重；不在 active decode 中插入權重 publication。
  source pause、target reservation／fresh peer load、KV receive、commit、切換與退役均計入
  原 notice 的 30 秒期限。**接線完成不表示 fresh EP4 load 能在 30 秒內完成**；需由 pilot 實測。
  期限不足便停止並保留不確定的所有權，不延長 grace、不 cold fallback、不 replay。
- inventory 由 frontend 的 native core manager 取得 core／PG handles，以及 GPU actor 自己的
  `current_actor`、Ray node ID、GPU UUID、KV allocation 與 rank；交叉核對 reservation。
  三個 frontend、八個 cores、八個 GPU actors（19 個 actor IDs）與八個 PG 必須互不重疊。
  source 退役只涉及其中五個 actors／兩個 PG。healthy EP2 只做 metadata inventory，
  隨即關閉未變更的 inventory binding；不 freeze、不重啟、不接管它的 HTTP。
- FCFS scheduler 已新增 prepare／release Qwen reservation endpoints：準備時保存精確 source、
  target、healthy allocation 快照；取得 source actor／PG 退役證據後，先比對所有快照再一次更新。
  只加回 source 的兩張 GPU；不把 preempting worker 改回 READY。
  相同 release proof 重送只回傳已保存 ACK，不再次加回 GPU；證據／reservation 改變或缺失則拒絕。
  ACK 未知時 controller 保留 reconciliation 狀態，不自動重試。
- 正式 router 的 preemption serialized planner 入口，在明確啟用 Qwen runtime 時已呼叫
  `QwenRecoveryRuntime`。仍使用 `plan_dynamic_reparallelization` 的 profile／ON-OFF 選擇器，
  不是把 EP4 硬編碼為 planner 決策；runtime callback 只接受已綁定的 native EP2→fresh EP4、
  四個未被 source／healthy 佔用的 READY workers 與目前支援的 placement。
  EP3、非支援的 expert mapping／後續 mixed EP2+EP4 transitions 明確拒絕，絕不退回全域 recreate。
  profile 或 ON 所需 source-aware movement cost 缺失時，仍不可假造成本以進入 GPU run。
- 啟用是明確的 backend 設定，不自動修改正式 treatments：
  `spotserve_qwen_recovery` 需包含 source role、checkpoint `fingerprint`、實際 `config.json` 的
  `config_sha256`（均 64 位 SHA256）與 shared persistent `evidence_dir` 絕對路徑；
  source 仍須 TP1／PP1／DP2、Ray-DP、BF16、eager、EP ON／EPLB OFF。
  native connector／scheduler／worker extension 由專屬 config helper 接上，target 使用無 checkpoint
  fallback 的 peer loader。`evidence_dir/<preemption-event-id>/transaction.json` 與 source manifests
  使用 atomic replace＋fsync 落盤。不得以設定旗標開啟 formal readiness。
- image patch／check／remove 清單及 `verify_image.py` 已加入 Qwen source／target core hooks。
  本機一般 vLLM checkout 缺前置 context-fence hooks，直接套最後兩個 patch 的 context 檢查被拒絕；
  未修改其安裝檔案，也未宣稱遠端 image 已通過。遠端必須用完整一致的封包／image 核對 hooks、
  payload SHA 與六個 peer-loader pinned source hashes，不能只複製單一 controller 檔案。
- 相關 CPU 回歸 **189 tests／63 subtests 通過、3 skipped**，包含真實 router preemption 重規劃入口、
  backend endpoint 方法、原 HTTP 結果回傳、native client 控制碼及 scheduler accounting；
  Ray／native 執行仍為注入資料，本機 Ray 2.56.0 不是遠端 CSCC 2.58.0。
  額外嘗試的舊 Granite actor-binding 測試首例 call 通過，但 Python 3.12 loop teardown 停住，
  已中止，未列為整份測試檔通過，也不據此修改 native runtime。
  `formal_model_context_readiness()` 與正式 runner 的 GPU gate 保持關閉。
  本次未 push、未遠端同步、未建立 Session、未提交 Ray Job。

### 3. 一次整合式啟動 smoke（建議併入 recovery pilot 開頭）

- [ ] 透過正式 serving 路徑啟動兩個 EP2 instance。
- [ ] 讀回實際 EP／rank／worker 配置，確認與凍結方案相符。
- [ ] 送出短請求並確認成功；確認兩個 instance 的基本服務路徑可用。
- [ ] 完成並保存 actor、placement group、engine 與 GPU 資源清理證據。

若正式 runner 能把 smoke 作為 recovery pilot 的前置階段，就不要另開一個只測啟動的 GPU Job。這個 smoke 不需要 planner profile，但它本身不代表 preemption/recovery 通過。

### 4. Profile：正式 planner 必要；不必額外提交重複的 profile Job

正式 planner 不會從 GPU 數量猜吞吐量；候選需要有效的 measured throughput 與 latency。完整 F1/F2 runner 會先在同一個正式執行流程中收集 profile，再進入後續階段。單獨的 smoke 不需要 profile。

- 正式設定：baseline／MoE re-parallelization OFF 使用 `spotserve_algorithm1`；Qwen 的 ON 使用明訂的 `spotserve_algorithm1_moe` extension。兩者皆 `queue_model=none`，候選形狀 EP2／EP3／EP4。extension 另需 source-aware movement 成本，單純 shape profile 不足以供應它。
- 每個新 profile collection：每種形狀 `profile_repeats=2`；每次 repeat 含短輸出校準與完整輸出兩個 profile 子跑次，共 **4 次／形狀、12 次子跑次／collection**。
- profile 同時提供 latency、throughput 與 preemption 排程所需的 decode 速度估計。
- profile 受模型、硬體／環境與 workload 指紋約束。過去 EP2→EP4 固定 prompt、tensor/NIXL smoke 或不同 workload 的數據，不可當作正式 profile。
- 不要為了省 profile 而把舊的跨 EP logits 結果當成 profile；也不要另跑一份與正式 runner 重複的 profile Job。

### 5. 一次 recovery pilot（整合測試；正式矩陣前的必要門檻）

- [ ] 使用凍結的 workload 先記錄無 preemption 的 baseline，並確認非受影響的 EP2 instance 能持續服務。
- [ ] 對一個 worker 做一次 preemption，確認事件確實被正式系統觀測到。
- [ ] 確認 planner 在事件後產生新的決策，並記錄候選、profile、選定 target 與放置結果。
- [ ] 確認受影響服務恢復，必要請求完成；保存 source／target、時間線與清理證據。
- [ ] 若要宣稱 **stateful recovery**：必須驗證實際 cross-worker KV restore、接收端 ACK，以及 source release 的先後關係。
- [ ] 若只有 token replay、重新計算或重送請求：將結果標為 **planner comparison／replay recovery**，不得稱為 KV-state recovery；Original 與 MoE 方案必須採用同一 recovery 語義。

repo 的實作狀態仍把 cross-worker KV、source release／ACK 與 planner 整合列為未通過門檻。先前單一模型 peer transfer 不等於 serving recovery 通過。Pilot 若失敗，先依實際錯誤修正，不要直接進入 18 個正式 run。

### 6. 凍結 scenario，通過後才進入 F1/F2

- [ ] 確認 workload 壓力足以觸發預期 planner 決策；preemption 時點和所有 run 一致。
- [ ] 確認每次事件都有可稽核的 planner 決策，而不是只由預設或硬編碼形狀執行。
- [ ] 核對 treatment 間只差預定的演算法／MoE optimization，不混入模型、workload、profile 或環境差異。
- [ ] 確認 F1/F2 所需的結果指標、日誌、trace 與清理證據會落盤。

### 7. 正式 F1/F2 run 數

F1 包含四個 treatment：Rerouting、Reparallelization、Original SpotServe、MoE-aware SpotServe。F2 是 MoE re-parallelization 與 migration ON/OFF 的四種 ablation；F2 的兩個端點可重用對應 F1 cell。因此合併後為 **6 個唯一 GPU run／每個 repetition**。

- [ ] 先做 R=1，作為探索性結果與流程檢查，不宣稱正式統計結論。
- [ ] 正式統計使用 R=3：共 **18 個唯一 GPU run**（6 × 3）。
- [ ] 明確標註 smoke、profile、warm-up、pilot 與正式 run；不得把前置階段計入正式樣本數。

## Planner 選擇機制（目前設定）

1. 系統先依 backend 支援、形狀限制、可用 GPU／worker 與 transition feasibility 篩除不可執行候選。
2. 對剩餘形狀附上有效 profile；沒有有效 throughput／latency 的候選會被拒絕，不會以 GPU 數量推估效能。
3. `spotserve_algorithm1` 以觀測到的 request arrival rate `α` 比較 profile throughput：若有候選 throughput ≥ `α`，先選其中 latency 最低者；其餘候選按 throughput 由高至低排列。若沒有候選滿足 `α`，選 throughput 最高者，再以 latency 與固定形狀欄位排序作為穩定 tie-break。
4. `queue_model=none` 表示用 profile latency，不加入 queueing model 的估計。
5. 選定形狀後，planner 才把它映射到既有可用 worker pool；這個選擇器本身不會向雲端要求新 GPU。

實際篩選與排序以目前 checkout 的 [reparallelization.py](../sllm/spot/reparallelization.py) 和 [runner 設定](../scripts/run_k8s_moe_f1_f2.py) 為準；若修改程式或設定，應重新做第 2 項靜態審核。

## 暫不列入必要清單

- 不重跑模型 metadata、checkpoint tensor NIXL、低階 CUDA kernel 等已有成功證據的獨立 smoke。
- 不先跑 EP4 cold control；只有在要主張 peer-loaded EP4 與 cold-loaded EP4 的數值等價時，才需要重新評估它。
- 不要求 EP2 與 EP4 的完整 logits 逐元素相等；只使用事前定義、符合實驗目的的 correctness 判準。
- 不把 CSCC Ray 單一 EP2→EP4 job 的成功直接當成正式 F1/F2 或 stateful recovery 結果。

## 最短可執行路徑

**凍結範圍與環境 → 靜態核對 F2 planner 差異 → 在正式 runner 內 profile → 將啟動 smoke 併入一次 recovery pilot → 凍結 scenario → R=1 探索 → R=3 正式 F1/F2。**

目前先做的下一步是：不提交 GPU Job，先完成第 1、2 項的 repo／目標環境靜態審核，尤其確認正式 F2 的 ON/OFF 是否真的改變 planner 決策，以及目標 Ray 環境是否就是正式 K8s serving 路徑。
