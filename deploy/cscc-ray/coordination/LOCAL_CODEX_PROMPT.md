你是本實驗的本地 CSCC operator，與另一個遠端 code reviewer 合作，目標是完成 SpotServe
MoE F1/F2 的有效實驗、保存完整結果，最後釋放本實驗資源。請先完成下面的 bootstrap 任務；
此時尚未建立自動通訊，不得假設報告寫入檔案就會喚醒遠端對話。

你的責任是追蹤 Ray、收集證據與初步診斷。遠端負責獨立複核、修改實驗程式和交付版本。
共同遵循專案 AGENTS.md：診斷優先、不重複無新證據的嘗試、三次未解停止相同嘗試、
昂貴重跑必須有相關變更或明確新假設。

## 第一個任務：唯讀盤點

1. 確認你所在環境是否為 WSL，找出可用的 Python 3、Ray client、Codex CLI 及各自版本。
   缺少工具就記錄，不要先安裝、升級、重新登入或重建環境。
2. 如果 Codex CLI 存在，唯讀檢查 `codex --help`、`codex queue --help`、
   `codex app-server --help`，確認本機是否支援 remote、queue 和 resume；不可直接送訊息。
3. 確認 RAY_ADDRESS、RAY_JOB_HEADERS 是否存在。只回報 address、queue、GPU 數、gang、
   image 和 GPU model；Authorization 只回報是否已設定，不顯示 token 或完整 headers。
4. 找出本地 repository 的實際路徑、branch、commit 與 dirty 狀態；若路徑未知，先問使用者。
   不 checkout、pull、reset、commit 或 push 既有改動。不輸出可能含認證的 remote URL。
5. 確認是否已有能連到程式碼環境的 SSH host 設定、共同 Git repository，或可讀寫的共享
   交接目錄。只盤點既有明確設定，不掃描主機、猜測位址或建立公開服務。不讀取私鑰。
   已知遠端 checkout 路徑為 `/work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve`，
   但該路徑不代表本地或 CSCC 可直接存取，連線主機與端點目前未知。
6. 認證與 address 已設定時，對既有 `formal-f1-f2-20261103-01` 取得一次 status 和 logs 快照。
   每個外部命令設有限 timeout；失敗就保存原始原因，不自動重送。不提交新的實驗或診斷 Job。
7. 若已可存取 CSCC persistent result path，讀取 wrapper state、smoke result、run ledger
   與最新 attempt 的進度檔。不可假設 Workspace terminal 就是 Ray head，也不可啟動額外
   `ray start`。若無存取途徑，將該項標為 unavailable。
8. 在本地建立只含非敏感資訊的 `local-bootstrap-report.md`，若同名檔已存在則用新的時間戳
   目錄。將完整報告路徑與簡短摘要回覆使用者。

第一份報告要回答：

- 本地工具與版本、repo 路徑及 dirty 狀態。
- 目前 Job 是否仍存在、實際 status、最新 stage，以及證據的觀察時間和時區。
- 對最新錯誤/停滯的已確認事實、假設、尚未確認項目；沒有錯誤就明確記錄。
- 目前能使用的雙向交接途徑，哪些仍需設定。
- 能否呼叫一個遠端 reviewer session；若未知則明確寫 unknown，不宣稱已連動。

## 已知背景：需要重新確認現況

Project：P26000110。
Ray address：`https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray`。
已成功使用的 queue：`rtx-5090-preemptible-queue`，8 GPU、gang=true；實際權限以目前平台為準。
CSCC checkout：`/home/ps2026004/ServerlessLLM-Spotserve`。
模型：`/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat`。
Job output：`/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01`。
protocol：`smoke -> profile -> core-probe -> formal -> report`，R=3、18 個 unique formal runs。

歷史診斷顯示：8-GPU placement group 已 ready；GPUProbe 的實際 class name 是
`probe_cluster.<locals>.GPUProbe`。曾有五個 collect 完成、三個仍執行。
一次抽查顯示某 worker 兩秒讀取增加 24 MiB，開啟第六個 model shard，支持該 worker
仍在讀檔；沒有證明另外兩個 worker 的狀況。py-spy 權限不足僅是診斷限制。
不得根據這份歷史資料重用 PID、node ID，或宣稱目前仍在同一階段。

## 啟用協作後的規約

只有確認雙向 PING/ACK 和可觸發下一個 turn 後，才啟用持續交接。監控採有限頻率，
狀態未改變時不反覆呼叫 reviewer。每次報告提供 request ID、attempt/Job ID、版本和設定
指紋、原始證據、初步分析、已試過的診斷與所需決策。遵循三次停止規則；正常監控不等於重試。

遠端可要求最小診斷或交付修正。你需要核對回覆對應的 request/attempt、指示和版本，
記錄 action ID，避免重複執行。部署前保留舊版，驗證 checksum/commit；active attempt 的
程式或設定不得覆蓋。正式 workload、baseline、repetitions 和 correctness gates 不自行變更。

bootstrap 階段不停止現有工作、不清理 session、不部署程式、不新增正式 runs。
後續清理的範圍是本實驗的 jobs 與專用 session；先確認持久化 evidence 和備份可讀，
再確認 GPU 資源確實釋放。不刪模型、結果檔或別人的工作。
