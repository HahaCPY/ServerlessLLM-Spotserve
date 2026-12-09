# F1/F2 本地與遠端 Codex 協作

這份目錄定義協作角色、啟動任務與交接格式。它尚未建立通訊服務，也不會自行啟動監控、
提交 Ray Job，或喚醒任何現有的 Codex 對話。

**2026-11-08 更新：**已找到目前 VS Code 對話使用的內附 Codex CLI 和 thread ID，
`queue` 功能可用但尚未做端到端測試。優先依
[CONNECT_CURRENT_SESSION.md](CONNECT_CURRENT_SESSION.md) 從 WSL 做一次 PING/ACK；
這可以驗證是否能直接交接到本對話，而不必另開 reviewer。

若目前對話無法接收 queue，另一個可建立獨立 reviewer 的候選工具是
[codex_ssh_bridge.py](codex_ssh_bridge.py)；接線步驟見
[CONNECT_VIA_SSH.md](CONNECT_VIA_SSH.md)。工具已做離線測試，真實 SSH、CLI 登入與
model call 尚待環境確認。這個工具建立的是可續接 reviewer，而非連接任意既有聊天視窗。

## 現在先做什麼

1. 在能使用 CSCC Ray client 的同一個 WSL 環境開啟本地 Codex。
2. 將 [LOCAL_CODEX_PROMPT.md](LOCAL_CODEX_PROMPT.md) 全文交給本地 Codex。
3. 本地先做一次環境盤點與現有 Job 的唯讀快照，產出 `local-bootstrap-report.md`。
4. 將該報告交回遠端，確認通訊路徑和可呼叫的 reviewer session。
5. 以一個無平台操作的 `PING -> ACK` 交接驗證雙向通訊；通過後才啟用自動交接。

初次報告仍可能需要使用者傳遞；只有驗證過雙向傳遞與啟動下一個 turn，才能稱為已連動。
單純把報告寫入 Git 或共享目錄，不會自動啟動遠端 Codex。

## 分工

| 角色 | 責任 | 產出 |
| --- | --- | --- |
| 本地 operator | 使用 WSL 的 Ray client 監控、保存證據、初步診斷；部署已核准的版本與執行 scoped platform actions | 原始 log、狀態快照、診斷報告、部署驗證、清理證據 |
| 遠端 reviewer | 獨立複核診斷與原始證據、修正程式碼、執行適當測試、交付版本與下一步 | 判讀、patch/commit、測試證據、明確 action |
| 協調程序 | 交接、事件觸發、去重、記錄接收與完成狀態 | request ID、acknowledgement、action result |

只有本地 operator 提交、停止或部署本實驗。遠端不另開重複實驗。
本地不自行修改實驗實作或放寬 evidence gates；平台設定調整必須留下原因與前後差異。

## 已知背景：只能視為歷史證據

- Project：`P26000110`。
- 已成功提交的 Job：`formal-f1-f2-20261103-01`。
- 已使用的 queue：`rtx-5090-preemptible-queue`；GPU 請求為 8、gang 為 true。
- 模型：`/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat`。
- CSCC checkout：`/home/ps2026004/ServerlessLLM-Spotserve`。
- 目前對話中的遠端 checkout：`/work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve`。
- Job output：`/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261103/formal_f1_f2_r3_01`。
- 已觀察到 placement group ready；盤點快照曾有 8 個 ALIVE probes，5 個 collect 完成、3 個執行中。
- PID 1205 的一次取樣顯示兩秒讀取增加 24 MiB，開啟 `model-00006-of-00008.safetensors`。
- 這些不是當前狀態。先查現有工作；PID、node ID 和 session 可能已失效，不可直接沿用。

## 通訊路徑的選擇

依實際安裝版本、權限與可達性選擇一條，不預設這個聊天介面已公開 app-server endpoint。

1. 若兩端可使用支援 remote mode 的 Codex CLI，而且已確認 app-server、驗證方式及正確的
   session UUID，可考慮 `codex queue --remote ... --thread ... --message ... --resume`。
   先讀本機 `--help` 確認語法；CLI 成功排入訊息不等於 reviewer 已執行，仍須取得 ACK。
2. 若無既有端點，但能透過已授權的 SSH 進入程式碼環境，可在該環境建立持久 reviewer
   session，以 app-server 或 SDK 續接。這可能是新 session，需要匯入背景與角色規約。
3. 若只有共用 Git 或共享儲存，可將它作為報告與版本交接層；另外仍需可運作的觸發程序。
4. 若均未建立，維持人工交接；不得把檔案同步宣稱為已完成自動連動。

官方參考：

- [CLI：queue、remote、app-server](https://learn.chatgpt.com/docs/cli/reference)
- [SDK：建立與續接 threads](https://learn.chatgpt.com/docs/codex-sdk)
- [非互動執行](https://learn.chatgpt.com/docs/non-interactive-mode)

## 交接與去重

使用 [handoff.template.json](handoff.template.json) 建立每次報告。所有時間採帶時區的 ISO 8601。
觀察、推論和未知項目分開；無證據的值使用 null 或 unknown。

每個交接包含唯一 `request_id`、目前 `attempt_id`、來源 Job、程式/設定指紋、原始證據與
已做診斷。遠端回覆必須引用同一 request ID 並產出新的 action ID。

本地記錄 action 為 received、running、completed 或 failed；相同 action 不重複執行。
部署或重送前重新確認現況，避免過期回覆影響新的 Job。active attempt 的 source/config
不得覆蓋；新版部署使用固定 commit/worktree 或不可變 release 目錄。

監控由固定程序定期取得狀態，遇到 phase change、terminal status、明確錯誤或有證據的
無進度事件才交接給 agent。GPU 0%、沒有新的文字 log、正常排隊本身不構成失敗。
相同原因三次有意義的診斷仍未解決，提交 facts、failed hypotheses、remaining hypotheses
和 smallest next experiment；停止相同嘗試。昂貴重跑需有相關變更或明確的新假設。

CSCC token、Codex 認證、SSH 私鑰、完整認證 headers 不進入交接、Git 或共享報告。

## 完成與資源清理

「完成」指所有預定 cells 通過 correctness/evidence gates，不以 MoE-aware 必須較快作為
條件。原 protocol 為每組 R=3；deduplicated matrix 共 18 個 unique formal runs。
有效 F1/F2 共用 rows 不是額外獨立樣本。不得刪除失敗 evidence 或事後挑 scenario。

驗收時本地保存 raw requests、trace、profiles、config、版本/指紋、state、run ledger、
報告、所有失敗與診斷記錄，以及兩端的交接紀錄。它們應位於 CSCC Workspace 可見的
persistent volume，另留一份可校驗的備份；不得僅保存於 Ray 的 `/tmp`。

確認結果可讀且校驗完成後，停止本實驗未結束的 jobs，結束其專用 Ray session，並確認
GPU workers/claims 已釋放。共享 session 有其他人的工作時不得整批結束；回報 exact scope。
不刪模型、結果 volume、他人的 claims 或其他實驗。若平台權限不足，記錄資源 ID 並回報。
最終交付需包含結果路徑、備份指紋、有效樣本數、資源釋放證據與任何尚未處理事項。
