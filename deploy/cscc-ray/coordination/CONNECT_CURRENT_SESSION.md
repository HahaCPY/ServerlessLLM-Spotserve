# 直接連到目前這個 VS Code Codex 對話

目前先使用這條路徑，不使用會新建 reviewer 的 `codex_ssh_bridge.py`。
原先 `command -v codex` 沒有輸出，只能證明不在 PATH。進一步檢查找到 VS Code 內附的
CLI 與本對話 session metadata；CLI 的 `queue --help` 已確認可對既有 thread 排入文字訊息。
這還不是雙向已連通的證據，需要下面的一次 PING/ACK。

詳細連線資訊在 [current_session_connection.json](current_session_connection.json)。
這是 2026-11-08 的快照；升級 extension 或換對話後需重新確認。

## 1. 從 WSL 發送一次 PING

保留這個 VS Code 對話為開啟狀態。在 WSL 執行，SSH 密碼只輸入到自己的 terminal：

```bash
ssh s112060021@10.121.236.40 \
  '/home/undergrad2026/s112060021/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex queue --thread 01a1b6e7-39c2-7ad3-ab37-4498c348426b --message "LOCAL_BRIDGE_PING request_id=ping-20261108-01. This is the authorized WSL-to-current-session connection test. Reply ACK in this chat and write a JSON acknowledgement with request_id=ping-20261108-01, status=ack, and observed_at to /work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve/results/codex-coordination/current-thread/outbox/ping-20261108-01.json. Do not operate Ray or modify experiment code."'
```

不加 `--resume`：本機實際版本 0.162.0-alpha.17.2 沒有此選項。
不執行 `codex exec resume`，以免另一個 agent process 同時接管 active thread。
一次送出後保存 stdout/stderr；沒有 ACK 不自動重送，也不自行升級 extension 或重啟其 server。
如果訊息只停在 VS Code queue，記錄這個事實；人工按送出不能算自動喚醒已驗證。

## 2. 收件端回覆

本對話真的收到該 PING 後才建立 ACK，內容例如：

```json
{
  "request_id": "ping-20261108-01",
  "status": "ack",
  "observed_at": "<actual ISO-8601 timestamp with timezone>",
  "thread_id": "01a1b6e7-39c2-7ad3-ab37-4498c348426b"
}
```

不得先寫 ACK 冒充訊息已收。重複 request ID 沿用原 ACK，不產生重複 action。

## 3. WSL 讀回 ACK

```bash
ssh s112060021@10.121.236.40 \
  'python3 -c "from pathlib import Path; p=Path(\"/work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve/results/codex-coordination/current-thread/outbox/ping-20261108-01.json\"); print(p.read_text() if p.is_file() else \"WAITING_FOR_ACK\")"'
```

只有 WSL 實際讀到對應 ACK 後，才把 transport 標成 verified。
如果 queue command 失敗，先分析該次 stderr；若 command 成功卻沒有 ACK，則排入訊息和
自動處理之間仍有未解步驟。不要在未解的情況下宣稱可以無人值守。

## 4. 驗證後才接持續工作

本地 operator 將每份非敏感報告保存於共同可讀的 inbox，再透過同一 queue 命令通知
request ID 與檔案路徑。本對話讀取、複核、修正程式、寫出帶 action ID 的 outbox 回覆。
本地經 SSH 讀回 JSON，核對 attempt/Job ID、版本和 action ID 後才執行下一步。
維持本地為唯一平台 operator；不覆蓋 active experiment、不放寬 gates、不重複提交。

自動化還需要可非互動使用的 SSH 驗證，例如由使用者在 WSL 設定專用金鑰與 ssh-agent。
目前密碼 SSH 只證明互動連線；不能直接供 BatchMode 程式使用。不得把密碼寫到腳本。
通訊通過後再處理這個必要條件，並設定有限監控頻率、修復上限、結果保存與專用 session 清理。

參考：[官方 CLI queue 說明](https://learn.chatgpt.com/docs/cli/reference)。
