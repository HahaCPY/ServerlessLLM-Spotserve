# 實際連線：WSL operator -> SSH -> 遠端 Codex reviewer

使用 `codex_ssh_bridge.py`。這是真正的 request/response 橋接，不需要開公開 port、MCP
server 或額外 Python 套件。它會在遠端建立一個 reviewer thread，之後持續 resume 該 thread。
目前聊天視窗沒有可用的程式化入口；新 reviewer 承接這裡的角色與背景，並不是直接控制此視窗。

## 必要條件

- WSL 能使用既有 SSH alias 登入**程式碼環境**，並能讀寫目標 checkout。
- 遠端非互動 SSH command 的 PATH 內有 `python3` 與已登入的 `codex` CLI。
- 遠端 Codex 版本支援 `exec --json`、`exec resume`、`--output-last-message`。
- 連線目標若只能到 host、而 checkout 位於未掛載到 host 的 container，本方案暫不成立；
  需先確認實際可執行命令的環境。不猜 SSH hostname 或自行繞過容器邊界。

目前這份程式碼環境的唯讀檢查找到 Python 3 和 SSH，未找到 Codex CLI 或 Node.js。
這不表示其他可登入的 host 也沒有；先用 doctor 確認，缺工具再依官方安裝方式設定。
不把登入 token 複製到 bridge、報告或 Git。

## 一次性接線

下載本目錄的 `codex_ssh_bridge.py` 到 WSL 可讀取的位置。以下假設目前目錄就有該檔，
`YOUR_SSH_ALIAS` 必須換成你真正使用的 SSH alias，不是 CSCC Ray API URL。

### 1. 只檢查連線與工具

```bash
python3 codex_ssh_bridge.py doctor \
  --ssh-host YOUR_SSH_ALIAS \
  --remote-repo /work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve
```

doctor 不啟動 Codex、不動 Ray、不讀認證內容。它回報 remote checkout、Git commit、
Python 版本與 `codex_executable`。若 SSH 或路徑失敗先處理該原因；不自動 retry。
若 CLI 為 null，先在該遠端環境依官方方式安裝 CLI 並互動登入，再確認非互動 SSH PATH。
初次 SSH host key 的確認需走你原有 SSH 流程；bridge 不關閉 host-key verification。

### 2. 測試資料往返

```bash
python3 codex_ssh_bridge.py ping \
  --ssh-host YOUR_SSH_ALIAS \
  --remote-repo /work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve
```

必須收到帶 request ID 的 `status: ack`。這只證明 SSH/資料通道可用，尚未證明模型或
reviewer 已登入。下一步才會呼叫 Codex。

### 3. 呼叫 reviewer 並收到回覆

讓本地 Codex 寫一份已移除認證資訊的 `local-bootstrap-report.md`，再執行：

```bash
python3 codex_ssh_bridge.py review \
  --ssh-host YOUR_SSH_ALIAS \
  --remote-repo /work/containers/s112060021/Qwen3/ServerlessLLM-Spotserve \
  --message-file local-bootstrap-report.md \
  --response-file remote-review-001.json
```

預設 reviewer 使用 read-only sandbox。成功需同時看到 `status: completed`、非空 `reply`
與 `thread_id`，不是只看到 SSH exit code 0。本地讀取 response JSON 的 `reply` 即得到
遠端建議，不需使用者複製貼上到聊天視窗。

後續每份新證據呼叫相同 `review` 和 `--channel`，使用新的 response 檔名，會自動續接
同一 thread。確定需要修改程式時加入 `--allow-code-changes`；遠端仍不得動 Ray 平台，
部署和最小重測由本地 operator 執行。

遠端報告保存在：

```text
<remote-repo>/results/codex-coordination/formal-f1-f2/
  thread.json
  <request-id>/request.json
  <request-id>/events.jsonl
  <request-id>/reply.md
  <request-id>/response.json
```

每個 channel 同時只允許一個 review；busy、失敗或 timeout 都不自動重試。
先檢查保存的 evidence。此 bridge 不提交、停止或清理 CSCC jobs。

## 接通後交給本地 Codex 的工作

把實際 SSH alias、bridge 的本地絕對路徑與成功的 reviewer thread ID 告訴本地 Codex：

> 你是 CSCC operator。使用這個 bridge 將新證據送給遠端 reviewer，讀取回傳 JSON 並根據
> 原 request/attempt 核對其建議。先採唯讀監控；只有確定需要修程式才讓 reviewer 使用
> --allow-code-changes。只部署經測試且版本明確的修正，不覆蓋 active attempt。每次送出
> 都是新的 request，不重複執行 action。持續到 F1/F2 的 R=3 有效完成、完整證據已保存於
> CSCC persistent storage 並備份，最後釋放本實驗專用資源。遇到 AGENTS.md 的三次停止
> 條件或需要新權限，回報明確 blocker。

bridge 完成的是雙向呼叫，不會自行全天候輪詢。要持續協作，本地 operator 還須處於
可持續運作的 goal/automation，或由常駐監控程序觸發；WSL 休眠、VPN 中斷或本地 agent
結束時，都不能宣稱仍持續監控。

參考：[官方非互動執行](https://learn.chatgpt.com/docs/non-interactive-mode)、
[CLI reference](https://learn.chatgpt.com/docs/cli/reference)。
