# Orca Voice Input

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](./LICENSE)

Windows 低延迟桌面后台语音输入工具，支持 **阿里云百炼 DashScope Realtime (`qwen3-asr-flash-realtime`)** 与 **Google Gemini Live Transcribe (`gemini-3.5-transcribe-live`)** 双云端实时流式引擎。

## 核心特性

- **双云端实时流式识别**：默认支持阿里云百炼（国内直连，自动绕过本地代理），同时支持 Google Gemini Live（自动探测系统/本地代理），支持热切换、预热连接与断连自愈。
- **前端音频增强**：内置客户端语音频带 VAD 与软自动增益（AGC），兼顾轻声拾音与静音/键盘噪声抑制。
- **实时上下文 AI 润色**：自动标点、去口癖与口吃、上下文同音纠错、自动落实中途改口，并支持自定义同音词典（`phonetic_aliases`）。
- **句尾口语智能总结**：口述较长内容后在句尾加一句“总结一下 / 提炼一下要点”，自动剥离指令并输出保留全部细节的结构化分点总结。
- **6 种实时可切换桌面悬浮交互模式**：
  1. `follow_caret`：光标旁悬浮麦克风按钮与实时波形字幕条（Per-Monitor V2 高分屏适配）
  2. `cursor_follow`：紧凑光标/鼠标跟随微标（支持独立水平/垂直偏移微调）
  3. `free_orb`：桌面自由拖拽悬浮球（支持贴边吸附）
  4. `dynamic_island`：屏幕顶部/底部灵动胶囊
  5. `edge_dock`：屏幕左/右边缘贴边抽屉
  6. `stealth`：极简隐形托盘模式
- **跨窗口焦点保护与恢复**：录音前后自动记录并恢复目标输入框焦点，确保全局快捷键（默认 **右 Alt** 开始/结束，**Esc** 取消）或点击悬浮按钮后都能准确上屏。
- **图形化控制面板**：系统托盘 4 页签设置面板，引擎、润色、词典、麦克风与悬浮外观修改均即时热生效。

## 快速开始

### 方式一：交给 AI 助手全自动部署（推荐）

将本仓库克隆或解压后，把目录交给你的 **Codex / Gemini / Claude Code** 等 AI 助手，直接说明：

> “请严格按照 `AI_INSTALL_GUIDE.md` 帮我完成安装、配置并启动语音输入工具。”

完整部署步骤（系统检查、`.venv` 创建与依赖安装、API Key 配置、一键自检、后台常驻与开机自启）详见：[AI_INSTALL_GUIDE.md](AI_INSTALL_GUIDE.md)。

### 方式二：手动配置与启动

1. **环境要求**：Windows 10 / 11（64 位），Python 3.11 或 3.12（需包含标准库 `tkinter`）。
2. **安装依赖**：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **配置密钥（绝不提交到 Git）**：
   复制 `config.example.json` 为本地 `config.json`（已被 `.gitignore` 忽略），在 `dashscope.api_key`（或 `gemini.api_key`）中填入你的真实 API Key。
   - 普通阿里云百炼个人账号请保持 `"workspace": ""` 为空字符串。
   - 也可以通过 `.env` 文件或系统环境变量 `DASHSCOPE_API_KEY` / `GEMINI_API_KEY` 提供密钥。
4. **启动方式**：
   - **后台静默常驻**：双击 `启动语音输入.bat`（或运行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\launch_detached.ps1`，重启已有实例加 `-Restart`）。
   - **前台调试启动**：双击 `调试启动.bat`（或运行 `.\.venv\Scripts\python.exe main.py --debug`）。
   - **打开设置面板**：左键点击右下角系统托盘图标（或右键选择“打开控制面板...”）。

## 安全说明

- 本地 `config.json`、`.env*`、`*.key`、`*.log`、`dist/`、`build/` 等均已在 `.gitignore` 中忽略，请勿将任何个人 API Key 或日志文件提交到版本库。

## License

本项目采用 **MIT + No Capture License (MITNC-1.1)** 协议发布，详见 [LICENSE](./LICENSE)。
