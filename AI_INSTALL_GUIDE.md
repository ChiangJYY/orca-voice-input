# Orca Voice Input — AI 助手全自动部署与使用指南

> **给 AI 助手（Codex / Gemini / Claude Code 等）的执行说明**
>
> 请在当前项目根目录按以下步骤**全自动完成**环境检查、虚拟环境安装、配置引导、自检与后台启动：
> 1. 依次执行第 1、2、4 步的检查与安装命令；若某一步失败，请直接修复或明确汇报缺失项。
> 2. 第 3 步需要用户提供 **API Key**（推荐阿里云百炼 API Key，国内直连无需代理）；如用户尚未提供，请向用户索取后再写入本地 `config.json`。
> 3. **安全红线**：严禁把真实 API Key 写入 `config.example.json` 或提交到 Git，也不得在聊天日志中回显完整密钥。

---

## 1. 系统前提检查

运行环境要求：
- **操作系统**：Windows 10 / 11（64 位）
- **Python 版本**：Python **3.11** 或 **3.12**，且必须包含标准库 `tkinter`（Python 官方 Windows 安装包默认勾选 *tcl/tk and IDLE*）
- **麦克风权限**：系统已连接可用麦克风，且 Windows“隐私与安全性 -> 麦克风”允许桌面应用访问麦克风

在项目根目录执行以下 PowerShell 命令进行环境预检：

```powershell
# 1) 检查系统与可用 Python 3.11 / 3.12（若安装了 py 启动器优先探测）
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -0p
}
python --version

# 2) 验证目标 Python 满足 3.11/3.12 且内置 tkinter 正常
python -c "import sys, tkinter; assert (3, 11) <= sys.version_info[:2] <= (3, 12), f'需要 Python 3.11 或 3.12，当前为 {sys.version}'; print('OK:', sys.version.split()[0], 'Tk:', tkinter.TkVersion)"
```

> 若系统默认 `python` 不是 3.11 / 3.12，请改用 `py -3.12` 或 `py -3.11`（例如 `py -3.12 -m venv .venv`），或通过 `winget install Python.Python.3.12` 安装官方 3.12 版本。

---

## 2. 创建 `.venv` 并安装依赖

所有启动脚本默认读取项目根目录下的 `.venv\Scripts\python.exe` 与 `.venv\Scripts\pythonw.exe`，请务必在**项目根目录**创建 `.venv`。

### 路径 A：使用 `pip` 安装（通用，附清华镜像加速）

```powershell
# 1) 创建虚拟环境（如使用 py 启动器可替换为 py -3.12 -m venv .venv）
python -m venv .venv

# 2) 升级 pip 并安装全部运行时依赖（国内网络推荐加清华 PyPI 镜像）
.\.venv\Scripts\python.exe -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 路径 B：使用 `uv` 安装（极速，已安装 `uv` 时推荐）

```powershell
# 1) 创建 Python 3.12 虚拟环境（可改为 3.11）
uv venv .venv --python 3.12

# 2) 通过清华镜像极速安装依赖
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

> 海外网络环境可直接去掉 `-i ...` / `--index-url ...` 参数使用官方 PyPI 源。

---

## 3. 创建并配置 `config.json`

首先复制示例配置生成本地运行时配置（`config.json` 已被 `.gitignore` 忽略）：

```powershell
if (-not (Test-Path .\config.json)) {
    Copy-Item .\config.example.json .\config.json
}
```

然后按所选语音引擎二选一（或同时）配置 `config.json`：

### 方案 A：阿里云百炼 DashScope（强烈推荐，国内直连无需代理）

1. 登录阿里云百炼控制台（Model Studio），创建并复制一个 API Key。
2. 编辑项目根目录的 `config.json`：
   - 确认顶层 `"mode": "dashscope_live"`（默认值）。
   - 在 `"dashscope"` 节点下填写：
     ```json
     "dashscope": {
       "enabled": true,
       "api_key": "<在此粘贴你的阿里云百炼 API Key>",
       "workspace": "",
       "region": "cn-beijing",
       "model": "qwen3-asr-flash-realtime"
     }
     ```
   - **重要提示**：普通个人/公共百炼账号**无需填写 `workspace`**，务必保持 `"workspace": ""` 为空字符串！只有开通了企业专属 MaaS 工作空间的用户才填写对应工作空间 ID。
   - **代理说明**：百炼引擎内置直连规则，无论系统是否开启代理工具，百炼流量始终国内直连，延迟极低。
3. （可选替代方式）如果不希望把 Key 写入 `config.json`，也可以将其写入项目根目录的 `.env` 文件（`DASHSCOPE_API_KEY=<你的密钥>`）或设置为 Windows 环境变量 `DASHSCOPE_API_KEY`。

### 方案 B：Google Gemini Live（海外接口，需配置代理端口）

1. 在 Google AI Studio 获取 Gemini API Key。
2. 编辑项目根目录的 `config.json`：
   - 将顶层 `"mode"` 改为 `"gemini_live"`。
   - 在 `"gemini"` 节点下填写：
     ```json
     "gemini": {
       "enabled": true,
       "api_key": "<在此粘贴你的 Google Gemini API Key>",
       "env_file_path": "",
       "proxy": "auto"
     }
     ```
   - **代理说明**：`"proxy": "auto"` 会自动读取系统代理环境变量或探测常见本地代理端口（如 `127.0.0.1:7897`、`127.0.0.1:7890` 等）；如果你的本地代理使用其他端口，直接写为 `"http://127.0.0.1:你的端口"` 即可。

---

## 4. 一键自检命令

在启动后台进程前，运行以下一键自检脚本，验证 **8 个核心依赖 + tkinter 导入**、**可用麦克风设备** 以及 **`config.json` 配置有效性**：

```powershell
.\.venv\Scripts\python.exe -c @"
import json, pathlib, sys

# 1. 核心依赖与 tkinter 检查
mods = ['tkinter', 'numpy', 'sounddevice', 'websockets', 'httpx', 'google.genai', 'pynput', 'pystray', 'PIL']
for m in mods:
    __import__(m)
print('[1/3] 依赖导入检查通过:', ', '.join(mods))

# 2. 麦克风输入设备探测
import sounddevice as sd
devices = sd.query_devices()
inputs = [(i, d['name']) for i, d in enumerate(devices) if d.get('max_input_channels', 0) > 0]
assert inputs, '未检测到任何可用麦克风输入设备，请检查麦克风连接与 Windows 麦克风隐私权限！'
default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
print(f'[2/3] 检测到 {len(inputs)} 个输入设备，默认输入索引={default_in}，前 3 项:', inputs[:3])

# 3. 配置文件与 API Key 校验
from src.config import load_config
cfg_path = pathlib.Path('config.json')
assert cfg_path.is_file(), '缺少 config.json，请先复制 config.example.json 并填入 API Key！'
cfg = load_config(cfg_path)
mode = cfg.get('mode')
print(f'[3/3] 配置加载成功，当前引擎模式: {mode}')

def _looks_placeholder(val: str) -> bool:
    v = (val or '').strip().lower()
    return (not v) or v.startswith(('<', 'your_', 'replace_me', 'placeholder'))

if mode == 'dashscope_live':
    ds = cfg.get('dashscope', {})
    ws = str(ds.get('workspace', '')).strip()
    assert not ws.startswith('<'), 'dashscope.workspace 不能保留占位符，公共账号请改为空字符串 ""！'
    from src.dashscope_live import resolve_dashscope_api_key
    key, src_name = resolve_dashscope_api_key(ds, config_path=cfg_path)
    assert key and not _looks_placeholder(key), '未检测到有效百炼 API Key，请在 config.json 的 dashscope.api_key 中填写！'
    print(f'      百炼 API Key 已就绪 (来源: {src_name}, workspace: {ws or "(公共默认)"})')
else:
    gm = cfg.get('gemini', {})
    from src.gemini_audio import resolve_gemini_api_key
    key, src_name = resolve_gemini_api_key(gm)
    assert key and not _looks_placeholder(key), '未检测到有效 Gemini API Key，请在 config.json 的 gemini.api_key 中填写！'
    print(f'      Gemini API Key 已就绪 (来源: {src_name}, proxy: {gm.get("proxy")})')

print('ALL CHECKS PASSED!')
"@
```

看到 `ALL CHECKS PASSED!` 即表示环境、麦克风与配置全部就绪。

---

## 5. 启动方式

### 方式一：静默后台常驻启动（日常推荐）

- **鼠标操作**：直接双击项目根目录的 `启动语音输入.bat`。
- **PowerShell 命令行启动（AI 助手推荐调用此命令）**：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\launch_detached.ps1
  ```
  - 如需修改配置后重启已有后台实例，加上 `-Restart` 参数：
    ```powershell
    powershell -NoProfile -ExecutionPolicy Bypass -File .\launch_detached.ps1 -Restart
    ```
  - `launch_detached.ps1` 会通过交互式任务计划程序/独立进程在当前桌面会话拉起 `.venv\Scripts\pythonw.exe main.py`，无黑框，且调用终端退出后进程仍持续常驻。

启动成功后，Windows 任务栏右下角系统托盘会出现一个**蓝色麦克风图标**。

### 方式二：前台调试启动（排查问题用）

双击 `调试启动.bat`，或在终端执行：

```powershell
.\.venv\Scripts\python.exe main.py --debug
```

日志会同步输出到终端以及项目根目录的 `voice_input.log`。

---

## 6. 日常使用说明

### 1) 双入口开始与结束录音
- **键盘快捷键（默认右 Alt）**：将光标停在任意聊天框、编辑器或网页输入框中，按一下 **右 Alt** 开始说话，说完再按一下 **右 Alt** 结束并自动粘贴上屏；录音中途按 **Esc** 可直接取消。
- **桌面悬浮入口（光标旁悬浮麦 / 波形条双入口）**：
  - 聚焦输入框时，光标附近会出现轻巧的**悬浮麦克风图标**，左键点击即可开始录音；
  - 录音期间光标旁会显示**实时波形条与动态字幕**，说完直接左键点击波形条同样可以一键结束并上屏。

### 2) 句尾自然口语“总结一下”
- 平时正常说话会保持 **100% 忠实轻润色**（精准标点、去除口癖与口吃、上下文同音纠错、自动落实中途改口，绝不擅自删减内容）。
- 当口述了一段较长内容（超过约 20 字）后，只需在句尾自然加一句 **“总结一下”**、**“把这段话总结一下”** 或 **“提炼一下要点”**：
  - 工具会自动剥离句尾的总结指令本身；
  - 将前文整理成**详细、条理清晰的结构化分点总结**，同时 100% 保留原文中的数字、时间、人名、路径与限制条件。

### 3) 4 页签图形化控制面板
左键点击右下角系统托盘图标（或右键菜单选择 **“打开控制面板...”**），即可打开图形化设置窗口，所有修改保存后即时热生效：
- **`① 引擎与快捷键`**：一键热切换阿里云百炼 / Google Gemini 引擎、修改 API Key / 代理地址、点击录制自定义触发快捷键。
- **`② AI 润色与词典`**：切换润色档位（忠实轻润色 / 全文顺句精简 / 关闭 / 自定义 Prompt）、开关句尾语音总结、管理专属同音替换词典（`phonetic_aliases`）。
- **`③ 麦克风与灵敏度`**：切换输入麦克风设备、实时波形音量自测、微调前端语音活动检测（VAD）与自动增益（AGC）参数。
- **`④ 悬浮字幕外观`**：开关光标跟随、悬浮麦克风按钮、调整字幕字号与透明度。

---

## 7. 配置开机自启（可选）

### 方法 A：添加到 Windows 当前用户“启动”文件夹（最简单，推荐）

在项目根目录运行以下 PowerShell 脚本，自动创建指向 `启动语音输入.bat` 的开机快捷方式：

```powershell
$projectRoot = (Get-Location).Path
$startupDir = [Environment]::GetFolderPath('Startup')
$shortcutPath = Join-Path $startupDir 'OrcaVoiceInput.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = Join-Path $projectRoot '启动语音输入.bat'
$shortcut.WorkingDirectory = $projectRoot
$shortcut.WindowStyle = 7
$shortcut.Description = 'Orca Voice Input Auto-Start'
$shortcut.Save()
Write-Host "已创建开机自启快捷方式: $shortcutPath"
```

如需取消开机自启，删除上述快捷方式文件即可：
```powershell
Remove-Item (Join-Path ([Environment]::GetFolderPath('Startup')) 'OrcaVoiceInput.lnk') -ErrorAction SilentlyContinue
```

### 方法 B：使用 Windows 计划任务开机自启

```powershell
$projectRoot = (Get-Location).Path
$pythonw = Join-Path $projectRoot '.venv\Scripts\pythonw.exe'
$mainPy = Join-Path $projectRoot 'main.py'
$action = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$mainPy`"" -WorkingDirectory $projectRoot
$trigger = New-ScheduledTaskTrigger -AtLogOn
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Days 0) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'OrcaVoiceInputAutoStart' -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Write-Host '已注册登录自启计划任务: OrcaVoiceInputAutoStart'
```

---

## 8. 常见问题排查

| 现象 | 排查与解决方法 |
| --- | --- |
| 报错 `ModuleNotFoundError: No module named 'tkinter'` | 所用 Python 未安装 Tk 组件；请安装官方 Windows Python 3.11/3.12（勾选 `tcl/tk and IDLE`）后重建 `.venv`。 |
| 录音无波形 / 提示无声 | 检查 Windows“设置 -> 隐私和安全性 -> 麦克风”是否允许桌面应用访问，并在控制面板 `③ 麦克风与灵敏度` 中选择正确的麦克风设备。 |
| 百炼连接报 401 / 域名解析失败 | 确认 `dashscope.api_key` 粘贴完整无空格；普通个人账号请确认 `dashscope.workspace` 为空字符串 `""`。 |
| Gemini 模式连接超时 | 确认本地代理已开启，并将 `gemini.proxy` 设为 `"auto"` 或显式填为 `"http://127.0.0.1:<端口>"`。 |
| 悬浮麦或托盘异常 | 运行 `调试启动.bat` 观察控制台日志，或查看项目根目录下的 `voice_input.log`。 |
