# 黄区和蓝区排障中转

两区都能访问同一个经公司批准的 GitHub 中转仓库时，可以用这个工具交接诊断材料、代码补丁和黄区的验证结果。黄区继续负责实际运行，蓝区 Codex 在自己的源码副本里分析和修改。每个任务对应中转仓库中的 `zone-relay/<任务名>` 分支。先发 `report`，再交替发 `reply` 和 `verify`，目录编号按提交顺序递增。

## 桌面版

Windows x64 可以直接运行 `dist/ZoneRelay.exe`，需要已安装 Git。也可以用带 Tk 的 Python 3.10+ 在脚本目录运行 `python desktop.py`。

1. 粘贴中转仓库地址，点击「刷新任务」。成功连接后，应用会在本机记住这个地址。凭据由 Git 管理。使用 SSH 时，先在终端确认能连接仓库，并让 Git 可以使用已解锁的密钥。
2. 填写或选择任务名，选择当前发布阶段，写说明并添加需要的附件。回复阶段可选填源码目录和基线提交，生成从基线到 `HEAD` 的补丁。点击「发布到中转仓库」。
3. 另一侧选择同一个任务，点击「下载任务」并选择保存位置。应用会新建带时间戳的目录。下载完成后可从界面打开目录。

从源码重新打包时，在 Windows x64 上安装 `uv`，然后从仓库根目录运行下面的 PowerShell 命令。可执行文件会生成到 `tools/zone_relay/dist`。

```powershell
$relayBuild = Join-Path ([System.IO.Path]::GetTempPath()) ('zone-relay-' + [guid]::NewGuid().ToString('N'))
uvx --from pyinstaller==6.22.3 pyinstaller --noconfirm --onefile --windowed --name ZoneRelay --distpath tools/zone_relay/dist --workpath (Join-Path $relayBuild 'work') --specpath $relayBuild tools/zone_relay/desktop.py
```

## 命令行版

### 准备

- 两区分别准备 Python 3.10+、Git、这份脚本，以及中转仓库的读写权限。脚本通过 Git 使用各区自己的凭据。用 Git 全局配置或 `GIT_AUTHOR_*`、`GIT_COMMITTER_*` 环境变量设置提交身份。
- 使用双方都能访问的专用私有仓库。发布前按公司规定检查准备上传的日志、配置片段、补丁和数据。Git 会保留历史，上传前先脱敏。
- 把下列示例中的仓库地址和文件名替换成实际值。从脚本目录运行示例，或把 `relay.py` 换成它的路径。

### 跑一轮

1. **黄区提交诊断材料。** 在 `report.md` 中记录源码仓库、完整 commit SHA、运行环境、复现步骤、预期和实际现象。可重复使用 `--attach` 添加已检查的文件。

   ```sh
   python relay.py --remote git@github.com:ORG/RELAY.git publish startup-oom report --note report.md --attach startup.log
   ```

2. **蓝区拉取并分析。** `--out` 指定一个尚不存在的目录。把导出目录交给蓝区 Codex，它可以在同一代码版本上定位问题和提交修复。`reply.md` 中写明分析结论和黄区需要执行的验证。若代码走正常 PR，将链接和 commit SHA 写进 `reply.md` 即可。若通过中转仓库交付补丁，在蓝区提交修改后，用 `--source` 指定源码副本，用 `--patch-from` 指定补丁基线。

   ```sh
   python relay.py --remote git@github.com:ORG/RELAY.git pull startup-oom --out blue-input
   python relay.py --remote git@github.com:ORG/RELAY.git publish startup-oom reply --note reply.md --source /path/to/source --patch-from BASE_SHA
   ```

   `--patch-from` 打包基线到源码副本 `HEAD` 的净改动，只包含已提交的文件。只有分析意见或 PR 链接时，省略 `--source` 和 `--patch-from`。

3. **黄区拉取并验证。** 先阅读回复。在黄区源码副本中检出 `patch-base.txt` 记录的基线，再检查和应用 `change.patch`。如果通过 PR 交付，检出回复中指定的提交。

   ```sh
   python relay.py --remote git@github.com:ORG/RELAY.git pull startup-oom --out yellow-input
   git -C /path/to/source apply --check /absolute/path/yellow-input/000002-reply/change.patch
   git -C /path/to/source apply /absolute/path/yellow-input/000002-reply/change.patch
   ```

   按回复里的命令验证，将被测基线与补丁或提交、测试命令、退出码和实际结果记入 `verify.md`。验证失败时，可以继续追加一轮 `reply` 和 `verify`。

   ```sh
   python relay.py --remote git@github.com:ORG/RELAY.git publish startup-oom verify --note verify.md --attach verification.log
   ```

4. **蓝区查看验证结果。**

   ```sh
   python relay.py --remote git@github.com:ORG/RELAY.git pull startup-oom --out blue-verification
   ```

发布和拉取在临时 Git 仓库里操作。拉取只导出文件，补丁应用和测试由各区的操作者或 agent 执行。发布使用普通 Git push，冲突时先拉取最新状态，确认是否已经有对应阶段的回复或验证。
