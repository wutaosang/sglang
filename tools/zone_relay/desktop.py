"""Desktop interface for the Git-based zone relay."""

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from urllib.parse import urlsplit

from relay import CASE_NAME, RelayError, list_cases, publish_case, pull_case

PHASES = {"提交诊断材料": "report", "回复分析或补丁": "reply", "回传验证结果": "verify"}
CONFIG = (
    Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config")
    / "ZoneRelay"
    / "settings.json"
)


def read_remote():
    try:
        remote = json.loads(CONFIG.read_text(encoding="utf-8"))["remote"]
        return remote if isinstance(remote, str) else ""
    except (OSError, ValueError, KeyError, TypeError):
        return ""


class Desktop(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=20)
        self.root = root
        self.remote = tk.StringVar(value=read_remote())
        self.case = tk.StringVar()
        self.phase = tk.StringVar(value=next(iter(PHASES)))
        self.source = tk.StringVar()
        self.base = tk.StringVar()
        self.status = tk.StringVar(value="填写中转仓库地址后可刷新任务列表。")
        self.attachments = []
        self.last_export = None
        self.busy = False
        self.results = queue.Queue()

        root.title("跨区排障中转")
        root.geometry("880x675")
        root.minsize(680, 575)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.pack(fill="both", expand=True)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(4, weight=1)

        ttk.Label(self, text="中转仓库").grid(row=0, column=0, sticky="w", padx=(0, 12))
        ttk.Entry(self, textvariable=self.remote).grid(row=0, column=1, sticky="ew")
        self.refresh_button = ttk.Button(self, text="刷新任务", command=self.refresh)
        self.refresh_button.grid(row=0, column=2, padx=(8, 0))

        ttk.Label(self, text="任务名称").grid(row=1, column=0, sticky="w")
        self.case_box = ttk.Combobox(self, textvariable=self.case)
        self.case_box.grid(row=1, column=1, sticky="ew", pady=8)
        self.pull_button = ttk.Button(self, text="下载任务", command=self.download)
        self.pull_button.grid(row=1, column=2, padx=(8, 0))

        ttk.Separator(self).grid(row=2, columnspan=3, sticky="ew", pady=(3, 12))
        ttk.Label(self, text="发布阶段").grid(row=3, column=0, sticky="w")
        phase_box = ttk.Combobox(
            self, state="readonly", textvariable=self.phase, values=tuple(PHASES)
        )
        phase_box.grid(row=3, column=1, sticky="ew")
        phase_box.bind("<<ComboboxSelected>>", self.update_phase)

        ttk.Label(self, text="说明").grid(row=4, column=0, sticky="nw", pady=(10, 0))
        note_frame = ttk.Frame(self)
        note_frame.grid(row=4, column=1, columnspan=2, sticky="nsew", pady=10)
        self.note = tk.Text(
            note_frame, wrap="word", height=8, undo=True, padx=8, pady=8
        )
        scroll = ttk.Scrollbar(note_frame, command=self.note.yview)
        self.note.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.note.pack(side="left", fill="both", expand=True)

        ttk.Label(self, text="附件").grid(row=5, column=0, sticky="nw")
        self.files = tk.Listbox(self, height=4, selectmode="extended")
        self.files.grid(row=5, column=1, sticky="ew")
        file_actions = ttk.Frame(self)
        file_actions.grid(row=5, column=2, sticky="n", padx=(8, 0))
        ttk.Button(file_actions, text="添加文件", command=self.add_files).pack(fill="x")
        ttk.Button(file_actions, text="移除选中", command=self.remove_files).pack(
            fill="x", pady=(6, 0)
        )

        self.patch_fields = ttk.LabelFrame(
            self, text="从本地提交生成补丁（可选）", padding=8
        )
        self.patch_fields.grid(row=6, columnspan=3, sticky="ew", pady=(10, 0))
        self.patch_fields.columnconfigure(1, weight=1)
        ttk.Label(self.patch_fields, text="源码目录").grid(row=0, column=0, padx=(0, 8))
        ttk.Entry(self.patch_fields, textvariable=self.source).grid(
            row=0, column=1, sticky="ew"
        )
        ttk.Button(self.patch_fields, text="选择目录", command=self.choose_source).grid(
            row=0, column=2, padx=(8, 0)
        )
        ttk.Label(self.patch_fields, text="基线提交").grid(row=1, column=0, padx=(0, 8))
        ttk.Entry(self.patch_fields, textvariable=self.base).grid(
            row=1, column=1, sticky="ew", pady=(8, 0)
        )
        self.update_phase()

        actions = ttk.Frame(self)
        actions.grid(row=7, columnspan=3, sticky="ew", pady=(14, 8))
        self.open_button = ttk.Button(
            actions, text="打开下载目录", command=self.open_export, state="disabled"
        )
        self.open_button.pack(side="left")
        self.publish_button = ttk.Button(
            actions, text="发布到中转仓库", command=self.publish
        )
        self.publish_button.pack(side="right")
        ttk.Label(self, textvariable=self.status, wraplength=620).grid(
            row=8, columnspan=3, sticky="w"
        )

    def update_phase(self, _event=None):
        if PHASES[self.phase.get()] == "reply":
            self.patch_fields.grid()
        else:
            self.patch_fields.grid_remove()

    def choose_source(self):
        path = filedialog.askdirectory(parent=self.root, title="选择蓝区源码目录")
        if path:
            self.source.set(path)

    def add_files(self):
        for name in filedialog.askopenfilenames(parent=self.root, title="选择附件"):
            path = Path(name)
            if path not in self.attachments:
                self.attachments.append(path)
                self.files.insert("end", str(path))

    def remove_files(self):
        for index in reversed(self.files.curselection()):
            del self.attachments[index]
            self.files.delete(index)

    def connection(self, require_case=True):
        remote = self.remote.get().strip()
        case = self.case.get().strip()
        if not remote:
            raise RelayError("请填写中转仓库地址。")
        if remote.lower().startswith(("https://", "http://")):
            url = urlsplit(remote)
            if url.username or url.password or url.query or url.fragment:
                raise RelayError("请使用仓库地址，并通过 Git 凭据管理器登录。")
        if require_case and not CASE_NAME.fullmatch(case):
            raise RelayError(
                "任务名须以小写英文字母或数字开头，可使用小写字母、数字和连字符，最长 63 字符。"
            )
        return remote, case

    def start(self, status, remote, operation, complete):
        if self.busy:
            return
        self.busy = True
        self.status.set(status)
        for button in (self.refresh_button, self.pull_button, self.publish_button):
            button.state(["disabled"])

        def work():
            try:
                result = operation()
            except (RelayError, OSError, ValueError) as error:
                self.results.put((None, str(error)))
                return
            try:
                CONFIG.parent.mkdir(parents=True, exist_ok=True)
                CONFIG.write_text(json.dumps({"remote": remote}), encoding="utf-8")
            except OSError:
                self.results.put((result, None, "仓库地址未能保存。"))
            else:
                self.results.put((result, None))

        threading.Thread(target=work, daemon=True).start()
        self.after(50, self.finish, complete)

    def finish(self, complete):
        try:
            result, error, *warnings = self.results.get_nowait()
        except queue.Empty:
            self.after(50, self.finish, complete)
            return
        self.busy = False
        for button in (self.refresh_button, self.pull_button, self.publish_button):
            button.state(["!disabled"])
        if error is not None:
            self.status.set("操作失败。")
            self.error(error)
        else:
            complete(result)
            if warnings:
                self.status.set(f"{self.status.get()} {warnings[0]}")

    def refresh(self):
        try:
            remote, _ = self.connection(require_case=False)
        except (RelayError, ValueError) as error:
            self.error(error)
            return

        def refreshed(cases):
            self.case_box.configure(values=cases)
            self.status.set(f"已找到 {len(cases)} 个任务。可在任务名称中输入新任务。")

        self.start("正在读取任务列表…", remote, lambda: list_cases(remote), refreshed)

    def publish(self):
        try:
            remote, case = self.connection()
            phase = PHASES[self.phase.get()]
            note = self.note.get("1.0", "end-1c")
            base = self.base.get().strip() if phase == "reply" else ""
            source = self.source.get().strip()
            if not note.strip():
                raise RelayError("请填写说明。")
            if base and not source:
                raise RelayError("生成补丁时请选择源码目录。")
        except (RelayError, ValueError) as error:
            self.error(error)
            return
        attachments = tuple(self.attachments)
        self.start(
            "正在发布…",
            remote,
            lambda: publish_case(
                remote,
                case,
                phase,
                note,
                attachments,
                base,
                Path(source) if base else None,
            ),
            lambda entry: self.status.set(f"已发布 {case}/{entry}。"),
        )

    def download(self):
        try:
            remote, case = self.connection()
        except (RelayError, ValueError) as error:
            self.error(error)
            return
        parent = filedialog.askdirectory(parent=self.root, title="选择下载位置")
        if not parent:
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        destination = Path(parent) / f"{case}-{stamp}"

        def downloaded(count):
            self.last_export = destination
            self.open_button.state(["!disabled"])
            self.status.set(f"已下载 {count} 条记录到 {destination}")

        self.start(
            "正在下载任务…",
            remote,
            lambda: pull_case(remote, case, destination),
            downloaded,
        )

    def open_export(self):
        try:
            if os.name == "nt":
                os.startfile(self.last_export)
            else:
                command = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([command, str(self.last_export)])
        except OSError as error:
            self.error(error)

    def error(self, error):
        messagebox.showerror("跨区排障中转", str(error), parent=self.root)

    def close(self):
        if not self.busy:
            self.root.destroy()


def main():
    root = tk.Tk()
    Desktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
