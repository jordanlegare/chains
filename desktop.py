"""Local scratchpad backed by the Rust SDK via a private JSON Lines pipe."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import simpledialog, messagebox

ROOT = Path(__file__).resolve().parent


class Scratchpad:
    def __init__(self, root, config):
        self.root = root
        binary = ROOT / "target" / "release" / ("industry.exe" if os.name == "nt" else "industry")
        self.proc = subprocess.Popen(
            [str(binary), "assist", config, "serve"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="utf-8"
        )
        self.timer = None
        self.buttons = []
        self.last = None
        root.title("Chains   /   Writing desk")
        root.geometry("820x460")
        root.minsize(720, 350)
        root.configure(bg="#142534", padx=24, pady=20)
        tk.Label(root, text="CHAINS    /    WRITING DESK", fg="#93e7c8", bg="#142534",
                 font=("TkDefaultFont", 13, "bold")).pack(anchor="w", pady=(0, 14))
        self.editor = tk.Text(root, height=5, wrap="word", undo=True, font=("TkDefaultFont", 16),
                              padx=18, pady=15, bd=0, bg="#fafaf5", fg="#142534")
        self.editor.pack(fill="both", expand=True)
        self.bar = tk.Frame(root, bg="#142534")
        self.bar.pack(fill="x", pady=10)
        self.status = tk.StringVar(value="Type here. Tab accepts the first suggestion.")
        tk.Label(root, textvariable=self.status, bg="#142534", fg="white").pack(anchor="w")
        actions = tk.Frame(root, bg="#142534")
        actions.pack(fill="x", pady=(10, 0))
        for label, action in [("Reject first", self.reject), ("Teach word", self.teach),
                              ("Correct first", self.correct), ("Copy text", self.copy)]:
            tk.Button(actions, text=label, command=action).pack(side="left", padx=(0, 8))
        self.learning = tk.BooleanVar(value=False)
        tk.Checkbutton(actions, text="Learn from selections", variable=self.learning,
                       bg="#142534", fg="white", selectcolor="#142534").pack(side="right")
        self.editor.bind("<KeyRelease>", self.schedule)
        self.editor.bind("<ButtonRelease-1>", self.schedule)
        self.editor.bind("<Tab>", self.tab)
        self.editor.focus_set()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def line(self):
        return self.editor.get("insert linestart", "insert")

    def send(self, **payload):
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            response = json.loads(self.proc.stdout.readline())
            if "error" in response:
                raise ValueError(response["error"])
            return response
        except (ValueError, OSError) as exc:
            self.status.set(f"Check model and configuration. {exc}")
            return None

    def schedule(self, event=None):
        if self.timer:
            self.root.after_cancel(self.timer)
        self.timer = self.root.after(80, self.refresh)

    def refresh(self):
        self.timer = None
        line = self.line()
        response = self.send(line=line)
        if not response:
            return
        self.last = (line, response)
        for button in self.buttons:
            button.destroy()
        self.buttons = []
        for word in response["suggestions"]:
            button = tk.Button(self.bar, text=word, command=lambda w=word: self.accept(w))
            button.pack(side="left", padx=(0, 6))
            self.buttons.append(button)
        info = response["status"]
        self.status.set(f"{info['models']} models    ·    {info['personal']} personal entries    ·    "
                        f"{info['active']} active specialists    ·    Tab to complete")

    def tab(self, event):
        self.refresh()
        if self.buttons:
            self.buttons[0].invoke()
        return "break"

    def accept(self, word):
        if not self.last or self.line() != self.last[0]:
            return self.refresh()
        line, response = self.last
        if self.learning.get():
            self.send(line=line, event="accept", word=word)
        prefix = response["prefix"]
        if prefix:
            self.editor.delete(f"insert - {len(prefix)} chars", "insert")
        self.editor.insert("insert", word + " ")
        self.editor.focus_set()
        self.refresh()

    def reject(self):
        self.refresh()
        if self.last and self.last[0] == self.line() and self.last[1]["suggestions"]:
            self.send(line=self.line(), event="reject", word=self.last[1]["suggestions"][0])
            self.refresh()

    def teach(self):
        self.feedback("manual")

    def correct(self):
        self.feedback("correct")

    def feedback(self, event):
        word = simpledialog.askstring("Local feedback", "Which word did you intend?")
        if word and self.send(line=self.line(), event=event, word=word):
            self.refresh()

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.editor.get("1.0", "end-1c"))

    def close(self):
        if self.editor.get("1.0", "end-1c") and not messagebox.askyesno(
                "Close writing desk", "Discard this scratchpad? Copy any text you want to keep first."):
            return
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Scratchpad(window, sys.argv[1] if len(sys.argv) > 1 else "words-gru.yaml")
    window.mainloop()
