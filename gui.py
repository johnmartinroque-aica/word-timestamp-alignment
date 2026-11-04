"""Desktop window for picking MP3 files or folders and copying their timestamps.

The alignment code is imported on the worker thread because torch takes several
seconds to load and the window should appear immediately.
"""
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

POLL_MS = 50


def expand_selection(selected):
    """Return (files to process, files skipped because their name is a duplicate)."""
    files = []
    for path in selected:
        files.extend(sorted(path.rglob("*.mp3")) if path.is_dir() else [path])

    # Results are keyed by filename, so a repeated name would overwrite an earlier one.
    unique, seen_paths, skipped = {}, set(), []
    for path in files:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        if path.stem in unique:
            skipped.append(path)
        else:
            unique[path.stem] = path
    return list(unique.values()), skipped


class App:
    def __init__(self, root):
        self.root = root
        self.selected = []
        self.results = {}
        self.aligner = None
        self.events = queue.Queue()

        root.title("Word Timestamp Alignment")
        root.geometry("760x640")
        root.minsize(520, 460)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        buttons = ttk.Frame(root, padding=(10, 10, 10, 4))
        buttons.grid(row=0, column=0, sticky="ew")
        ttk.Button(buttons, text="Add files...", command=self.add_files).pack(side="left")
        ttk.Button(buttons, text="Add folder...", command=self.add_folder).pack(side="left", padx=6)
        ttk.Button(buttons, text="Remove selected", command=self.remove_selected).pack(side="left")
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="left", padx=6)

        selection = ttk.Frame(root, padding=(10, 0))
        selection.grid(row=1, column=0, sticky="ew")
        selection.columnconfigure(0, weight=1)
        self.listbox = tk.Listbox(selection, height=6, selectmode="extended")
        self.listbox.grid(row=0, column=0, sticky="ew")
        scrollbar = ttk.Scrollbar(selection, command=self.listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.listbox.configure(yscrollcommand=scrollbar.set)

        actions = ttk.Frame(root, padding=10)
        actions.grid(row=2, column=0, sticky="ew")
        actions.columnconfigure(1, weight=1)
        self.process_button = ttk.Button(actions, text="Process", command=self.process)
        self.process_button.grid(row=0, column=0)
        self.progress = ttk.Progressbar(actions)
        self.progress.grid(row=0, column=1, sticky="ew", padx=10)
        self.copy_button = ttk.Button(actions, text="Copy JSON", command=self.copy, state="disabled")
        self.copy_button.grid(row=0, column=2)
        self.status = ttk.Label(actions, text="Add MP3 files or folders to begin.")
        self.status.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        output = ttk.Frame(root, padding=(10, 0, 10, 10))
        output.grid(row=3, column=0, sticky="nsew")
        output.columnconfigure(0, weight=1)
        output.rowconfigure(0, weight=1)
        self.output = tk.Text(output, wrap="none", state="disabled", font="TkFixedFont")
        self.output.grid(row=0, column=0, sticky="nsew")
        # A disabled Text only takes keyboard focus when given it, and Ctrl+C needs focus.
        self.output.bind("<Button-1>", lambda event: self.output.focus_set())
        scrollbar = ttk.Scrollbar(output, command=self.output.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.output.configure(yscrollcommand=scrollbar.set)

        self.poll_events()

    def add_paths(self, paths):
        for path in map(Path, paths):
            if path not in self.selected:
                self.selected.append(path)
                self.listbox.insert("end", str(path))

    def add_files(self):
        self.add_paths(filedialog.askopenfilenames(filetypes=[("MP3 audio", "*.mp3")]))

    def add_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.add_paths([folder])

    def remove_selected(self):
        for index in reversed(self.listbox.curselection()):
            self.listbox.delete(index)
            del self.selected[index]

    def clear(self):
        self.listbox.delete(0, "end")
        self.selected.clear()

    def process(self):
        files, skipped = expand_selection(self.selected)
        if not files:
            self.status.configure(text="No MP3 files found in your selection.")
            return
        self.results = {}
        self.show_output("")
        self.copy_button.configure(state="disabled")
        self.process_button.configure(state="disabled")
        self.progress.configure(maximum=len(files), value=0)
        threading.Thread(target=self.work, args=(files, skipped), daemon=True).start()

    def work(self, files, skipped):
        """Run on the worker thread; everything touching widgets goes through events."""
        self.send(self.status.configure, text="Loading the model...")
        try:
            from align_words import format_json, load_model, align

            if self.aligner is None:
                self.aligner = load_model()
        except Exception as error:
            self.send(self.finish, [f"Could not load the model: {error}"])
            return

        failures = [f"{path.name}: another selected file has the same name" for path in skipped]
        for index, path in enumerate(files):
            self.send(self.status.configure, text=f"Aligning {index + 1} of {len(files)}: {path.name}")
            try:
                self.results[path.stem] = align(*self.aligner, path)
            except Exception as error:
                failures.append(f"{path.name}: {type(error).__name__}: {error}")
            self.send(self.progress.configure, value=index + 1)
            self.send(self.show_output, format_json(self.results) if self.results else "")
        self.send(self.finish, failures)

    def send(self, function, *args, **kwargs):
        self.events.put(lambda: function(*args, **kwargs))

    def poll_events(self):
        while not self.events.empty():
            self.events.get()()
        self.root.after(POLL_MS, self.poll_events)

    def show_output(self, text):
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    def finish(self, failures):
        self.process_button.configure(state="normal")
        if self.results:
            self.copy_button.configure(state="normal")
        message = f"Done: {len(self.results)} aligned"
        self.status.configure(text=f"{message}, {len(failures)} not processed." if failures else f"{message}.")
        if failures:
            messagebox.showwarning("Some files were not processed", "\n".join(failures))

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.output.get("1.0", "end-1c"))
        self.status.configure(text=f"Copied JSON for {len(self.results)} sentences.")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
