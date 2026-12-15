#!/usr/bin/env python3
"""Simple, decoupled Tkinter front end for texture_to_snapmaker.py.

The converter remains a separate command-line backend. This UI invokes it as a
child process and stores the user's filament inventory in a JSON file under
%APPDATA% on Windows (or ~/.config on other platforms).
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

APP_NAME = "Snapmaker Auto-Painter"
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND = SCRIPT_DIR / "AutoPainter.py"


def app_data_dir() -> Path:
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path = root / "SnapmakerAutoPainter"
    path.mkdir(parents=True, exist_ok=True)
    return path


INVENTORY_PATH = app_data_dir() / "filaments.json"


def load_inventory() -> list[dict[str, str]]:
    if not INVENTORY_PATH.exists():
        return []
    try:
        data = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        items = data.get("filaments", []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ValueError("The inventory must contain a filaments list.")
        valid = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            color = str(item.get("hex", item.get("color", ""))).strip().upper()
            if name and len(color) == 7 and color.startswith("#"):
                try:
                    int(color[1:], 16)
                except ValueError:
                    continue
                valid.append({
                    "name": name,
                    "brand": str(item.get("brand", "")).strip(),
                    "material": str(item.get("material", "PLA")).strip() or "PLA",
                    "hex": color,
                })
        return valid
    except Exception as exc:
        messagebox.showerror(APP_NAME, f"Could not read filament inventory:\n{exc}\n\nThe inventory file is:\n{INVENTORY_PATH}")
        return []


def save_inventory(items: list[dict[str, str]]) -> None:
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = INVENTORY_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps({"version": 1, "filaments": items}, indent=2), encoding="utf-8")
    temp.replace(INVENTORY_PATH)


class FilamentDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, title: str, initial: dict[str, str] | None = None):
        super().__init__(parent)
        self.title(title)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        initial = initial or {}
        self.result: dict[str, str] | None = None
        self.name_var = tk.StringVar(value=initial.get("name", ""))
        self.brand_var = tk.StringVar(value=initial.get("brand", ""))
        self.material_var = tk.StringVar(value=initial.get("material", "PLA"))
        self.hex_var = tk.StringVar(value=initial.get("hex", "#FFFFFF"))

        body = ttk.Frame(self, padding=14)
        body.grid(sticky="nsew")
        fields = [("Filament name", self.name_var), ("Brand (optional)", self.brand_var), ("Material", self.material_var)]
        for row, (label, var) in enumerate(fields):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(body, textvariable=var, width=28).grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Label(body, text="Color (HEX)").grid(row=3, column=0, sticky="w", pady=4)
        color_row = ttk.Frame(body)
        color_row.grid(row=3, column=1, sticky="ew", pady=4)
        ttk.Entry(color_row, textvariable=self.hex_var, width=13).pack(side="left")
        ttk.Button(color_row, text="Choose…", command=self.pick_color).pack(side="left", padx=(6, 0))
        buttons = ttk.Frame(body)
        buttons.grid(row=4, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(buttons, text="Save", command=self.accept).pack(side="right")
        self.bind("<Return>", lambda _e: self.accept())
        self.bind("<Escape>", lambda _e: self.destroy())
        self.wait_visibility()
        self.focus_force()

    def pick_color(self) -> None:
        chosen = colorchooser.askcolor(self.hex_var.get(), parent=self)
        if chosen and chosen[1]:
            self.hex_var.set(chosen[1].upper())

    def accept(self) -> None:
        name = self.name_var.get().strip()
        hex_color = self.hex_var.get().strip().upper()
        if not name:
            messagebox.showwarning(APP_NAME, "Enter a filament name.", parent=self)
            return
        if len(hex_color) != 7 or not hex_color.startswith("#"):
            messagebox.showwarning(APP_NAME, "Enter a HEX color such as #FFFFFF.", parent=self)
            return
        try:
            int(hex_color[1:], 16)
        except ValueError:
            messagebox.showwarning(APP_NAME, "That HEX color is not valid.", parent=self)
            return
        self.result = {
            "name": name,
            "brand": self.brand_var.get().strip(),
            "material": self.material_var.get().strip() or "PLA",
            "hex": hex_color,
        }
        self.destroy()


class InventoryWindow(tk.Toplevel):
    def __init__(self, parent: "MainWindow"):
        super().__init__(parent)
        self.parent_app = parent
        self.title("Filament inventory")
        self.geometry("650x390")
        self.minsize(540, 300)
        self.transient(parent)
        wrapper = ttk.Frame(self, padding=12)
        wrapper.pack(fill="both", expand=True)
        columns = ("name", "brand", "material", "hex")
        self.tree = ttk.Treeview(wrapper, columns=columns, show="headings", selectmode="browse")
        for col, title, width in [
            ("name", "Filament", 210), ("brand", "Brand", 140),
            ("material", "Material", 100), ("hex", "Color", 100),
        ]:
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", lambda _e: self.edit_item())
        bar = ttk.Frame(wrapper)
        bar.pack(fill="x", pady=(10, 0))
        ttk.Button(bar, text="Add", command=self.add_item).pack(side="left")
        ttk.Button(bar, text="Edit", command=self.edit_item).pack(side="left", padx=6)
        ttk.Button(bar, text="Remove", command=self.remove_item).pack(side="left")
        ttk.Button(bar, text="Done", command=self.destroy).pack(side="right")
        ttk.Label(wrapper, text=f"Saved locally: {INVENTORY_PATH}", foreground="#666666").pack(anchor="w", pady=(8, 0))
        self.refresh()

    def refresh(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, spool in enumerate(self.parent_app.inventory):
            self.tree.insert("", "end", iid=str(index), values=(spool["name"], spool["brand"], spool["material"], spool["hex"]))
        self.parent_app.update_inventory_label()

    def selected_index(self) -> int | None:
        selected = self.tree.selection()
        return int(selected[0]) if selected else None

    def add_item(self) -> None:
        dialog = FilamentDialog(self, "Add filament")
        self.wait_window(dialog)
        if dialog.result:
            self.parent_app.inventory.append(dialog.result)
            self.parent_app.persist_inventory()
            self.refresh()

    def edit_item(self) -> None:
        index = self.selected_index()
        if index is None:
            return
        dialog = FilamentDialog(self, "Edit filament", self.parent_app.inventory[index])
        self.wait_window(dialog)
        if dialog.result:
            self.parent_app.inventory[index] = dialog.result
            self.parent_app.persist_inventory()
            self.refresh()

    def remove_item(self) -> None:
        index = self.selected_index()
        if index is None:
            return
        spool = self.parent_app.inventory[index]
        if messagebox.askyesno(APP_NAME, f"Remove {spool['name']} from your inventory?", parent=self):
            del self.parent_app.inventory[index]
            self.parent_app.persist_inventory()
            self.refresh()


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("760x690")
        self.minsize(680, 600)
        self.inventory = load_inventory()
        self.event_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.texture_var = tk.StringVar()
        self.projection_var = tk.StringVar(value="auto")
        self.palette_mode = tk.StringVar(value="inventory")
        self.count_var = tk.IntVar(value=4)
        self.mixes_var = tk.BooleanVar(value=True)
        self.scale_var = tk.StringVar(value="1.0")
        self.status_var = tk.StringVar(value="Select a model to begin.")

        self.build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def build(self) -> None:
        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Snapmaker Auto-Painter", font=("Segoe UI", 17, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Convert textured or colored 3D models into painted Snapmaker Orca 3MF projects.\nThis project is not affiliated with nor endorsed by Snapmaker.\nUpdates: https://github.com/TheLastMillennial/SnapmakerAutoPainter", foreground="#666666").pack(anchor="w", pady=(2, 12))

        files = ttk.LabelFrame(outer, text="Model", padding=10)
        files.pack(fill="x")
        self.path_row(files, "Input model", self.input_var, self.browse_input)
        self.path_row(files, "Output 3MF", self.output_var, self.browse_output)
        self.path_row(files, "Texture (optional)", self.texture_var, self.browse_texture)

        options = ttk.LabelFrame(outer, text="Colors", padding=10)
        options.pack(fill="x", pady=(10, 0))
        line1 = ttk.Frame(options)
        line1.pack(fill="x")
        ttk.Radiobutton(line1, text="Automatically select from filament inventory", variable=self.palette_mode, value="inventory").pack(side="left")
        ttk.Radiobutton(line1, text="Recommend new colors", variable=self.palette_mode, value="recommend").pack(side="left", padx=(18, 0))
        line2 = ttk.Frame(options)
        line2.pack(fill="x", pady=(8, 0))
        ttk.Label(line2, text="Physical filaments:").pack(side="left")
        self.count_spin = ttk.Spinbox(line2, from_=1, to=4, width=5, textvariable=self.count_var)
        self.count_spin.pack(side="left", padx=(6, 12))
        ttk.Checkbutton(line2, text="Generate color mixing combinations", variable=self.mixes_var).pack(side="left")
        ttk.Button(line2, text="Manage filament inventory…", command=self.manage_inventory).pack(side="right")
        self.inventory_label = ttk.Label(options, text="", foreground="#666666")
        self.inventory_label.pack(anchor="w", pady=(7, 0))

        extra = ttk.LabelFrame(outer, text="Texture and size", padding=10)
        extra.pack(fill="x", pady=(10, 0))
        row = ttk.Frame(extra)
        row.pack(fill="x")
        ttk.Label(row, text="Projection:").pack(side="left")
        ttk.Combobox(row, textvariable=self.projection_var, values=("auto", "xy", "xz", "yz"), width=8, state="readonly").pack(side="left", padx=(6, 18))
        ttk.Label(row, text="Scale:").pack(side="left")
        ttk.Entry(row, textvariable=self.scale_var, width=8).pack(side="left", padx=6)
        ttk.Label(row, text="(1.0 = original size)", foreground="#666666").pack(side="left")

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(12, 8))
        self.convert_button = ttk.Button(actions, text="Convert to 3MF", command=self.start_conversion)
        self.convert_button.pack(side="left")
        ttk.Button(actions, text="Open output folder", command=self.open_output_folder).pack(side="left", padx=8)
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=160)
        self.progress.pack(side="right")
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w")

        log_frame = ttk.LabelFrame(outer, text="Conversion log", padding=6)
        log_frame.pack(fill="both", expand=True, pady=(8, 0))
        self.log = tk.Text(log_frame, height=11, wrap="word", state="disabled", font=("Consolas", 9))
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.update_inventory_label()
        if not BACKEND.is_file():
            self.append_log(f"ERROR: Converter not found next to the UI: {BACKEND}")
            self.convert_button.configure(state="disabled")

    def path_row(self, parent: ttk.Frame, label: str, var: tk.StringVar, browse_command) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label, width=21).pack(side="left")
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse…", command=browse_command).pack(side="left", padx=(6, 0))

    def browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select 3D model",
            filetypes=[("3D models", "*.3mf *.glb *.gltf *.obj *.ply *.stl *.3ds *.dae"), ("All files", "*.*")],
        )
        if path:
            self.input_var.set(path)
            p = Path(path)
            self.output_var.set(str(p.with_name(p.stem + "_snapmaker_painted.3mf")))

    def browse_output(self) -> None:
        initial = self.output_var.get() or "painted_model.3mf"
        path = filedialog.asksaveasfilename(
            title="Save painted 3MF", defaultextension=".3mf", initialfile=Path(initial).name,
            filetypes=[("3MF project", "*.3mf")],
        )
        if path:
            self.output_var.set(path)

    def browse_texture(self) -> None:
        path = filedialog.askopenfilename(
            title="Select texture image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")],
        )
        if path:
            self.texture_var.set(path)

    def manage_inventory(self) -> None:
        InventoryWindow(self)

    def persist_inventory(self) -> None:
        try:
            save_inventory(self.inventory)
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not save filament inventory:\n{exc}")

    def update_inventory_label(self) -> None:
        count = len(self.inventory)
        self.inventory_label.configure(text=f"{count} filament(s) saved · inventory stored at {INVENTORY_PATH}")
        if count == 0 and self.palette_mode.get() == "inventory":
            self.status_var.set("Add your filament colors using Manage filaments before converting.")

    def append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def command_for_conversion(self) -> list[str]:
        source = Path(self.input_var.get().strip().strip('"')).expanduser()
        if not source.is_file():
            raise ValueError("Choose an existing input model file.")
        if source.suffix.lower() not in {".3mf", ".glb", ".gltf", ".obj", ".ply", ".stl", ".3ds", ".dae"}:
            raise ValueError("That model file type is not in the supported file list.")
        output_text = self.output_var.get().strip().strip('"')
        output = Path(output_text).expanduser() if output_text else source.with_name(source.stem + "_snapmaker_painted.3mf")
        if output.suffix.lower() != ".3mf":
            raise ValueError("The output filename must end in .3mf.")
        try:
            scale = float(self.scale_var.get())
        except ValueError as exc:
            raise ValueError("Scale must be a number, such as 1.0 or 0.1.") from exc
        if scale <= 0:
            raise ValueError("Scale must be greater than zero.")
        try:
            count = int(self.count_var.get())
        except Exception as exc:
            raise ValueError("Physical filament count must be between 1 and 4.") from exc
        if not 1 <= count <= 4:
            raise ValueError("Physical filament count must be between 1 and 4.")

        cmd = [sys.executable, "-u", str(BACKEND), str(source), "--no-prompt", "--scale", str(scale),
               "--projection", self.projection_var.get(), "--max-mixes", "18", "-o", str(output)]
        texture = self.texture_var.get().strip().strip('"')
        if texture:
            if not Path(texture).expanduser().is_file():
                raise ValueError("The selected external texture image does not exist.")
            cmd.extend(["--texture", texture])
        if self.mixes_var.get():
            pass
        else:
            cmd.append("--no-mixes")
        if self.palette_mode.get() == "inventory":
            if not self.inventory:
                raise ValueError("Your filament inventory is empty. Click Manage filaments and add your spools first.")
            unique_colors = {item["hex"].upper() for item in self.inventory}
            if count > len(unique_colors):
                raise ValueError(
                    f"You have {len(unique_colors)} unique filament color(s) saved. "
                    f"Choose {len(unique_colors)} or fewer physical filaments, or add more colors."
                )
            save_inventory(self.inventory)
            cmd.extend(["--filament-library", str(INVENTORY_PATH), "--inventory-count", str(count)])
        else:
            cmd.extend(["--num-colors", str(count)])
        return cmd

    def start_conversion(self) -> None:
        if self.process is not None:
            return
        try:
            command = self.command_for_conversion()
        except Exception as exc:
            messagebox.showwarning(APP_NAME, str(exc), parent=self)
            return
        output_path = command[command.index("-o") + 1]
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.append_log("Running converter:")
        self.append_log(subprocess.list2cmdline(command))
        self.status_var.set("Converting model…")
        self.convert_button.configure(state="disabled")
        self.progress.start(12)
        try:
            self.process = subprocess.Popen(
                command, cwd=str(SCRIPT_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except Exception as exc:
            self.process = None
            self.progress.stop()
            self.convert_button.configure(state="normal")
            messagebox.showerror(APP_NAME, f"Could not start converter:\n{exc}", parent=self)
            return

        def read_output() -> None:
            assert self.process is not None and self.process.stdout is not None
            for line in self.process.stdout:
                self.event_queue.put(("line", line.rstrip("\r\n")))
            code = self.process.wait()
            self.event_queue.put(("done", (code, output_path)))

        threading.Thread(target=read_output, daemon=True).start()
        self.after(100, self.poll_process)

    def poll_process(self) -> None:
        try:
            while True:
                kind, data = self.event_queue.get_nowait()
                if kind == "line":
                    self.append_log(str(data))
                elif kind == "done":
                    code, output_path = data  # type: ignore[misc]
                    self.process = None
                    self.progress.stop()
                    self.convert_button.configure(state="normal")
                    if code == 0:
                        self.status_var.set(f"Finished: {output_path}")
                        self.append_log("Conversion completed successfully.")
                        messagebox.showinfo(APP_NAME, f"Painted 3MF created:\n{output_path}", parent=self)
                    else:
                        self.status_var.set("Conversion failed. See the log for details.")
                        messagebox.showerror(APP_NAME, "Conversion failed. See the conversion log for details.", parent=self)
        except queue.Empty:
            pass
        if self.process is not None:
            self.after(100, self.poll_process)

    def open_output_folder(self) -> None:
        value = self.output_var.get().strip().strip('"')
        folder = Path(value).expanduser().parent if value else Path.home()
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not open folder:\n{exc}")

    def on_close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno(APP_NAME, "A conversion is running. Close the UI anyway?", parent=self):
                return
            self.process.terminate()
        self.destroy()


if __name__ == "__main__":
    MainWindow().mainloop()
