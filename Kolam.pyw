import os
import subprocess
import sys
import tkinter as tk

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHONW = os.path.join(ROOT_DIR, ".venv", "Scripts", "pythonw.exe")
PYTHON_EXE = VENV_PYTHONW if os.path.exists(VENV_PYTHONW) else sys.executable


def launch_module(module_name: str) -> None:
    subprocess.Popen([PYTHON_EXE, "-m", module_name], cwd=ROOT_DIR)


def launch_both() -> None:
    launch_module("kolam_bot.ui.app")
    launch_module("kolam_guide.ui.app")


def main() -> None:
    root = tk.Tk()
    root.title("Kolam Launcher")
    root.geometry("460x320")
    root.resizable(False, False)
    root.configure(bg="#0F131C")

    tk.Label(
        root,
        text="Kolam",
        font=("Segoe UI", 24, "bold"),
        fg="#F5B700",
        bg="#0F131C",
    ).pack(pady=(22, 2))

    tk.Label(
        root,
        text="Vision-Guided Kolam Guide & Autonomous Bot Simulator",
        font=("Segoe UI", 10),
        fg="#AFBACE",
        bg="#0F131C",
    ).pack(pady=(0, 22))

    btn_cfg = {
        "font": ("Segoe UI", 11, "bold"),
        "width": 34,
        "height": 2,
        "bd": 0,
        "cursor": "hand2",
    }

    tk.Button(
        root,
        text="Launch Kolam-Drawing Bot Simulator",
        bg="#F5B700",
        fg="#0F131C",
        activebackground="#FFD147",
        command=lambda: launch_module("kolam_bot.ui.app"),
        **btn_cfg,
    ).pack(pady=6)

    tk.Button(
        root,
        text="Launch Step-by-Step Kolam Guide",
        bg="#1A2130",
        fg="#00D4FF",
        activebackground="#263147",
        activeforeground="#00D4FF",
        command=lambda: launch_module("kolam_guide.ui.app"),
        **btn_cfg,
    ).pack(pady=6)

    tk.Button(
        root,
        text="Launch Both Apps",
        bg="#1A2130",
        fg="#4ADE80",
        activebackground="#263147",
        activeforeground="#4ADE80",
        command=launch_both,
        **btn_cfg,
    ).pack(pady=6)

    root.mainloop()


if __name__ == "__main__":
    main()
