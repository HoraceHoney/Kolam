"""Interactive Tkinter desktop application for step-by-step Kolam drawing."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from kolam_guide.narrator import DrawingStep, build_drawing_steps
from kolam_guide.vision import KolamAnalysis, KolamStroke, PulliDot, analyze_kolam_image
from kolam_guide.vision.samples import SAMPLE_GENERATORS
from kolam_guide.voice import VoiceCoach


def _interpolate_polyline(points: list[tuple[float, float]], progress: float) -> list[tuple[float, float]]:
    """Return the sub-polyline up to normalized progress in [0.0, 1.0]."""
    if len(points) < 2 or progress <= 0.0:
        return [points[0]] if points else []
    if progress >= 1.0:
        return list(points)

    seg_lengths = [
        math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    ]
    total = sum(seg_lengths)
    if total <= 1e-6:
        return list(points)

    target = total * progress
    acc = 0.0
    out = [points[0]]
    for i, slen in enumerate(seg_lengths):
        if acc + slen >= target:
            frac = (target - acc) / max(slen, 1e-6)
            x = points[i][0] + frac * (points[i + 1][0] - points[i][0])
            y = points[i][1] + frac * (points[i + 1][1] - points[i][1])
            out.append((x, y))
            break
        out.append(points[i + 1])
        acc += slen
    return out


class KolamGuideApp:
    """Main Tkinter window for loading Kolam images and stepping through with voice."""

    CANVAS_W = 680
    CANVAS_H = 620

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Kolam Step-by-Step Guide (Dots, Path & Voice)")
        self.root.configure(bg="#1A1B22")
        self.root.geometry("1120x720")

        self.voice = VoiceCoach()
        self.api_key: str = os.environ.get("GEMINI_API_KEY", "").strip()
        self.force_invert: bool | None = None
        self.current_source: str | Path | np.ndarray | None = None

        self.analysis: KolamAnalysis | None = None
        self.steps: list[DrawingStep] = []
        self.current_step_idx: int = 0
        self.anim_progress: float = 0.0
        self.is_playing: bool = False
        self.bg_photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Load the first built-in sample on startup
        first_sample = next(iter(SAMPLE_GENERATORS))
        self.sample_var.set(first_sample)
        self._load_sample(first_sample)
        self._tick_animation()

    def _build_ui(self) -> None:
        # Top toolbar
        toolbar = tk.Frame(self.root, bg="#252732", pady=8, padx=10)
        toolbar.pack(fill=tk.X)

        btn_style = {"bg": "#363949", "fg": "#F4F4F0", "relief": tk.FLAT, "padx": 10, "pady": 5}
        tk.Button(toolbar, text="Open Image...", command=self._open_image, **btn_style).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(toolbar, text="Sample:", bg="#252732", fg="#C8CAD4").pack(side=tk.LEFT)
        self.sample_var = tk.StringVar()
        sample_menu = ttk.Combobox(
            toolbar,
            textvariable=self.sample_var,
            values=list(SAMPLE_GENERATORS.keys()),
            state="readonly",
            width=18,
        )
        sample_menu.pack(side=tk.LEFT, padx=(4, 10))
        sample_menu.bind("<<ComboboxSelected>>", lambda _e: self._load_sample(self.sample_var.get()))

        tk.Button(toolbar, text="Invert Polarity", command=self._toggle_invert, **btn_style).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="AI Vision Key...", command=self._prompt_api_key, **btn_style).pack(side=tk.LEFT, padx=4)

        self.mute_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            toolbar,
            text="Mute Voice",
            variable=self.mute_var,
            command=lambda: self.voice.set_muted(self.mute_var.get()),
            bg="#252732",
            fg="#F4F4F0",
            selectcolor="#1A1B22",
            activebackground="#252732",
            activeforeground="#F4F4F0",
        ).pack(side=tk.RIGHT, padx=6)

        self.ai_status_lbl = tk.Label(
            toolbar,
            text="AI: Active" if self.api_key else "AI: Offline CV",
            bg="#252732",
            fg="#7CE38B" if self.api_key else "#A0A4B8",
            padx=8,
        )
        self.ai_status_lbl.pack(side=tk.RIGHT)

        # Main split area
        main_frame = tk.Frame(self.root, bg="#1A1B22", padx=10, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left canvas
        self.canvas = tk.Canvas(
            main_frame,
            width=self.CANVAS_W,
            height=self.CANVAS_H,
            bg="#121318",
            highlightthickness=1,
            highlightbackground="#363949",
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right panel
        right = tk.Frame(main_frame, bg="#22242E", width=380, padx=14, pady=12)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right.pack_propagate(False)

        self.step_title_lbl = tk.Label(
            right,
            text="Step 1",
            font=("Segoe UI", 13, "bold"),
            bg="#22242E",
            fg="#F5B700",
            anchor="w",
            wraplength=350,
            justify=tk.LEFT,
        )
        self.step_title_lbl.pack(fill=tk.X)

        self.instruction_lbl = tk.Label(
            right,
            text="Load a Kolam image or choose a sample to begin.",
            font=("Segoe UI", 11),
            bg="#2B2E3B",
            fg="#F4F4F0",
            wraplength=340,
            justify=tk.LEFT,
            anchor="nw",
            padx=10,
            pady=10,
            height=6,
        )
        self.instruction_lbl.pack(fill=tk.X, pady=(8, 10))

        # Playback controls
        ctrl = tk.Frame(right, bg="#22242E")
        ctrl.pack(fill=tk.X, pady=(0, 10))
        tk.Button(ctrl, text="< Prev", command=self._prev_step, **btn_style).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.play_btn = tk.Button(ctrl, text="Play", command=self._toggle_play, bg="#F5B700", fg="#121318", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=10, pady=5)
        self.play_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=4)
        tk.Button(ctrl, text="Next >", command=self._next_step, **btn_style).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        tk.Button(right, text="Repeat Voice", command=self._speak_current, **btn_style).pack(fill=tk.X, pady=(0, 10))

        # Speed & Opacity sliders
        sliders = tk.Frame(right, bg="#22242E")
        sliders.pack(fill=tk.X, pady=(0, 10))
        tk.Label(sliders, text="Animation Speed:", bg="#22242E", fg="#C8CAD4").grid(row=0, column=0, sticky="w")
        self.speed_var = tk.DoubleVar(value=1.0)
        tk.Scale(sliders, from_=0.4, to=2.5, resolution=0.1, orient=tk.HORIZONTAL, variable=self.speed_var, bg="#22242E", fg="#F4F4F0", highlightthickness=0).grid(row=0, column=1, sticky="ew")

        tk.Label(sliders, text="Photo Opacity:", bg="#22242E", fg="#C8CAD4").grid(row=1, column=0, sticky="w")
        self.opacity_var = tk.DoubleVar(value=0.30)
        tk.Scale(sliders, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL, variable=self.opacity_var, command=lambda _v: self._update_bg_photo(), bg="#22242E", fg="#F4F4F0", highlightthickness=0).grid(row=1, column=1, sticky="ew")
        sliders.columnconfigure(1, weight=1)

        # Step list
        tk.Label(right, text="All Steps:", bg="#22242E", fg="#C8CAD4", anchor="w").pack(fill=tk.X, pady=(4, 4))
        self.step_listbox = tk.Listbox(
            right,
            bg="#1A1B22",
            fg="#E4E6EF",
            selectbackground="#F5B700",
            selectforeground="#121318",
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        )
        self.step_listbox.pack(fill=tk.BOTH, expand=True)
        self.step_listbox.bind("<<ListboxSelect>>", self._on_select_step)

    def _open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a Kolam Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")],
        )
        if path:
            self.force_invert = None
            self._analyze_and_load(path)

    def _load_sample(self, name: str) -> None:
        gen = SAMPLE_GENERATORS.get(name)
        if gen is not None:
            self.force_invert = None
            self._analyze_and_load(gen())

    def _toggle_invert(self) -> None:
        if self.current_source is None or self.analysis is None:
            return
        self.force_invert = self.analysis.is_light_on_dark
        self._analyze_and_load(self.current_source)

    def _prompt_api_key(self) -> None:
        key = simpledialog.askstring(
            "Gemini API Key (Optional)",
            "Enter GEMINI_API_KEY for AI Vision step coaching (leave blank for offline CV):",
            initialvalue=self.api_key,
            show="*",
        )
        if key is not None:
            self.api_key = key.strip()
            self.ai_status_lbl.configure(
                text="AI: Active" if self.api_key else "AI: Offline CV",
                fg="#7CE38B" if self.api_key else "#A0A4B8",
            )
            if self.current_source is not None:
                self._analyze_and_load(self.current_source)

    def _analyze_and_load(self, source: str | Path | np.ndarray) -> None:
        self.is_playing = False
        self.play_btn.configure(text="Play")
        self.voice.stop()
        self.current_source = source

        try:
            self.analysis = analyze_kolam_image(source, force_invert=self.force_invert)
            self.steps = build_drawing_steps(self.analysis, api_key=self.api_key or None)
        except Exception as exc:
            messagebox.showerror("Analysis Error", f"Could not analyze Kolam image:\n{exc}")
            return

        self.step_listbox.delete(0, tk.END)
        for s in self.steps:
            self.step_listbox.insert(tk.END, f"{s.step_num}. {s.title}")

        self._update_bg_photo()
        if self.steps:
            self._go_to_step(0, speak=True)
        else:
            self.step_title_lbl.configure(text="No Steps Detected")
            self.instruction_lbl.configure(text="Try clicking 'Invert Polarity' or loading a clearer Kolam image.")
            self._redraw_canvas()

    def _canvas_transform(self) -> tuple[float, float, float]:
        if self.analysis is None:
            return 1.0, 0.0, 0.0
        cw = max(self.canvas.winfo_width(), self.CANVAS_W)
        ch = max(self.canvas.winfo_height(), self.CANVAS_H)
        scale = min((cw - 40) / self.analysis.width, (ch - 40) / self.analysis.height)
        ox = (cw - self.analysis.width * scale) / 2.0
        oy = (ch - self.analysis.height * scale) / 2.0
        return scale, ox, oy

    def _to_canvas(self, x: float, y: float, scale: float, ox: float, oy: float) -> tuple[float, float]:
        return ox + x * scale, oy + y * scale

    def _update_bg_photo(self) -> None:
        if self.analysis is None:
            return
        scale, _, _ = self._canvas_transform()
        tw = max(1, int(round(self.analysis.width * scale)))
        th = max(1, int(round(self.analysis.height * scale)))
        rgb = cv2.cvtColor(self.analysis.resized_bgr, cv2.COLOR_BGR2RGB)
        alpha = float(self.opacity_var.get())
        faded = (rgb.astype(np.float32) * alpha + 18.0 * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
        pil_img = Image.fromarray(faded).resize((tw, th), Image.Resampling.BILINEAR)
        self.bg_photo = ImageTk.PhotoImage(pil_img)
        self._redraw_canvas()

    def _go_to_step(self, idx: int, speak: bool = True) -> None:
        if not self.steps:
            return
        self.current_step_idx = max(0, min(idx, len(self.steps) - 1))
        self.anim_progress = 0.0
        step = self.steps[self.current_step_idx]

        self.step_title_lbl.configure(text=f"Step {step.step_num} of {len(self.steps)} — {step.title}")
        self.instruction_lbl.configure(text=step.instruction)
        self.step_listbox.selection_clear(0, tk.END)
        self.step_listbox.selection_set(self.current_step_idx)
        self.step_listbox.see(self.current_step_idx)

        self._redraw_canvas()
        if speak:
            self._speak_current()

    def _speak_current(self) -> None:
        if not self.steps:
            return
        step = self.steps[self.current_step_idx]
        self.voice.speak(step.instruction)

    def _prev_step(self) -> None:
        if self.current_step_idx > 0:
            self._go_to_step(self.current_step_idx - 1, speak=True)

    def _next_step(self) -> None:
        if self.current_step_idx + 1 < len(self.steps):
            self._go_to_step(self.current_step_idx + 1, speak=True)

    def _toggle_play(self) -> None:
        if not self.steps:
            return
        self.is_playing = not self.is_playing
        self.play_btn.configure(text="Pause" if self.is_playing else "Play")
        if self.is_playing:
            self._speak_current()

    def _on_select_step(self, _event: tk.Event) -> None:
        sel = self.step_listbox.curselection()
        if sel:
            self._go_to_step(int(sel[0]), speak=True)

    def _tick_animation(self) -> None:
        if self.steps:
            step = self.steps[self.current_step_idx]
            if not step.is_dot_step:
                self.anim_progress += 0.018 * float(self.speed_var.get())
                if self.anim_progress >= 1.15:
                    if self.is_playing and self.current_step_idx + 1 < len(self.steps):
                        self._go_to_step(self.current_step_idx + 1, speak=True)
                    else:
                        self.anim_progress = 0.0
                self._redraw_canvas()
            elif self.is_playing:
                self.anim_progress += 0.012 * float(self.speed_var.get())
                if self.anim_progress >= 1.2 and self.current_step_idx + 1 < len(self.steps):
                    self._go_to_step(self.current_step_idx + 1, speak=True)

        self.root.after(33, self._tick_animation)

    def _redraw_canvas(self) -> None:
        self.canvas.delete("all")
        if self.analysis is None:
            return

        scale, ox, oy = self._canvas_transform()
        cw = max(self.canvas.winfo_width(), self.CANVAS_W)
        ch = max(self.canvas.winfo_height(), self.CANVAS_H)

        if self.bg_photo is not None:
            self.canvas.create_image(cw / 2.0, ch / 2.0, image=self.bg_photo)

        if not self.steps:
            return

        step = self.steps[self.current_step_idx]
        stroke_by_id: dict[int, KolamStroke] = {s.id: s for s in self.analysis.strokes}

        # 1. Draw completed strokes in crisp white
        for sid in step.completed_stroke_ids:
            stroke = stroke_by_id.get(sid)
            if stroke and len(stroke.points) >= 2:
                flat = [c for pt in stroke.points for c in self._to_canvas(pt[0], pt[1], scale, ox, oy)]
                self.canvas.create_line(*flat, fill="#EAEAE2", width=3)

        # 2. Draw Pulli dots
        for dot in self.analysis.dots:
            cx, cy = self._to_canvas(dot.x, dot.y, scale, ox, oy)
            is_hi = dot.id in step.highlight_dot_ids
            r = 6 if step.is_dot_step or is_hi else 4
            fill = "#F5B700" if (step.is_dot_step or is_hi) else "#CFCFC8"
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=fill, outline="#121318", width=1)
            if step.is_dot_step or is_hi:
                self.canvas.create_text(
                    cx, cy - 12, text=f"{dot.row},{dot.col}", fill="#FFE28A", font=("Segoe UI", 8, "bold")
                )

        # 3. Draw active strokes sequentially with a SINGLE pen cursor and ONE START point
        active_strokes = [
            stroke_by_id[sid]
            for sid in step.active_stroke_ids
            if sid in stroke_by_id and len(stroke_by_id[sid].points) >= 2
        ]
        if active_strokes:
            # Ghost previews for all strokes in this step
            for stroke in active_strokes:
                ghost_flat = [c for pt in stroke.points for c in self._to_canvas(pt[0], pt[1], scale, ox, oy)]
                self.canvas.create_line(*ghost_flat, fill="#555A6E", width=2, dash=(4, 4))

            # Single START marker for the entire step
            sx, sy = self._to_canvas(active_strokes[0].points[0][0], active_strokes[0].points[0][1], scale, ox, oy)
            self.canvas.create_oval(sx - 10, sy - 10, sx + 10, sy + 10, outline="#00E5FF", width=2)
            self.canvas.create_text(sx, sy - 16, text="START", fill="#00E5FF", font=("Segoe UI", 8, "bold"))

            lengths = [max(s.length, 1.0) for s in active_strokes]
            total_len = sum(lengths)
            target_dist = min(1.0, self.anim_progress) * total_len
            acc = 0.0
            cursor_pt = active_strokes[0].points[0]

            for idx, (stroke, slen) in enumerate(zip(active_strokes, lengths)):
                if idx > 0 and target_dist >= acc:
                    # Subtle travel guide from previous stroke end to this stroke start
                    prev_end = active_strokes[idx - 1].points[-1]
                    p1 = self._to_canvas(prev_end[0], prev_end[1], scale, ox, oy)
                    p2 = self._to_canvas(stroke.points[0][0], stroke.points[0][1], scale, ox, oy)
                    self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#008B99", width=1, dash=(3, 5))

                if target_dist >= acc + slen:
                    # Already traced by our single pen in this step
                    done_flat = [c for pt in stroke.points for c in self._to_canvas(pt[0], pt[1], scale, ox, oy)]
                    self.canvas.create_line(*done_flat, fill="#F5B700", width=3)
                    cursor_pt = stroke.points[-1]
                elif target_dist >= acc:
                    local_prog = (target_dist - acc) / slen
                    sub_pts = _interpolate_polyline(stroke.points, local_prog)
                    if len(sub_pts) >= 2:
                        sub_flat = [c for pt in sub_pts for c in self._to_canvas(pt[0], pt[1], scale, ox, oy)]
                        self.canvas.create_line(
                            *sub_flat, fill="#F5B700", width=4, arrow=tk.LAST, arrowshape=(12, 14, 5)
                        )
                    cursor_pt = sub_pts[-1]
                    break
                else:
                    break
                acc += slen

            # Single moving pen cursor
            tx, ty = self._to_canvas(cursor_pt[0], cursor_pt[1], scale, ox, oy)
            self.canvas.create_oval(tx - 6, ty - 6, tx + 6, ty + 6, fill="#00E5FF", outline="#FFFFFF", width=2)

    def _on_close(self) -> None:
        self.voice.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    KolamGuideApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
