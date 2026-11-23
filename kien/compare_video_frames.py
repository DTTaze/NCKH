#!/usr/bin/env python3
"""Interactive frame viewer for the four models in notebook 04.

Run from any directory: python kien/compare_video_frames.py [--device cpu|cuda]
Dependencies are the same as notebook 04, plus Pillow/Tkinter for the viewer.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from annotate_frames import (
    BottleSegmenter, build_temporal_median_background, discover_dataset,
)
from frame_visualization import _load_detector_for_heatmap, _load_or_reconstruct_roi
from phase3_frame_benchmark import annotation_data, norm
from src.benchmark import PRIMARY_ANOMALY_MODELS
from src.benchmark.data import get_model_artifact_dir, load_benchmark_config
from src.benchmark.scoring import score_anomaly_map
from src.phase2.visualization import create_heatmap_overlay


PROJECT = Path(__file__).resolve().parent
TYPES = ("Data", "Original + ROI", "Segmentation", "ROI", "Anomaly heatmap",
         "Final overlay", "Binary mask")
MODEL_TYPES = TYPES[4:]


def unavailable(shape: tuple[int, int], text: str) -> np.ndarray:
    h, w = shape
    panel = np.full((h, w, 3), (37, 38, 42), dtype=np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(panel, line, (8, min(h - 10, 34 + i * 23)),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (210, 210, 210), 1, cv2.LINE_AA)
    return panel


def render_model(roi: np.ndarray, result: dict, threshold: float, scored: dict) -> dict[str, np.ndarray]:
    anomaly = np.asarray(result["anomaly_map"], dtype=np.float32)
    valid = np.asarray(result["inspectable_mask"]) > 0
    if anomaly.shape != roi.shape[:2] or valid.shape != anomaly.shape:
        raise ValueError("Kích thước anomaly map/mask không khớp ROI")
    scaled = np.clip(anomaly / max(float(np.max(anomaly[valid])), 1e-8) * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    heat[~valid] = 0
    binary = np.where(valid & (anomaly >= threshold), 255, 0).astype(np.uint8)
    overlay = create_heatmap_overlay(roi, anomaly, valid.astype(np.uint8), alpha=.55,
                                     colormap=cv2.COLORMAP_INFERNO)
    color = (0, 70, 255) if scored["pred"] else (80, 220, 90)
    cv2.putText(overlay, f"{'ANOMALY' if scored['pred'] else 'NORMAL'}  {scored['score']:.3f} / {threshold:.3f}",
                (7, 22), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    return {"Anomaly heatmap": heat, "Final overlay": overlay, "Binary mask": binary}


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Không mã hóa được {path}")
    encoded.tofile(str(path))


def valid_annotated_frames(doc: dict) -> list[int]:
    """Only reviewed, selected, quality-passing frames with binary labels."""
    return sorted(
        idx for idx, row in doc["selected"].items()
        if row.get("quality_ok") is True and type(row.get("label")) is int
        and row["label"] in (0, 1)
    )


def decision_for_label(scored: dict, label: int) -> dict:
    """Attach frame-level correctness using the annotation label (0/1)."""
    pred = int(scored["pred"])
    case = {(1, 1): "TP", (1, 0): "FN", (0, 1): "FP", (0, 0): "TN"}[(label, pred)]
    return {**scored, "label": label, "correct": pred == label, "case": case}


def fit_preview(image: np.ndarray, max_width: int, max_height: int) -> Image.Image:
    """Keep the whole frame visible without stretching its aspect ratio."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))


def crop_roi_preview(image: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Use the same liquid-area crop for comparable ROI/model previews."""
    ys, xs = np.where(np.any(roi != 0, axis=2))
    if not len(xs):
        return image
    height, width = roi.shape[:2]
    padding_x = max(8, round((xs.max() - xs.min() + 1) * .12))
    padding_y = max(8, round((ys.max() - ys.min() + 1) * .12))
    x0, x1 = max(0, int(xs.min()) - padding_x), min(width, int(xs.max()) + padding_x + 1)
    y0, y1 = max(0, int(ys.min()) - padding_y), min(height, int(ys.max()) + padding_y + 1)
    return image[y0:y1, x0:x1]


def draw_roi_on_original(frame: np.ndarray, roi_mask: np.ndarray,
                         rotation_matrix: list) -> np.ndarray:
    """Project the canonical liquid ROI back onto the source video frame."""
    transform = np.asarray(rotation_matrix, dtype=np.float64)
    if transform.shape != (2, 3):
        raise ValueError("rotation_matrix của annotation không hợp lệ")
    contours, _ = cv2.findContours((roi_mask > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("ROI mask rỗng; không thể vẽ trên frame gốc")
    inverse = cv2.invertAffineTransform(transform)
    projected = [cv2.transform(c.astype(np.float32), inverse).round().astype(np.int32)
                 for c in contours if cv2.contourArea(c) >= 20]
    if not projected:
        raise ValueError("ROI mask không có vùng đủ lớn")
    out = frame.copy()
    tint = out.copy()
    cv2.drawContours(tint, projected, -1, (40, 205, 80), cv2.FILLED)
    cv2.addWeighted(tint, .24, out, .76, 0, dst=out)
    line = max(3, round(min(frame.shape[:2]) / 220))
    cv2.drawContours(out, projected, -1, (60, 255, 110), line, cv2.LINE_AA)
    points = np.concatenate(projected, axis=0)
    x, y, w, h = cv2.boundingRect(points)
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 220, 40), line, cv2.LINE_AA)
    return out


class Viewer:
    def __init__(self, root: tk.Tk, project: Path, device: str):
        self.root, self.project, self.device = root, project, device
        self.cfg_bench = load_benchmark_config(project)
        self.data_dir = project / self.cfg_bench.get("paths", {}).get("data_dir", "data")
        self.annotations = project / self.cfg_bench.get("paths", {}).get("annotations_dir", "annotations")
        self.videos = discover_dataset(self.data_dir)
        if not self.videos:
            raise FileNotFoundError(f"Không có video trong {self.data_dir}")
        self.docs, _ = annotation_data(self.annotations, self.data_dir)
        self.videos = [p for p in self.videos
                       if norm(str(p.relative_to(self.data_dir))) in self.docs
                       and valid_annotated_frames(self.docs[norm(str(p.relative_to(self.data_dir)))])]
        if not self.videos:
            raise ValueError("Không có frame đã chọn và đạt quality gate trong annotations.")
        self.events: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.generation = 0
        self.valid_frames: list[int] = []
        self.current_position = -1
        self.current_images: dict[str, dict[str, np.ndarray]] = {}
        self.current_frame = -1
        self.current_path: Path | None = None
        self.busy = False
        self.photos = []
        self.visible = {name: tk.BooleanVar(value=name not in ("Data", "Binary mask"))
                        for name in TYPES}
        self._build()
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build(self):
        self.root.title("4 model · Frame ROI viewer")
        screen_width, screen_height = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{min(1400, screen_width - 50)}x{min(820, screen_height - 75)}")
        self.root.minsize(900, 600)
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Video").pack(side="left")
        self.video_var = tk.StringVar()
        self.video_box = ttk.Combobox(bar, textvariable=self.video_var, width=57, state="readonly",
                                       values=[str(p.relative_to(self.data_dir)) for p in self.videos])
        self.video_box.pack(side="left", padx=7)
        self.video_box.current(0)
        ttk.Button(bar, text="Mở video", command=self.open_video).pack(side="left")
        ttk.Button(bar, text="Chọn file…", command=self.choose_file).pack(side="left", padx=5)
        ttk.Button(bar, text="Lưu preview tất cả", command=lambda: self.save_preview(True)).pack(side="right")
        ttk.Button(bar, text="Lưu đang hiển thị", command=lambda: self.save_preview(False)).pack(side="right", padx=5)

        filters = ttk.LabelFrame(self.root, text="Hiển thị", padding=5)
        filters.pack(fill="x", padx=8)
        for name in TYPES:
            ttk.Checkbutton(filters, text=name, variable=self.visible[name], command=self._draw).pack(side="left", padx=5)

        nav = ttk.Frame(self.root, padding=8)
        nav.pack(fill="x")
        ttk.Button(nav, text="◀", command=lambda: self.goto(self.current_position - 1)).pack(side="left")
        ttk.Button(nav, text="▶", command=lambda: self.goto(self.current_position + 1)).pack(side="left")
        self.frame_var = tk.IntVar(value=0)
        self.slider = ttk.Scale(nav, from_=0, to=1, command=self._slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        self.frame_entry = ttk.Entry(nav, textvariable=self.frame_var, width=8)
        self.frame_entry.pack(side="left")
        self.frame_entry.bind("<Return>", lambda _event: self.goto_frame_number())
        self.counter = ttk.Label(nav, text="Chưa mở video", width=32)
        self.counter.pack(side="left", padx=8)

        self.status = tk.StringVar(value="Chọn video và nhấn Mở video.")
        ttk.Label(self.root, textvariable=self.status, padding=(9, 3)).pack(fill="x")
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=5)
        self.canvases = {}
        for name in PRIMARY_ANOMALY_MODELS:
            tab = ttk.Frame(self.tabs)
            self.tabs.add(tab, text=name.replace("_", " "))
            canvas = tk.Canvas(tab, background="#17191d", highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda _e: self._draw())
            self.canvases[name] = canvas
        self.root.bind("<Left>", lambda _e: self.goto(self.current_position - 1))
        self.root.bind("<Right>", lambda _e: self.goto(self.current_position + 1))

    def choose_file(self):
        path = filedialog.askopenfilename(initialdir=self.data_dir, filetypes=[("Video", "*.mov *.mp4 *.avi *.mkv")])
        if not path:
            return
        chosen = Path(path).resolve()
        if chosen not in [p.resolve() for p in self.videos]:
            messagebox.showerror("Video", "Hãy chọn video trong thư mục data của dự án.")
            return
        self.video_var.set(str(chosen.relative_to(self.data_dir)))
        self.open_video()

    def open_video(self):
        if self.busy:
            self.status.set("Đang xử lý. Vui lòng đợi frame hiện tại hoàn tất.")
            return
        path = self.data_dir / self.video_var.get()
        if not path.is_file():
            messagebox.showerror("Video", f"Không tìm thấy: {path}")
            return
        self.cancel.set()
        self.cancel = threading.Event()
        self.generation += 1
        generation = self.generation
        self.current_path, self.valid_frames, self.current_images = path, [], {}
        self.current_frame = -1
        self.current_position = -1
        self.photos = []
        for canvas in self.canvases.values():
            canvas.delete("all")
        self.busy = True
        self.status.set("Đang đọc annotation hợp lệ và nạp 4 model…")
        threading.Thread(target=self._prepare, args=(generation, path, self.cancel), daemon=True).start()

    def _prepare(self, generation, path, cancel):
        try:
            rel = norm(str(path.relative_to(self.data_dir)))
            doc = self.docs[rel]
            cfg = doc["cfg"]
            frames = valid_annotated_frames(doc)
            if not frames:
                raise ValueError(f"Video {path.name} không có frame annotation hợp lệ")
            if cancel.is_set():
                return
            detectors, calibrations = {}, {}
            for model in PRIMARY_ANOMALY_MODELS:
                artifact = get_model_artifact_dir(self.project, self.cfg_bench, model)
                cal_path = artifact / "calibration.json"
                if not cal_path.is_file():
                    raise FileNotFoundError(f"Thiếu calibration: {cal_path}")
                calibrations[model] = json.loads(cal_path.read_text(encoding="utf-8"))
                detectors[model] = _load_detector_for_heatmap(
                    self.project, model, device=self.device,
                    run_id=self.cfg_bench.get("phase2_run_id"), study_id=self.cfg_bench.get("study_id"))
            background = build_temporal_median_background(path, cfg) if cfg.segmentation_mode == "temporal_median" else None
            context = (path, frames, doc, cfg, BottleSegmenter(background, cfg), detectors, calibrations)
            self.events.put(("ready", generation, context))
        except Exception as exc:
            self.events.put(("error", generation, str(exc)))

    def goto(self, position: int):
        if not self.valid_frames or self.busy:
            return
        position = max(0, min(len(self.valid_frames) - 1, int(position)))
        if position == self.current_position:
            return
        self.busy = True
        self.status.set(f"Đang chạy 4 model cho frame {self.valid_frames[position]}…")
        threading.Thread(target=self._process, args=(self.generation, self.context, position), daemon=True).start()

    def goto_frame_number(self):
        if not self.valid_frames or self.busy:
            return
        try:
            position = self.valid_frames.index(self.frame_var.get())
        except ValueError:
            messagebox.showinfo("Frame", "Frame này không nằm trong annotation đã chọn và đạt quality gate.")
            self.frame_var.set(self.current_frame)
            return
        self.goto(position)

    def _slider(self, value):
        if self.valid_frames and not self.busy:
            self.goto(round(float(value)))

    def _process(self, generation, context, position):
        try:
            path, frames, doc, cfg, segmenter, detectors, calibrations = context
            index = frames[position]
            capture = cv2.VideoCapture(str(path))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
            finally:
                capture.release()
            if not ok:
                raise RuntimeError(f"Không đọc được frame {index}")
            segmentation = segmenter.segment(frame)["mask"]
            roi, mask = _load_or_reconstruct_roi(self.project, doc, frame, index, {})
            label = int(doc["selected"][index]["label"])
            origin = "ROI metadata benchmark"
            original_roi = draw_roi_on_original(
                frame, mask, doc["selected"][index]["rotation_matrix"])
            base = {"Data": frame, "Original + ROI": original_roi,
                    "Segmentation": segmentation, "ROI": roi}
            output = {}
            details = {}
            for model, detector in detectors.items():
                try:
                    if np.count_nonzero(mask) < 100:
                        raise ValueError("ROI rỗng")
                    result = detector.predict(roi, mask)
                    calibration = calibrations[model]
                    threshold = float(calibration["frame_threshold"])
                    scored = score_anomaly_map(
                        result["anomaly_map"], result["inspectable_mask"], threshold,
                        primary_pooling=calibration.get("primary_pooling", "max"),
                        top_k=int(calibration.get("top_k", 50)),
                        top_pct=float(calibration.get("top_pct", .01)),
                        expected_shape=roi.shape[:2], model_name=model)
                    output[model] = render_model(roi, result, threshold, scored)
                    details[model] = decision_for_label(scored, label)
                except Exception as exc:
                    output[model] = {name: unavailable(roi.shape[:2], f"Khong co ket qua\n{type(exc).__name__}: {str(exc)[:30]}") for name in MODEL_TYPES}
                    details[model] = {"error": str(exc)}
            self.events.put(("frame", generation, position, index, base, output, details, origin, label))
        except Exception as exc:
            self.events.put(("error", generation, str(exc)))

    def _poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind, generation, *data = event
                if generation != self.generation:
                    continue
                if kind == "ready":
                    self.context = data[0]
                    self.busy = True
                    self.slider.set(0)
                    self.valid_frames = self.context[1]
                    self.slider.configure(to=max(0, len(self.valid_frames) - 1))
                    self.busy = False
                    self.goto(0)
                elif kind == "frame":
                    position, index, base, output, details, origin, label = data
                    self.current_position = position
                    self.current_frame = index
                    self.current_images = {model: {**base, **output[model]} for model in PRIMARY_ANOMALY_MODELS}
                    self.details = details
                    for model in PRIMARY_ANOMALY_MODELS:
                        verdict = details[model]
                        suffix = "LỖI" if "error" in verdict else ("ĐÚNG" if verdict["correct"] else "SAI")
                        self.tabs.tab(self.canvases[model].master,
                                      text=f"{model.replace('_', ' ')} · {suffix}")
                    self.frame_var.set(index)
                    self.slider.set(position)
                    self.counter.configure(text=f"Frame gốc {index} · {position + 1}/{len(self.valid_frames)} hợp lệ · nhãn {label}")
                    self.status.set(f"{origin} · So sánh với nhãn frame trong annotate. Binary mask chỉ để xem.")
                    self.busy = False
                    self._draw()
                elif kind == "error":
                    self.busy = False
                    self.status.set(data[0])
                    messagebox.showerror("Lỗi xử lý", data[0])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _draw(self):
        if not self.current_images:
            return
        self.photos = []
        for model, canvas in self.canvases.items():
            canvas.delete("all")
            width = canvas.winfo_width() if canvas.winfo_width() > 100 else 1200
            height = canvas.winfo_height() if canvas.winfo_height() > 100 else 600
            margin, gap = 14, 12
            usable = width - 2 * margin
            score = self.details[model]
            if "error" in score:
                summary = f"{model.replace('_', ' ')}   ·   Không có kết quả: {score['error']}"
                subline = "Không thể đánh giá đúng/sai ở frame này."
                summary_color = "#ffb4ab"
            else:
                verdict = "ĐÚNG" if score["correct"] else "SAI"
                actual = "DỊ THƯỜNG" if score["label"] else "BÌNH THƯỜNG"
                predicted = "DỊ THƯỜNG" if score["pred"] else "BÌNH THƯỜNG"
                summary = f"{model.replace('_', ' ')}   ·   {verdict} ({score['case']})"
                subline = (f"Nhãn thật: {actual}   ·   Dự đoán: {predicted}   ·   "
                           f"Score {score['score']:.3f} / ngưỡng {score['threshold']:.3f}")
                summary_color = "#9ce7bf" if score["correct"] else "#ffb4ab"
            canvas.create_text(margin, 11, text=summary, fill=summary_color,
                               anchor="nw", font=("Segoe UI", 14, "bold"))
            canvas.create_text(margin, 38, text=subline, fill="#dce2e9",
                               anchor="nw", font=("Segoe UI", 10))

            source_names = [name for name in ("Original + ROI", "Data", "Segmentation")
                            if self.visible[name].get()]
            analysis_names = [name for name in ("ROI", "Anomaly heatmap", "Final overlay", "Binary mask")
                              if self.visible[name].get()]
            groups = []
            if source_names:
                groups.append((source_names, min(len(source_names), 3 if usable >= 850 else 2), .85))
            if analysis_names:
                groups.append((analysis_names, min(len(analysis_names), 4 if usable >= 950 else 2), 1.15))
            if not groups:
                canvas.create_text(margin, 90, text="Bật ít nhất một loại ảnh trong mục Hiển thị.",
                                   fill="#dce2e9", anchor="nw", font=("Segoe UI", 12))
                continue
            rows_per_group = [(len(names) + cols - 1) // cols for names, cols, _ in groups]
            total_rows = sum(rows_per_group)
            available = max(180, height - 80 - margin * 2 - gap * (total_rows - 1))
            weighted_rows = sum(rows * weight for rows, (_, _, weight) in zip(rows_per_group, groups))
            unit = available / weighted_rows
            top = 72
            for (names, columns, weight), rows in zip(groups, rows_per_group):
                card_width = (usable - gap * (columns - 1)) // columns
                card_height = max(72, round(unit * weight))
                for n, name in enumerate(names):
                    col, row = n % columns, n // columns
                    x = margin + col * (card_width + gap)
                    y = top + row * (card_height + gap)
                    canvas.create_rectangle(x, y, x + card_width, y + card_height,
                                            fill="#24272d", outline="#41464f", width=1)
                    title = name + ("  ·  zoom" if name in
                                    ("ROI", "Anomaly heatmap", "Final overlay", "Binary mask") else "")
                    canvas.create_text(x + 12, y + 9, text=title, fill="#f5f7fa",
                                       anchor="nw", font=("Segoe UI", 10, "bold"))
                    source = self.current_images[model][name]
                    if name in ("ROI", "Anomaly heatmap", "Final overlay", "Binary mask"):
                        source = crop_roi_preview(source, self.current_images[model]["ROI"])
                    image = fit_preview(source, card_width - 18, card_height - 42)
                    photo = ImageTk.PhotoImage(image)
                    self.photos.append(photo)
                    canvas.create_image(x + card_width // 2, y + 36 + (card_height - 42) // 2,
                                        image=photo, anchor="center")
                top += rows * (card_height + gap)

    def save_preview(self, all_types: bool):
        if not self.current_images or self.current_path is None:
            messagebox.showinfo("Preview", "Hãy mở một frame trước khi lưu.")
            return
        target = filedialog.askdirectory(initialdir=self.project / "output", title="Chọn thư mục lưu preview")
        if not target:
            return
        names = TYPES if all_types else tuple(n for n in TYPES if self.visible[n].get())
        if not names:
            messagebox.showinfo("Preview", "Không có loại ảnh nào đang hiển thị.")
            return
        rel = self.current_path.relative_to(self.data_dir)
        dest = Path(target) / rel.parent / rel.stem / f"frame_{self.current_frame:06d}"
        try:
            for model, images in self.current_images.items():
                for name in names:
                    save_png(dest / model / (name.lower().replace(" ", "_") + ".png"), images[name])
            summary = {"video": str(rel), "frame_idx": self.current_frame, "models": self.details,
                       "note": "Correctness compares frame predictions with annotated frame labels. Binary mask uses the locked frame threshold for visualization."}
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.set(f"Đã lưu {len(names) * len(PRIMARY_ANOMALY_MODELS)} ảnh: {dest}")
        except Exception as exc:
            messagebox.showerror("Lưu preview", str(exc))

    def _close(self):
        self.cancel.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    root = tk.Tk()
    try:
        Viewer(root, PROJECT, args.device)
    except Exception as exc:
        root.withdraw()
        messagebox.showerror("Không khởi động được", str(exc))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
