"""Single-target tracking core with periodic detect + tracker + depth fallback."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import pathlib
import time
from typing import Optional

import cv2
import numpy as np

from .kinect_sources import Track


@dataclass
class TrackingDebug:
    track_id: int = 0
    state: str = "lost"
    source_mode: str = "none"
    reacquire_reason: str = ""
    gating_result: str = ""
    fused_confidence: float = 0.0
    tracker_score: float = 0.0
    detector_agree: float = 0.0
    depth_score: float = 0.0
    depth_blob_confidence: float = 0.0
    bad_update_streak: int = 0
    occluded: bool = False
    predicted: bool = False
    depth_m: float = 0.0
    detector_count: int = 0
    detect_ms: float = 0.0
    gate_rank_ms: float = 0.0
    depth_fusion_ms: float = 0.0
    motion_ms: float = 0.0
    detector_backend: str = "none"
    detector_boxes_xyxy: list[list[int]] = None
    detector_selected_xyxy: list[int] = None


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _bbox_center(bb: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, w, h = bb
    return x + (w * 0.5), y + (h * 0.5)


def _bbox_xyxy(bb: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x, y, w, h = bb
    return int(x), int(y), int(x + w), int(y + h)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = _bbox_xyxy(a)
    bx1, by1, bx2, by2 = _bbox_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return float(inter) / float(max(1, union))


class SingleTargetTracker:
    """CPU-friendly single target tracker with periodic re-detect and depth fallback."""

    def __init__(self) -> None:
        self._tracker = None
        self._tracker_name = "none"
        self._track_bbox: Optional[tuple[float, float, float, float]] = None
        self._output_bbox: Optional[tuple[float, float, float, float]] = None
        self._last_update_ts = 0.0
        self._last_detect_ts = 0.0
        self._frame_counter = 0
        self._bad_update_streak = 0
        self._lost_since = 0.0
        self._occlusion_grace_s = 1.2
        self._center_vel = np.array([0.0, 0.0], dtype=np.float32)
        self._prev_center_vel = np.array([0.0, 0.0], dtype=np.float32)
        self._depth_anchor_m = 0.0
        self._last_confirmed_ts = 0.0

        self._det_every_frames = 12
        self._det_every_s = 0.5
        self._bad_streak_trigger = 3
        self._lost_detect_every_s = 0.35
        self._hog_every_s = 2.5
        self._last_hog_ts = 0.0
        self._hog_after_lost_s = 1.6
        self._det_scale = 0.60
        self._hog_stride = (12, 12)
        self._hog_padding = (8, 8)

        self._face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
        self._yolo_loaded = False
        self._yolo_backend = "cascade_fallback"
        self._yolo_net = None
        self._yolo_runtime = (os.getenv("GK_YOLO_RUNTIME", "opencv") or "opencv").strip().lower()
        self._yolo_ultra = None
        self._yolo_warmed = False
        self._yolo_input = int(os.getenv("GK_YOLO_INPUT", "640") or "640")
        self._yolo_conf = float(os.getenv("GK_YOLO_CONF", "0.30") or "0.30")
        self._yolo_nms = float(os.getenv("GK_YOLO_NMS", "0.45") or "0.45")
        self._yolo_person_cls = int(os.getenv("GK_YOLO_PERSON_CLASS", "0") or "0")
        self._track_mode = (os.getenv("GK_TRACK_MODE", "hybrid") or "hybrid").strip().lower()
        self._yolo_only_hold_s = float(os.getenv("GK_YOLO_ONLY_HOLD_S", "0.7") or "0.7")
        self._yolo_only_center_alpha = float(os.getenv("GK_YOLO_ONLY_CENTER_ALPHA", "0.45") or "0.45")
        self._yolo_only_size_alpha = float(os.getenv("GK_YOLO_ONLY_SIZE_ALPHA", "0.35") or "0.35")
        self._init_yolo()

    def reset(self) -> None:
        self._tracker = None
        self._tracker_name = "none"
        self._track_bbox = None
        self._output_bbox = None
        self._last_update_ts = 0.0
        self._last_detect_ts = 0.0
        self._frame_counter = 0
        self._bad_update_streak = 0
        self._lost_since = 0.0
        self._center_vel = np.array([0.0, 0.0], dtype=np.float32)
        self._prev_center_vel = np.array([0.0, 0.0], dtype=np.float32)
        self._depth_anchor_m = 0.0
        self._last_hog_ts = 0.0
        self._last_confirmed_ts = 0.0

    def _init_yolo(self) -> None:
        model_env = (os.getenv("GK_YOLO_MODEL", "") or "").strip()
        candidates = []
        if model_env:
            candidates.append(pathlib.Path(model_env))
        candidates.append(pathlib.Path("models") / "yolo26n.onnx")
        candidates.append(pathlib.Path("yolo26n.onnx"))
        candidates.append(pathlib.Path("yolo26n.pt"))
        candidates.append(pathlib.Path("models") / "yolov8n.onnx")

        if self._yolo_runtime == "ultralytics":
            try:
                from ultralytics import YOLO  # type: ignore

                for p in candidates:
                    if not p.exists():
                        continue
                    try:
                        self._yolo_ultra = YOLO(str(p))
                        self._yolo_loaded = True
                        self._yolo_backend = "yolo_ultralytics"
                        return
                    except Exception:
                        continue
            except Exception:
                # Fall back to OpenCV path if ultralytics is unavailable.
                self._yolo_runtime = "opencv"

        for p in candidates:
            try:
                if not p.exists():
                    continue
                net = cv2.dnn.readNet(str(p))
                # Prefer CUDA if available, otherwise CPU.
                try:
                    if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
                        self._yolo_backend = "yolo_onnx_cuda"
                    else:
                        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                        self._yolo_backend = "yolo_onnx_cpu"
                except Exception:
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self._yolo_backend = "yolo_onnx_cpu"
                self._yolo_net = net
                self._yolo_loaded = True
                return
            except Exception:
                continue

    @staticmethod
    def _letterbox(img: np.ndarray, new_size: int) -> tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        scale = min(float(new_size) / max(1, w), float(new_size) / max(1, h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
        dw = (new_size - nw) // 2
        dh = (new_size - nh) // 2
        canvas[dh:dh + nh, dw:dw + nw] = resized
        return canvas, scale, dw, dh

    def _run_yolo_people(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        if (not self._yolo_loaded) or (self._yolo_net is None):
            return []
        self._warmup_yolo(frame)
        inp, scale, dw, dh = self._letterbox(frame, self._yolo_input)
        blob = cv2.dnn.blobFromImage(inp, scalefactor=1.0 / 255.0, size=(self._yolo_input, self._yolo_input), swapRB=True, crop=False)
        self._yolo_net.setInput(blob)
        out = self._yolo_net.forward()
        if isinstance(out, (list, tuple)):
            out = out[0]
        arr = np.array(out)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            return []

        h, w = frame.shape[:2]
        boxes = []
        scores = []
        for row in arr:
            if row.shape[0] < 6:
                continue
            # Layout A: [x1,y1,x2,y2,conf,cls]
            if row.shape[0] == 6:
                x1, y1, x2, y2, conf, cls_id = [float(v) for v in row]
                if int(cls_id) != self._yolo_person_cls or conf < self._yolo_conf:
                    continue
                bx = x1 - dw
                by = y1 - dh
                bw = (x2 - x1)
                bh = (y2 - y1)
                bx /= max(scale, 1e-6)
                by /= max(scale, 1e-6)
                bw /= max(scale, 1e-6)
                bh /= max(scale, 1e-6)
            else:
                # Layout B: [cx,cy,w,h,obj,cls...]
                cx, cy, bw, bh = [float(v) for v in row[:4]]
                obj = float(row[4])
                cls_scores = row[5:]
                if cls_scores.size == 0:
                    continue
                cls_id = int(np.argmax(cls_scores))
                conf = obj * float(cls_scores[cls_id])
                if cls_id != self._yolo_person_cls or conf < self._yolo_conf:
                    continue
                x1 = cx - (bw * 0.5)
                y1 = cy - (bh * 0.5)
                bx = (x1 - dw) / max(scale, 1e-6)
                by = (y1 - dh) / max(scale, 1e-6)
                bw = bw / max(scale, 1e-6)
                bh = bh / max(scale, 1e-6)

            bx = float(_clamp(bx, 0, w - 1))
            by = float(_clamp(by, 0, h - 1))
            bw = float(_clamp(bw, 2, w - bx))
            bh = float(_clamp(bh, 2, h - by))
            cand = (bx, by, bw, bh)
            if self._plausible_person_box(frame.shape, cand):
                boxes.append([bx, by, bw, bh])
                scores.append(float(conf))

        if not boxes:
            return []
        idxs = cv2.dnn.NMSBoxes(boxes, scores, self._yolo_conf, self._yolo_nms)
        picked = []
        for i in idxs:
            ii = int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i)
            b = boxes[ii]
            picked.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        return picked

    def _run_yolo_people_ultralytics(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        if (not self._yolo_loaded) or (self._yolo_ultra is None):
            return []
        self._warmup_yolo(frame)
        h, w = frame.shape[:2]
        boxes = []
        try:
            predict_kwargs = dict(
                source=frame,
                verbose=False,
                conf=self._yolo_conf,
                iou=self._yolo_nms,
                imgsz=self._yolo_input,
                classes=0,
                max_det=20,
                device="cpu",
                int8=True,
            )
            try:
                results = self._yolo_ultra.predict(**predict_kwargs)
            except TypeError:
                # Some runtime backends do not accept int8 in predict kwargs.
                predict_kwargs.pop("int8", None)
                results = self._yolo_ultra.predict(**predict_kwargs)
            if not results:
                return []
            r0 = results[0]
            xyxy = r0.boxes.xyxy.cpu().numpy() if r0.boxes is not None else np.zeros((0, 4), dtype=np.float32)
            for row in xyxy:
                x1, y1, x2, y2 = [float(v) for v in row[:4]]
                x1 = float(_clamp(x1, 0, w - 1))
                y1 = float(_clamp(y1, 0, h - 1))
                x2 = float(_clamp(x2, 0, w - 1))
                y2 = float(_clamp(y2, 0, h - 1))
                bw = max(2.0, x2 - x1)
                bh = max(2.0, y2 - y1)
                cand = (x1, y1, bw, bh)
                if self._plausible_person_box(frame.shape, cand):
                    boxes.append(cand)
        except Exception:
            return []
        return boxes

    def _warmup_yolo(self, frame: np.ndarray) -> None:
        if self._yolo_warmed or (not self._yolo_loaded):
            return
        try:
            warm = cv2.resize(frame, (self._yolo_input, self._yolo_input), interpolation=cv2.INTER_LINEAR)
        except Exception:
            warm = np.zeros((self._yolo_input, self._yolo_input, 3), dtype=np.uint8)
        try:
            if self._yolo_runtime == "ultralytics" and self._yolo_ultra is not None:
                try:
                    self._yolo_ultra.predict(
                        source=warm,
                        verbose=False,
                        conf=self._yolo_conf,
                        iou=self._yolo_nms,
                        imgsz=self._yolo_input,
                        classes=0,
                        max_det=1,
                        device="cpu",
                        int8=True,
                    )
                except TypeError:
                    self._yolo_ultra.predict(
                        source=warm,
                        verbose=False,
                        conf=self._yolo_conf,
                        iou=self._yolo_nms,
                        imgsz=self._yolo_input,
                        classes=0,
                        max_det=1,
                        device="cpu",
                    )
            elif self._yolo_net is not None:
                inp, _scale, _dw, _dh = self._letterbox(warm, self._yolo_input)
                blob = cv2.dnn.blobFromImage(
                    inp,
                    scalefactor=1.0 / 255.0,
                    size=(self._yolo_input, self._yolo_input),
                    swapRB=True,
                    crop=False,
                )
                self._yolo_net.setInput(blob)
                _ = self._yolo_net.forward()
        except Exception:
            # Keep startup resilient even if warmup fails.
            pass
        self._yolo_warmed = True

    @staticmethod
    def _plausible_person_box(frame_shape, box: tuple[float, float, float, float]) -> bool:
        h, w = frame_shape[:2]
        x, y, bw, bh = box
        if bw < 28 or bh < 56:
            return False
        if bw > (w * 0.95) or bh > (h * 0.98):
            return False
        cx, cy = _bbox_center(box)
        # Reject ceiling/ground artifacts and out-of-frame centers.
        if cy < (0.16 * h) or cy > (0.95 * h):
            return False
        if cx < (-0.1 * w) or cx > (1.1 * w):
            return False
        return True

    def _create_tracker(self):
        factories = [
            ("KCF", getattr(cv2, "TrackerKCF_create", None)),
            ("CSRT", getattr(cv2, "TrackerCSRT_create", None)),
            ("MOSSE", getattr(cv2, "TrackerMOSSE_create", None)),
        ]
        for name, fn in factories:
            if callable(fn):
                try:
                    self._tracker_name = name
                    return fn()
                except Exception:
                    continue
        self._tracker_name = "none"
        return None

    def _run_detector(
        self,
        frame,
        raw_tracks: list[Track],
        include_hog: bool,
    ) -> list[tuple[float, float, float, float]]:
        boxes: list[tuple[float, float, float, float]] = []
        # Prefer SDK body tracks as detector candidates when available.
        for tr in raw_tracks:
            kind = str(getattr(tr, "kind", ""))
            if kind not in ("body", "face_fallback", "face"):
                continue
            if not tr.bbox_xyxy:
                continue
            x1, y1, x2, y2 = tr.bbox_xyxy
            bw = float(max(2, x2 - x1))
            bh = float(max(2, y2 - y1))
            if kind == "body":
                cand = (float(x1), float(y1), bw, bh)
                if self._plausible_person_box(frame.shape, cand):
                    boxes.append(cand)
            else:
                # Conservative lift from face-like box to person box.
                px = float(x1 - (0.75 * bw))
                py = float(y1 - (0.35 * bh))
                pw = float(bw * 2.4)
                ph = float(bh * 3.3)
                cand = (px, py, pw, ph)
                if self._plausible_person_box(frame.shape, cand):
                    cx, cy = _bbox_center(cand)
                    h, w = frame.shape[:2]
                    if (0.08 * w) <= cx <= (0.92 * w) and (0.16 * h) <= cy <= (0.90 * h):
                        boxes.append(cand)

        # YOLO person detector replaces the heavy legacy detect section when model is available.
        if self._yolo_loaded:
            if self._yolo_runtime == "ultralytics":
                boxes.extend(self._run_yolo_people_ultralytics(frame))
            else:
                boxes.extend(self._run_yolo_people(frame))
            return boxes

        # Fallback only when YOLO model is not available.
        try:
            sw = max(320, int(frame.shape[1] * 0.5))
            sh = max(180, int(frame.shape[0] * 0.5))
            small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            frontal = self._face.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=7, minSize=(24, 24))
            profile = self._profile.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(24, 24))
            gray_flip = cv2.flip(gray, 1)
            profile_flip = self._profile.detectMultiScale(gray_flip, scaleFactor=1.2, minNeighbors=6, minSize=(24, 24))
            sx = float(frame.shape[1]) / float(sw)
            sy = float(frame.shape[0]) / float(sh)
            for (x, y, w, h) in list(frontal):
                fx = float(x * sx)
                fy = float(y * sy)
                fw = float(w * sx)
                fh = float(h * sy)
                px = fx - (0.9 * fw)
                py = fy - (0.5 * fh)
                pw = fw * 2.8
                ph = fh * 3.7
                cand = (px, py, pw, ph)
                if self._plausible_person_box(frame.shape, cand):
                    boxes.append(cand)
            for (x, y, w, h) in list(profile):
                fx = float(x * sx)
                fy = float(y * sy)
                fw = float(w * sx)
                fh = float(h * sy)
                px = fx - (0.75 * fw)
                py = fy - (0.45 * fh)
                pw = fw * 2.4
                ph = fh * 3.5
                cand = (px, py, pw, ph)
                if self._plausible_person_box(frame.shape, cand):
                    boxes.append(cand)
            for (x, y, w, h) in list(profile_flip):
                x = (sw - x - w)
                fx = float(x * sx)
                fy = float(y * sy)
                fw = float(w * sx)
                fh = float(h * sy)
                px = fx - (0.75 * fw)
                py = fy - (0.45 * fh)
                pw = fw * 2.4
                ph = fh * 3.5
                cand = (px, py, pw, ph)
                if self._plausible_person_box(frame.shape, cand):
                    boxes.append(cand)
        except Exception:
            pass

        # Legacy HOG path intentionally disabled.
        return boxes

    def _run_yolo_detector_only(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        if not self._yolo_loaded:
            return []
        if self._yolo_runtime == "ultralytics":
            return self._run_yolo_people_ultralytics(frame)
        return self._run_yolo_people(frame)

    def _update_yolo_only(
        self,
        frame: np.ndarray,
        raw_tracks: list[Track],
        depth_frame: Optional[np.ndarray],
        face_hint: Optional[dict],
        ts: float,
    ) -> tuple[list[Track], TrackingDebug]:
        dbg = TrackingDebug()
        frame_h, frame_w = frame.shape[:2]

        # In yolo-only mode, force-disable legacy tracker state.
        self._tracker = None
        self._tracker_name = "none"

        t_detect0 = time.time()
        detections = self._run_yolo_detector_only(frame)
        dbg.detect_ms = (time.time() - t_detect0) * 1000.0
        dbg.detector_backend = self._yolo_backend if self._yolo_loaded else "none"
        dbg.detector_count = len(detections)
        dbg.detector_boxes_xyxy = [list(_bbox_xyxy(d)) for d in detections[:16]]

        hint_center = None
        if isinstance(face_hint, dict):
            hc = face_hint.get("center_xy") or []
            if isinstance(hc, (list, tuple)) and len(hc) == 2:
                try:
                    hint_center = (float(hc[0]), float(hc[1]))
                except Exception:
                    hint_center = None

        pred_bb = self._output_bbox if self._output_bbox is not None else self._track_bbox
        pred_center = _bbox_center(pred_bb) if pred_bb is not None else None
        img_diag = math.hypot(frame_w, frame_h)

        selected_det = None
        t_gate0 = time.time()
        if detections:
            ranked = sorted(
                detections,
                key=lambda d: (
                    math.hypot(_bbox_center(d)[0] - hint_center[0], _bbox_center(d)[1] - hint_center[1]) if hint_center is not None else 0.0,
                    math.hypot(_bbox_center(d)[0] - pred_center[0], _bbox_center(d)[1] - pred_center[1]) if pred_center is not None else 0.0,
                    -(d[2] * d[3]),
                ),
            )
            if hint_center is not None:
                # Avoid snapping to a far-off box when hint is present.
                hmax = 0.50 * img_diag
                ranked = [d for d in ranked if math.hypot(_bbox_center(d)[0] - hint_center[0], _bbox_center(d)[1] - hint_center[1]) <= hmax] or ranked
            selected_det = ranked[0]
            dbg.gating_result = "accepted:yolo_only"
            dbg.detector_selected_xyxy = list(_bbox_xyxy(selected_det))
        else:
            dbg.gating_result = "rejected:none"
        dbg.gate_rank_ms = (time.time() - t_gate0) * 1000.0

        t_motion0 = time.time()
        final_bb = None
        source_mode = "none"
        predicted = False

        if selected_det is not None:
            if pred_bb is not None:
                pcx, pcy = _bbox_center(pred_bb)
                dcx, dcy = _bbox_center(selected_det)
                dw, dh = selected_det[2], selected_det[3]
                pw, ph = pred_bb[2], pred_bb[3]
                cx = (self._yolo_only_center_alpha * dcx) + ((1.0 - self._yolo_only_center_alpha) * pcx)
                cy = (self._yolo_only_center_alpha * dcy) + ((1.0 - self._yolo_only_center_alpha) * pcy)
                w = (self._yolo_only_size_alpha * dw) + ((1.0 - self._yolo_only_size_alpha) * pw)
                h = (self._yolo_only_size_alpha * dh) + ((1.0 - self._yolo_only_size_alpha) * ph)
                final_bb = (
                    float(_clamp(cx - (w * 0.5), 0, max(1, frame_w - w))),
                    float(_clamp(cy - (h * 0.5), 0, max(1, frame_h - h))),
                    float(_clamp(w, 8, frame_w)),
                    float(_clamp(h, 8, frame_h)),
                )
            else:
                final_bb = selected_det
            source_mode = "rgb_detector"
            self._lost_since = 0.0
            self._last_confirmed_ts = ts
            self._bad_update_streak = 0
        else:
            self._bad_update_streak += 1
            if self._output_bbox is not None:
                if self._lost_since <= 0.0:
                    self._lost_since = ts
                if (ts - self._lost_since) <= self._yolo_only_hold_s:
                    final_bb = self._output_bbox
                    source_mode = "hold_predicted"
                    predicted = True

        dbg.motion_ms = (time.time() - t_motion0) * 1000.0
        dbg.depth_fusion_ms = 0.0

        if final_bb is None:
            dbg.state = "lost"
            dbg.source_mode = "none"
            dbg.reacquire_reason = "yolo_miss"
            dbg.tracker_score = 0.0
            dbg.detector_agree = 0.0
            dbg.depth_score = 0.0
            dbg.depth_blob_confidence = 0.0
            dbg.fused_confidence = 0.0
            dbg.bad_update_streak = int(self._bad_update_streak)
            dbg.predicted = False
            dbg.depth_m = 0.0
            return [], dbg

        self._track_bbox = final_bb
        self._output_bbox = final_bb
        self._last_update_ts = ts

        med_depth, _dstd, _ar, _bc, _c = self._depth_stats(depth_frame, frame.shape, final_bb)
        depth_out = med_depth if med_depth > 0 else (self._depth_anchor_m if self._depth_anchor_m > 0 else 2.0)
        if med_depth > 0:
            if self._depth_anchor_m <= 0:
                self._depth_anchor_m = med_depth
            else:
                self._depth_anchor_m = (0.9 * self._depth_anchor_m) + (0.1 * med_depth)

        cx, cy = _bbox_center(final_bb)
        tr = Track(
            person_id="track_0",
            center_xy=(int(cx), int(cy)),
            depth_m=float(depth_out),
            confidence=0.92 if not predicted else 0.58,
            kind="fused",
            bbox_xyxy=_bbox_xyxy(final_bb),
        )

        occluded = predicted and self._lost_since > 0.0
        dbg.state = "occluded" if occluded else "tracking"
        dbg.occluded = occluded
        dbg.source_mode = source_mode
        dbg.reacquire_reason = "continuous_yolo"
        dbg.tracker_score = 1.0 if not predicted else 0.35
        dbg.detector_agree = 1.0 if selected_det is not None else 0.0
        dbg.depth_score = 0.0
        dbg.depth_blob_confidence = 0.0
        dbg.fused_confidence = float(tr.confidence)
        dbg.bad_update_streak = int(self._bad_update_streak)
        dbg.predicted = predicted
        dbg.depth_m = round(float(depth_out), 3)

        overlay_tracks = [tr]
        overlay_tracks.extend(raw_tracks[:4])
        return overlay_tracks, dbg

    def _gating(
        self,
        cand: tuple[float, float, float, float],
        pred: tuple[float, float, float, float],
        strict: bool,
        depth_ok: bool,
    ) -> tuple[bool, str]:
        pcx, pcy = _bbox_center(pred)
        ccx, ccy = _bbox_center(cand)
        pd = math.hypot(pred[2], pred[3])
        dist = math.hypot(ccx - pcx, ccy - pcy)
        ratio_w = cand[2] / max(1.0, pred[2])
        ratio_h = cand[3] / max(1.0, pred[3])

        if strict:
            if dist > (0.38 * pd):
                return False, "rej:dist_strict"
            if ratio_w < 0.65 or ratio_w > 1.45 or ratio_h < 0.60 or ratio_h > 1.60:
                return False, "rej:scale_strict"
            if not depth_ok:
                return False, "rej:depth_strict"
            return True, "accepted:strict"

        if dist > (0.78 * pd):
            return False, "rej:dist_loose"
        if ratio_w < 0.40 or ratio_w > 2.30 or ratio_h < 0.35 or ratio_h > 2.50:
            return False, "rej:scale_loose"
        return True, "accepted:loose"

    def _predict_bbox(self, ts: float) -> Optional[tuple[float, float, float, float]]:
        if self._output_bbox is None:
            return None
        if self._last_update_ts <= 0:
            return self._output_bbox
        dt = max(0.0, ts - self._last_update_ts)
        x, y, w, h = self._output_bbox
        cx, cy = _bbox_center(self._output_bbox)
        cx += float(self._center_vel[0] * dt)
        cy += float(self._center_vel[1] * dt)
        return (cx - (w * 0.5), cy - (h * 0.5), w, h)

    def _motion_clamp(
        self,
        frame_shape,
        desired: tuple[float, float, float, float],
        ts: float,
    ) -> tuple[float, float, float, float]:
        h, w = frame_shape[:2]
        if self._output_bbox is None or self._last_update_ts <= 0:
            x, y, bw, bh = desired
            return (
                _clamp(x, 0, w - max(2, bw)),
                _clamp(y, 0, h - max(2, bh)),
                max(2.0, bw),
                max(2.0, bh),
            )
        dt = max(0.01, min(0.08, ts - self._last_update_ts))
        prev_c = np.array(_bbox_center(self._output_bbox), dtype=np.float32)
        des_c = np.array(_bbox_center(desired), dtype=np.float32)
        req_vel = (des_c - prev_c) / dt

        max_accel = 1400.0
        max_speed = 720.0
        dv = req_vel - self._center_vel
        dv_norm = float(np.linalg.norm(dv))
        max_dv = max_accel * dt
        if dv_norm > max_dv and dv_norm > 1e-6:
            dv = dv * (max_dv / dv_norm)
        new_vel = self._center_vel + dv
        nv = float(np.linalg.norm(new_vel))
        if nv > max_speed and nv > 1e-6:
            new_vel = new_vel * (max_speed / nv)
        new_c = prev_c + (new_vel * dt)

        bw = max(2.0, float(desired[2]))
        bh = max(2.0, float(desired[3]))
        x = float(_clamp(new_c[0] - (bw * 0.5), 0, w - bw))
        y = float(_clamp(new_c[1] - (bh * 0.5), 0, h - bh))
        self._prev_center_vel = self._center_vel.copy()
        self._center_vel = new_vel
        return x, y, bw, bh

    def _depth_stats(
        self,
        depth_frame: Optional[np.ndarray],
        color_shape,
        bbox: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float, tuple[int, int]]:
        if depth_frame is None or depth_frame.size == 0:
            return 0.0, 0.0, 0.0, 0.0, (0, 0)
        ch, cw = color_shape[:2]
        dh, dw = depth_frame.shape[:2]
        sx = float(dw) / float(max(1, cw))
        sy = float(dh) / float(max(1, ch))

        x1, y1, x2, y2 = _bbox_xyxy(bbox)
        dx1 = int(_clamp(x1 * sx, 0, dw - 1))
        dy1 = int(_clamp(y1 * sy, 0, dh - 1))
        dx2 = int(_clamp(x2 * sx, 0, dw - 1))
        dy2 = int(_clamp(y2 * sy, 0, dh - 1))
        if dx2 <= dx1 or dy2 <= dy1:
            return 0.0, 0.0, 0.0, 0.0, (0, 0)

        roi = depth_frame[dy1:dy2, dx1:dx2]
        valid = roi[(roi > 450) & (roi < 5000)]
        if valid.size < 35:
            return 0.0, 0.0, 0.0, 0.0, (0, 0)
        median_mm = float(np.median(valid))
        std_mm = float(np.std(valid))
        median_m = median_mm / 1000.0

        if self._depth_anchor_m <= 0:
            self._depth_anchor_m = median_m
        band = 0.6 if self._depth_anchor_m < 3.0 else 0.8
        lo = int(max(350, (self._depth_anchor_m - band) * 1000.0))
        hi = int(min(5500, (self._depth_anchor_m + band) * 1000.0))
        mask = ((roi >= lo) & (roi <= hi)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return median_m, std_mm, 0.0, 0.0, (0, 0)
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        roi_area = float(max(1, roi.shape[0] * roi.shape[1]))
        area_ratio = area / roi_area
        m = cv2.moments(largest)
        if m.get("m00", 0.0) <= 1e-6:
            return median_m, std_mm, area_ratio, 0.0, (0, 0)
        cx = int((m["m10"] / m["m00"]) + dx1)
        cy = int((m["m01"] / m["m00"]) + dy1)
        ccx = int(_clamp(cx / sx, 0, cw - 1))
        ccy = int(_clamp(cy / sy, 0, ch - 1))

        area_stability = _clamp((area_ratio - 0.02) / 0.18, 0.0, 1.0)
        var_penalty = _clamp(1.0 - (std_mm / 400.0), 0.0, 1.0)
        depth_blob_conf = (0.6 * area_stability) + (0.4 * var_penalty)
        return median_m, std_mm, area_ratio, depth_blob_conf, (ccx, ccy)

    def update(
        self,
        frame: np.ndarray,
        raw_tracks: list[Track],
        depth_frame: Optional[np.ndarray],
        face_hint: Optional[dict] = None,
        ts: Optional[float] = None,
    ) -> tuple[list[Track], TrackingDebug]:
        ts = time.time() if ts is None else float(ts)
        if self._track_mode == "yolo_only":
            return self._update_yolo_only(frame, raw_tracks, depth_frame, face_hint, ts)
        self._frame_counter += 1
        dbg = TrackingDebug()
        frame_h, frame_w = frame.shape[:2]
        t_update0 = time.time()

        pred_bb = self._predict_bbox(ts)
        strict = self._lost_since <= 0.0
        if self._lost_since > 0.0 and (ts - self._lost_since) < self._occlusion_grace_s:
            strict = False

        tracker_ok = False
        tracker_bb = None
        if self._tracker is not None:
            try:
                ok, bb = self._tracker.update(frame)
                if ok:
                    x, y, w, h = [float(v) for v in bb]
                    if w > 5 and h > 5 and x >= -5 and y >= -5 and x + w <= frame_w + 5 and y + h <= frame_h + 5:
                        tracker_ok = True
                        tracker_bb = (x, y, w, h)
            except Exception:
                tracker_ok = False

        need_detect = False
        reacq_reason = ""
        if self._frame_counter % self._det_every_frames == 0:
            need_detect = True
            reacq_reason = "periodic"
        if (ts - self._last_detect_ts) >= self._det_every_s:
            need_detect = True
            reacq_reason = "periodic"
        if self._bad_update_streak >= self._bad_streak_trigger:
            need_detect = True
            reacq_reason = "bad_update_streak"
        if self._track_bbox is None and (ts - self._last_detect_ts) >= self._lost_detect_every_s:
            need_detect = True
            reacq_reason = "lost"

        detections: list[tuple[float, float, float, float]] = []
        t_detect0 = time.time()
        if need_detect:
            body_candidates = sum(1 for t in raw_tracks if getattr(t, "kind", "") == "body")
            lost_for = (ts - self._lost_since) if self._lost_since > 0 else 0.0
            # HOG disabled by default in live room mode due false positives + CPU cost.
            include_hog = False
            detections = self._run_detector(frame, raw_tracks, include_hog=include_hog)
            # Inject fresh face hint from Pi as a soft reacquire prior.
            if isinstance(face_hint, dict):
                hint_bb = face_hint.get("bbox_xyxy") or []
                if isinstance(hint_bb, (list, tuple)) and len(hint_bb) == 4:
                    try:
                        x1, y1, x2, y2 = [float(v) for v in hint_bb]
                        fw = max(2.0, x2 - x1)
                        fh = max(2.0, y2 - y1)
                        cand = (x1 - (0.9 * fw), y1 - (0.5 * fh), fw * 2.8, fh * 3.7)
                        if self._plausible_person_box(frame.shape, cand):
                            detections.append(cand)
                    except Exception:
                        pass
            self._last_detect_ts = ts
        dbg.detect_ms = (time.time() - t_detect0) * 1000.0
        dbg.detector_backend = self._yolo_backend if self._yolo_loaded else "cascade_fallback"

        hint_center = None
        hint_person_bb = None
        hint_conf = 0.0
        if isinstance(face_hint, dict):
            hc = face_hint.get("center_xy") or []
            if isinstance(hc, (list, tuple)) and len(hc) == 2:
                try:
                    hint_center = (float(hc[0]), float(hc[1]))
                except Exception:
                    hint_center = None
            hb = face_hint.get("bbox_xyxy") or []
            if isinstance(hb, (list, tuple)) and len(hb) == 4:
                try:
                    x1, y1, x2, y2 = [float(v) for v in hb]
                    fw = max(2.0, x2 - x1)
                    fh = max(2.0, y2 - y1)
                    cand = (x1 - (0.9 * fw), y1 - (0.5 * fh), fw * 2.8, fh * 3.7)
                    if self._plausible_person_box(frame.shape, cand):
                        hint_person_bb = cand
                except Exception:
                    hint_person_bb = None
            try:
                hint_conf = float(face_hint.get("confidence") or 0.0)
            except Exception:
                hint_conf = 0.0

        if tracker_ok and tracker_bb is not None:
            # Don't trust tracker forever without fresh detector confirmation.
            if self._last_confirmed_ts > 0 and (ts - self._last_confirmed_ts) > 0.45:
                tracker_ok = False
            # If we have a fresh face hint, tracker center must stay near it.
            if tracker_ok and hint_center is not None:
                tcx, tcy = _bbox_center(tracker_bb)
                hd = math.hypot(tcx - hint_center[0], tcy - hint_center[1])
                if hd > (0.22 * math.hypot(frame_w, frame_h)):
                    tracker_ok = False
            # Hard plausibility guard to kill obvious drift (ceiling/wall boxes).
            if tracker_ok and (not self._plausible_person_box(frame.shape, tracker_bb)):
                tracker_ok = False
        dbg.detector_count = len(detections)

        selected_det = None
        gating_result = "none"
        t_gate0 = time.time()
        if detections:
            if pred_bb is not None:
                pred = pred_bb
            elif self._track_bbox is not None:
                pred = self._track_bbox
            else:
                fw, fh = frame.shape[1], frame.shape[0]
                pred = (fw * 0.35, fh * 0.18, fw * 0.30, fh * 0.70)
            ranked = sorted(
                detections,
                key=lambda d: (
                    math.hypot(_bbox_center(d)[0] - hint_center[0], _bbox_center(d)[1] - hint_center[1]) if hint_center is not None else 0.0,
                    -_iou(d, pred),
                    math.hypot(_bbox_center(d)[0] - _bbox_center(pred)[0], _bbox_center(d)[1] - _bbox_center(pred)[1]),
                ),
            )
            for det in ranked:
                if hint_center is not None:
                    dcx, dcy = _bbox_center(det)
                    if math.hypot(dcx - hint_center[0], dcy - hint_center[1]) > (0.45 * math.hypot(frame_w, frame_h)):
                        gating_result = "rej:hint_distance"
                        continue
                med_depth, _dstd, _ar, _bc, _c = self._depth_stats(depth_frame, frame.shape, det)
                depth_ok = True
                if self._depth_anchor_m > 0 and med_depth > 0:
                    depth_ok = abs(med_depth - self._depth_anchor_m) <= (0.8 if strict else 1.3)
                accepted, reason = self._gating(det, pred, strict=strict, depth_ok=depth_ok)
                gating_result = reason
                if accepted:
                    selected_det = det
                    break
            # Recovery override: when not in strict mode, prefer best detection over staying lost/drifted.
            if selected_det is None and (not strict) and ranked:
                selected_det = ranked[0]
                gating_result = "accepted:recovery_override"
            if selected_det is None and gating_result == "none":
                gating_result = "rejected:all"
        dbg.detector_boxes_xyxy = [list(_bbox_xyxy(d)) for d in detections[:16]]
        dbg.gate_rank_ms = (time.time() - t_gate0) * 1000.0

        measure_bb = None
        source_mode = "none"
        t_motion0 = time.time()
        if selected_det is not None:
            measure_bb = selected_det
            source_mode = "rgb_detector"
            self._bad_update_streak = 0
            self._last_confirmed_ts = ts
            if self._tracker is None:
                self._tracker = self._create_tracker()
            if self._tracker is not None:
                try:
                    self._tracker.init(frame, selected_det)
                except Exception:
                    pass
            dbg.detector_selected_xyxy = list(_bbox_xyxy(selected_det))
        elif hint_person_bb is not None and hint_conf >= 0.35:
            measure_bb = hint_person_bb
            source_mode = "face_hint"
            self._bad_update_streak = 0
            self._last_confirmed_ts = ts
            if self._tracker is None:
                self._tracker = self._create_tracker()
            if self._tracker is not None:
                try:
                    self._tracker.init(frame, hint_person_bb)
                except Exception:
                    pass
        elif tracker_ok and tracker_bb is not None:
            measure_bb = tracker_bb
            source_mode = "rgb_tracker"
            self._bad_update_streak = 0
        else:
            self._bad_update_streak += 1

        if measure_bb is not None:
            final_bb = self._motion_clamp(frame.shape, measure_bb, ts)
            self._track_bbox = final_bb
            self._output_bbox = final_bb
            self._last_update_ts = ts
            self._lost_since = 0.0
        else:
            # Occlusion grace with prediction.
            if self._output_bbox is not None:
                # Freeze + decay velocity to avoid runaway drift on missing detections.
                pred_now = self._output_bbox
                self._center_vel *= 0.35
                if pred_now is not None:
                    final_bb = self._motion_clamp(frame.shape, pred_now, ts)
                    self._output_bbox = final_bb
            if self._lost_since <= 0.0:
                self._lost_since = ts
            if self._output_bbox is None:
                dbg.state = "lost"
                dbg.source_mode = "none"
                dbg.reacquire_reason = reacq_reason
                dbg.gating_result = gating_result
                dbg.bad_update_streak = self._bad_update_streak
                return [], dbg
            final_bb = self._output_bbox
            source_mode = "kalman_predicted"
        dbg.motion_ms = (time.time() - t_motion0) * 1000.0

        # Depth consistency and fallback centroid blend.
        t_depth0 = time.time()
        med_depth, dstd, area_ratio, blob_conf, depth_cent = self._depth_stats(depth_frame, frame.shape, final_bb)
        if med_depth > 0:
            if self._depth_anchor_m <= 0:
                self._depth_anchor_m = med_depth
            else:
                self._depth_anchor_m = (0.88 * self._depth_anchor_m) + (0.12 * med_depth)
        depth_score = 0.0
        if med_depth > 0 and self._depth_anchor_m > 0:
            delta = abs(med_depth - self._depth_anchor_m)
            depth_score = _clamp(1.0 - (delta / 1.2), 0.0, 1.0) * _clamp(blob_conf, 0.0, 1.0)

        tracker_score = 1.0 if source_mode in ("rgb_tracker", "rgb_detector") else 0.45
        detector_agree = 0.0
        if selected_det is not None:
            detector_agree = _iou(final_bb, selected_det)
        elif tracker_bb is not None:
            detector_agree = 0.35
        fused_conf = (0.45 * tracker_score) + (0.30 * detector_agree) + (0.25 * depth_score)

        # If RGB is weak but depth looks stable, blend center toward depth centroid.
        if depth_cent != (0, 0):
            cx, cy = _bbox_center(final_bb)
            depth_c = np.array([float(depth_cent[0]), float(depth_cent[1])], dtype=np.float32)
            rgb_c = np.array([cx, cy], dtype=np.float32)
            blend = 0.0
            if fused_conf < 0.55:
                blend = _clamp((blob_conf - 0.35) * 1.6, 0.0, 0.75)
            if blend > 0:
                out_c = (rgb_c * (1.0 - blend)) + (depth_c * blend)
                x, y, w, h = final_bb
                final_bb = (
                    float(_clamp(out_c[0] - (w * 0.5), 0, frame_w - w)),
                    float(_clamp(out_c[1] - (h * 0.5), 0, frame_h - h)),
                    w,
                    h,
                )
                self._output_bbox = final_bb
                source_mode = "depth_fallback"
        dbg.depth_fusion_ms = (time.time() - t_depth0) * 1000.0

        track_xyxy = _bbox_xyxy(final_bb)
        cx, cy = _bbox_center(final_bb)
        tr = Track(
            person_id="track_0",
            center_xy=(int(cx), int(cy)),
            depth_m=float(med_depth if med_depth > 0 else (self._depth_anchor_m if self._depth_anchor_m > 0 else 2.0)),
            confidence=float(_clamp(fused_conf, 0.0, 1.0)),
            kind="fused",
            bbox_xyxy=track_xyxy,
        )

        occluded = self._lost_since > 0.0 and (ts - self._lost_since) < self._occlusion_grace_s
        if self._lost_since > 0.0 and (ts - self._lost_since) >= self._occlusion_grace_s:
            dbg.state = "lost"
            dbg.occluded = False
        else:
            dbg.state = "occluded" if occluded else "tracking"
            dbg.occluded = occluded

        dbg.source_mode = source_mode
        dbg.reacquire_reason = reacq_reason
        dbg.gating_result = gating_result
        dbg.tracker_score = round(float(tracker_score), 3)
        dbg.detector_agree = round(float(detector_agree), 3)
        dbg.depth_score = round(float(depth_score), 3)
        dbg.depth_blob_confidence = round(float(blob_conf), 3)
        dbg.fused_confidence = round(float(_clamp(fused_conf, 0.0, 1.0)), 3)
        dbg.bad_update_streak = int(self._bad_update_streak)
        dbg.predicted = source_mode == "kalman_predicted"
        dbg.depth_m = round(float(tr.depth_m), 3)
        _ = t_update0  # reserved if we later add total_update_ms

        overlay_tracks = [tr]
        overlay_tracks.extend(raw_tracks[:4])
        return overlay_tracks, dbg
