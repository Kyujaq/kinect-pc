"""Video/track sources for Kinect hub."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional

import cv2
import numpy as np


@dataclass
class Track:
    person_id: str
    center_xy: tuple[int, int]
    depth_m: float
    confidence: float
    kind: str = "unknown"
    bbox_xyxy: Optional[tuple[int, int, int, int]] = None


class VideoSource:
    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def read(self) -> tuple[Optional[np.ndarray], list[Track]]:
        raise NotImplementedError

    def read_depth(self) -> Optional[np.ndarray]:
        return None

    @property
    def name(self) -> str:
        raise NotImplementedError


class OpenCvSource(VideoSource):
    def __init__(self, index: int = 0):
        self._index = index
        self._cap: Optional[cv2.VideoCapture] = None
        self._face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    @property
    def name(self) -> str:
        return "opencv_webcam"

    def start(self) -> None:
        # On Windows, DirectShow is often more stable than MSMF for USB webcams.
        self._cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        if not self._cap or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self._index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self._cap.set(cv2.CAP_PROP_FPS, 15)

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None

    def read(self) -> tuple[Optional[np.ndarray], list[Track]]:
        if self._cap is None:
            return None, []
        ok, frame = self._cap.read()
        if not ok:
            return None, []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._face.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))
        tracks: list[Track] = []
        for idx, (x, y, w, h) in enumerate(faces):
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            tracks.append(
                Track(
                    person_id=f"face_{idx}",
                    center_xy=(cx, cy),
                    depth_m=1.8,
                    confidence=0.7,
                    kind="face",
                    bbox_xyxy=(int(x), int(y), int(x + w), int(y + h)),
                )
            )
        return frame, tracks


class KinectV2Source(VideoSource):
    def __init__(self):
        self._kinect = None
        self._runtime = None
        self._has_body = False
        self._face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._last_depth: Optional[np.ndarray] = None
        self._enable_face_fallback = (os.getenv("GK_KINECT_FACE_FALLBACK", "0") or "0").strip() in ("1", "true", "yes")

    @property
    def name(self) -> str:
        return "kinect_v2"

    def start(self) -> None:
        from pykinect2 import PyKinectRuntime, PyKinectV2  # type: ignore

        self._runtime = PyKinectRuntime
        self._kinect = PyKinectRuntime.PyKinectRuntime(
            PyKinectV2.FrameSourceTypes_Color | PyKinectV2.FrameSourceTypes_Body | PyKinectV2.FrameSourceTypes_Depth
        )
        self._has_body = True

    def stop(self) -> None:
        if self._kinect is not None:
            try:
                self._kinect.close()
            except Exception:
                pass
        self._kinect = None
        self._runtime = None

    def _read_color(self) -> Optional[np.ndarray]:
        if self._kinect is None:
            return None
        if not self._kinect.has_new_color_frame():
            return None
        frame = self._kinect.get_last_color_frame()
        if frame is None:
            return None
        frame = frame.reshape((1080, 1920, 4)).astype(np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def _read_tracks(self) -> list[Track]:
        tracks: list[Track] = []
        if self._kinect is None or not self._kinect.has_new_body_frame():
            return tracks
        bodies = self._kinect.get_last_body_frame()
        if bodies is None:
            return tracks
        try:
            count = self._kinect.max_body_count
        except Exception:
            count = 6
        for i in range(count):
            body = bodies.bodies[i]
            if not body.is_tracked:
                continue
            # Coordinates are in meters, relative to sensor.
            spine = body.joints[20]  # SpineShoulder
            x = float(spine.Position.x)
            y = float(spine.Position.y)
            z = float(spine.Position.z) if spine.Position.z > 0 else 2.0
            # Project to rough 2D for UI and tracking fallback.
            cx = int(960 + (x * 500))
            cy = int(540 - (y * 500))
            shoulder_span = abs(float(body.joints[8].Position.x) - float(body.joints[4].Position.x))
            bw = int(max(110, min(620, 260 + (shoulder_span * 900))))
            bh = int(max(180, min(840, bw * 1.8)))
            x1 = int(max(0, cx - (bw // 2)))
            y1 = int(max(0, cy - int(bh * 0.35)))
            x2 = int(min(1919, cx + (bw // 2)))
            y2 = int(min(1079, y1 + bh))
            tracks.append(
                Track(
                    person_id=f"kinect_body_{i}",
                    center_xy=(cx, cy),
                    depth_m=z,
                    confidence=0.9,
                    kind="body",
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return tracks

    def _read_depth(self) -> Optional[np.ndarray]:
        if self._kinect is None:
            return None
        if not self._kinect.has_new_depth_frame():
            return self._last_depth
        depth = self._kinect.get_last_depth_frame()
        if depth is None:
            return self._last_depth
        try:
            d = depth.reshape((424, 512)).astype(np.uint16)
            self._last_depth = d
        except Exception:
            pass
        return self._last_depth

    def read(self) -> tuple[Optional[np.ndarray], list[Track]]:
        frame = self._read_color()
        self._read_depth()
        tracks = self._read_tracks()
        if frame is not None and (not tracks) and self._enable_face_fallback:
            # Fallback target extraction from color stream when body frames are unavailable.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(36, 36))
            fh, fw = frame.shape[:2]
            for idx, (x, y, w, h) in enumerate(faces[:2]):
                cx = int(x + w / 2)
                cy = int(y + h / 2)
                area_ratio = (w * h) / float(max(1, fw * fh))
                if cy >= int(fh * 0.9):
                    continue
                if area_ratio < 0.002 or area_ratio > 0.22:
                    continue
                tracks.append(
                    Track(
                        person_id=f"kinect_face_{idx}",
                        center_xy=(cx, cy),
                        depth_m=2.0,
                        confidence=0.55,
                        kind="face_fallback",
                        bbox_xyxy=(int(x), int(y), int(x + w), int(y + h)),
                    )
                )
        return frame, tracks

    def read_depth(self) -> Optional[np.ndarray]:
        return self._last_depth


def make_source(prefer_kinect: bool, fallback_index: int, allow_fallback: bool = True) -> VideoSource:
    kinect_error = ""
    if prefer_kinect:
        try:
            src = KinectV2Source()
            src.start()
            return src
        except Exception as exc:
            kinect_error = str(exc)
            if not allow_fallback:
                raise RuntimeError(kinect_error or "kinect_init_failed")
    src = OpenCvSource(index=fallback_index)
    src.start()
    setattr(src, "fallback_reason", kinect_error)
    return src
