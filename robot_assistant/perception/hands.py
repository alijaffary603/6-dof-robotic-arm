"""Hand tracking with MediaPipe: 21 landmarks per hand + an open/closed palm gesture.

"Open palm" is the person's signal that they're ready to receive an object.

Note: MediaPipe's Left/Right label assumes a mirrored selfie image. For a
rear/non-mirrored camera the labels are swapped, so nothing here relies on them.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import PROJECT_ROOT

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

# MediaPipe hand landmark indices
WRIST = 0
FINGERS = {  # (MCP/base, PIP, DIP, TIP)
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
PALM = (0, 5, 9, 13, 17)  # wrist + finger bases: their average is a stable palm center
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)  # fmt: skip

STRAIGHT_DEG = 40.0  # finger bend below this -> extended
CURLED_DEG = 90.0  # finger bend above this -> curled


def finger_bend_degrees(world_landmarks: np.ndarray) -> dict[str, float]:
    """How bent each finger is: angle between base->middle-joint and middle-joint->tip. 0 = straight."""
    out = {}
    for name, (mcp, pip, _dip, tip) in FINGERS.items():
        v1 = world_landmarks[pip] - world_landmarks[mcp]
        v2 = world_landmarks[tip] - world_landmarks[pip]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        out[name] = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return out


def classify_gesture(world_landmarks: np.ndarray) -> str:
    """'open' (all four fingers extended), 'closed' (3+ curled), or 'other'. Thumb is ignored (unreliable)."""
    bends = finger_bend_degrees(world_landmarks)
    four = [bends[f] for f in ("index", "middle", "ring", "pinky")]
    if all(b < STRAIGHT_DEG for b in four):
        return "open"
    if sum(b > CURLED_DEG for b in four) >= 3:
        return "closed"
    return "other"


@dataclass
class Hand:
    landmarks_px: np.ndarray  # (21, 2) pixel coordinates
    landmarks_norm: np.ndarray  # (21, 3) x, y in 0..1 of the image; z is relative depth
    landmarks_world: np.ndarray  # (21, 3) meters, centered on the hand (shape, not position)
    handedness: str
    score: float
    gesture: str

    @property
    def palm_px(self) -> np.ndarray:
        return self.landmarks_px[list(PALM)].mean(axis=0)


def ensure_model(path: Path = DEFAULT_MODEL_PATH) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, num_hands: int = 2, min_confidence: float = 0.5):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(Path(model_path)))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def process(self, frame_bgr: np.ndarray, timestamp_s: float) -> list[Hand]:
        import mediapipe as mp

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ms = max(int(timestamp_s * 1000), self._last_ms + 1)  # MediaPipe needs strictly increasing time
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)

        h, w = frame_bgr.shape[:2]
        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            norm = np.array([[p.x, p.y, p.z] for p in lms], dtype=float)
            world = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[i]], dtype=float)
            cat = result.handedness[i][0] if i < len(result.handedness) and result.handedness[i] else None
            hands.append(
                Hand(
                    landmarks_px=norm[:, :2] * [w, h],
                    landmarks_norm=norm,
                    landmarks_world=world,
                    handedness=(cat.category_name or "?") if cat else "?",
                    score=float(cat.score or 0.0) if cat else 0.0,
                    gesture=classify_gesture(world),
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame: np.ndarray, hand: Hand) -> None:
    pts = hand.landmarks_px.astype(int)
    color = {"open": (60, 200, 60), "closed": (40, 40, 220)}.get(hand.gesture, (200, 160, 40))
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
    palm = hand.palm_px.astype(int)
    cv2.circle(frame, tuple(palm), 8, color, -1, cv2.LINE_AA)
    cv2.putText(frame, hand.gesture, (palm[0] + 12, palm[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
