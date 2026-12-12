"""Find tools by NAME in a camera image and place them in the robot's frame.

    detector = ObjectDetector()                                    # downloads the models once (~1 GB)
    found = detector.find(image_bgr, ["screwdriver", "pliers"])    # -> [Detection(label, score, box, mask)]
    sighting = locate_tool(found[0], camera_calibration, plane_z=0.10)
    # -> where it lies on the tray (robot frame), which way its handle points, how long it is

  1. OWLv2, an open-vocabulary detector: give it object names, it finds them. No training data.
  2. SAM 2 outlines the object inside that box.
  3. The outline's long axis is the tool's direction; the thicker end is the handle.
  4. One calibrated camera is enough for objects lying on a known surface: each pixel's viewing ray
     meets the tray plane at exactly one point (camera pose from perception/hand3d.py's ArUco step).

Steps 3-4 are plain geometry (tested on synthetic images); steps 1-2 are pre-trained models whose
accuracy on OUR tools has to be checked on real iPhone photos (scripts/find_tools.py).
Needs: pip install -e ".[vision]".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .hand3d import CameraCalibration

DETECTOR = "google/owlv2-base-patch16-ensemble"
SEGMENTER = "facebook/sam2.1-hiera-tiny"


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    mask: np.ndarray | None = None  # (H, W) bool


@dataclass
class ToolAxis2D:
    center: np.ndarray  # pixel (u, v) of the mask's centroid
    direction: np.ndarray  # unit vector in pixels, pointing toward the HANDLE end
    length: float  # pixels, end to end along the axis
    handle_end: np.ndarray  # pixel
    tip_end: np.ndarray  # pixel
    width: float = 0.0  # pixels across the axis at the widest part (95th percentile)


@dataclass
class ToolSighting:
    label: str
    score: float
    center: np.ndarray  # m, robot frame, on the tray plane
    handle_direction: np.ndarray  # unit vector (horizontal), from the tip toward the handle
    length: float  # m
    handle_end: np.ndarray  # m, robot frame
    tip_end: np.ndarray  # m, robot frame
    width: float = 0.0  # m across the axis at the widest part (what the gripper has to span)


class ObjectDetector:
    """OWLv2 (find by name) + SAM 2 (outline). Runs on the Mac's GPU (MPS) when available."""

    def __init__(self, detector: str = DETECTOR, segmenter: str = SEGMENTER, device: str | None = None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor, Sam2Model, Sam2Processor

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.det_processor = Owlv2Processor.from_pretrained(detector)
        self.det_model = Owlv2ForObjectDetection.from_pretrained(detector).to(self.device).eval()
        self.seg_processor = Sam2Processor.from_pretrained(segmenter)
        self.seg_model = Sam2Model.from_pretrained(segmenter).to(self.device).eval()

    def detect(self, image_bgr: np.ndarray, names: list[str], threshold: float = 0.15) -> list[Detection]:
        """The best box for each name that scores above `threshold` (others are left out)."""
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        queries = [[f"a photo of a {n}" for n in names]]
        inputs = self.det_processor(text=queries, images=rgb, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.det_model(**inputs)
        # OWLv2 pads the image to a square; boxes come back in that padded frame.
        side = max(rgb.size)
        results = self.det_processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=[(side, side)])[0]
        best: dict[int, Detection] = {}
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            i, s = int(label), float(score)
            if i not in best or s > best[i].score:
                x0, y0, x1, y1 = (float(v) for v in box)
                w, h = rgb.size
                best[i] = Detection(names[i], s, (max(0, x0), max(0, y0), min(w, x1), min(h, y1)))
        return sorted(best.values(), key=lambda d: -d.score)

    def segment(self, image_bgr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.seg_processor(images=rgb, input_boxes=[[list(box)]], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.seg_model(**inputs, multimask_output=False)
        masks = self.seg_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        return masks[0, 0].numpy().astype(bool)

    def find(self, image_bgr: np.ndarray, names: list[str], threshold: float = 0.15) -> list[Detection]:
        found = self.detect(image_bgr, names, threshold)
        for d in found:
            d.mask = self.segment(image_bgr, d.box)
        return found


def tool_axis(mask: np.ndarray) -> ToolAxis2D:
    """Long axis of a tool's outline, and which end is the handle (the thicker one)."""
    v, u = np.nonzero(mask)
    if len(u) < 20:
        raise ValueError("mask too small to find an axis")
    pts = np.column_stack([u, v]).astype(float)
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    axis, normal = vt[0], vt[1]
    along = (pts - center) @ axis
    across = (pts - center) @ normal
    lo, hi = along.min(), along.max()
    # Width near each end (outer 30% of the length): the handle is the wider end.
    span = hi - lo
    near_hi, near_lo = along > hi - 0.3 * span, along < lo + 0.3 * span
    width = lambda sel: np.percentile(across[sel], 95) - np.percentile(across[sel], 5)  # noqa: E731
    if width(near_lo) > width(near_hi):
        axis, (lo, hi) = -axis, (-hi, -lo)
    full_width = float(np.percentile(across, 97.5) - np.percentile(across, 2.5))
    return ToolAxis2D(center, axis, float(hi - lo), center + hi * axis, center + lo * axis, full_width)


def pixel_to_plane(cal: CameraCalibration, uv: np.ndarray, plane_z: float) -> np.ndarray:
    """Where the viewing ray through pixel `uv` meets the horizontal plane z = plane_z (robot frame)."""
    if not cal.located:
        raise ValueError("camera not located relative to the robot: run scripts/calibrate_camera.py locate")
    norm = cv2.undistortPoints(np.asarray(uv, dtype=np.float64).reshape(1, 1, 2), cal.K, cal.dist).reshape(2)
    ray = cal.R_robot_cam @ np.array([norm[0], norm[1], 1.0])
    origin = cal.t_robot_cam
    if abs(ray[2]) < 1e-9:
        raise ValueError("ray is parallel to the plane")
    s = (plane_z - origin[2]) / ray[2]
    if s <= 0:
        raise ValueError("the plane is behind the camera")
    return origin + s * ray


def locate_tool(detection: Detection, cal: CameraCalibration, plane_z: float) -> ToolSighting:
    """Place a detected, outlined tool lying on the plane z = plane_z in the robot's frame."""
    if detection.mask is None:
        raise ValueError("detection has no mask (use ObjectDetector.find)")
    ax = tool_axis(detection.mask)
    handle = pixel_to_plane(cal, ax.handle_end, plane_z)
    tip = pixel_to_plane(cal, ax.tip_end, plane_z)
    center = pixel_to_plane(cal, ax.center, plane_z)
    normal_px = np.array([-ax.direction[1], ax.direction[0]])
    side_a = pixel_to_plane(cal, ax.center + 0.5 * ax.width * normal_px, plane_z)
    side_b = pixel_to_plane(cal, ax.center - 0.5 * ax.width * normal_px, plane_z)
    d = handle - tip
    return ToolSighting(detection.label, detection.score, center, d / np.linalg.norm(d), float(np.linalg.norm(d)),
                        handle, tip, float(np.linalg.norm(side_a - side_b)))
