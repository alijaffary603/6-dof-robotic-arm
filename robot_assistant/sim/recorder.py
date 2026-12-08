"""Record a MuJoCo simulation to .mp4 (H.264, plays in QuickTime) or .gif, with text overlaid.

    rec = Recorder(model, data, Path("data/videos/demo.mp4"), fps=30)
    while sim_running:
        ...step the sim...
        if rec.due(data.time):
            rec.capture([f"t = {data.time:.1f} s", "shield: following"])
    rec.save()

MP4 frames go straight to disk as they're captured; GIF frames are kept in memory until save()
(GIFs are small).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

# (center xyz, radius m, rgba 0..1): extra spheres drawn into the frame only (not in the physics).
Sphere = tuple[Sequence[float], float, Sequence[float]]


@dataclass
class Camera:
    lookat: tuple[float, float, float] = (0.22, 0.0, 0.2)
    distance: float = 1.1
    azimuth: float = 120.0
    elevation: float = -15.0


class Recorder:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, path: Path, fps: int = 30,
                 width: int = 960, height: int = 540, camera: Camera | None = None):
        self.model, self.data, self.path, self.fps = model, data, Path(path), fps
        self.gif = self.path.suffix.lower() == ".gif"
        self.renderer = mujoco.Renderer(model, height, width)
        cam = camera or Camera()
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = cam.lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = cam.distance, cam.azimuth, cam.elevation
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[2] = 1  # show the tool point
        self.count = 0
        self._gif_frames: list[np.ndarray] = []
        self._writer = None
        self._next_t = 0.0

    def due(self, t: float) -> bool:
        """True once per frame period of simulated time."""
        if t + 1e-9 < self._next_t:
            return False
        self._next_t += 1.0 / self.fps
        return True

    def capture(self, lines: Sequence[str], spheres: Sequence[Sphere] = ()) -> None:
        import cv2

        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.cam, self.opt)
        scene = self.renderer.scene
        for center, radius, rgba in spheres:
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([radius, 0.0, 0.0]), np.asarray(center, dtype=float),
                                np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
            scene.ngeom += 1
        rgb = self.renderer.render().copy()
        k = rgb.shape[1] / 960  # text sized for 960 px wide, scaled for other sizes
        thick = max(1, round(2 * k))
        for i, text in enumerate(lines):
            org = (round(10 * k), round(24 * k * (i + 1)))
            cv2.putText(rgb, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(rgb, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (255, 255, 255), thick, cv2.LINE_AA)
        self.count += 1
        if self.gif:
            self._gif_frames.append(rgb)
            return
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = rgb.shape[:2]
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"avc1"), self.fps, (w, h))
            if not self._writer.isOpened():
                raise RuntimeError(f"could not open a video writer for {self.path}")
        self._writer.write(rgb[:, :, ::-1])  # RGB -> BGR

    def save(self) -> None:
        if self.count == 0:
            raise RuntimeError("no frames captured")
        if self.gif:
            from PIL import Image

            self.path.parent.mkdir(parents=True, exist_ok=True)
            images = [Image.fromarray(f) for f in self._gif_frames]
            images[0].save(self.path, save_all=True, append_images=images[1:], duration=round(1000 / self.fps),
                           loop=0, optimize=True)
            self._gif_frames.clear()
        else:
            self._writer.release()
            self._writer = None
        self.renderer.close()
