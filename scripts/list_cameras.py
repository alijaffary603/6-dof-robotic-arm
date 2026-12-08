"""List the cameras macOS can see and which OpenCV index opens each one.

    python scripts/list_cameras.py

OpenCV doesn't report camera names, so this prints macOS's camera list and then
probes indices 0-5. To be sure which index is your iPhone, preview it:
    python scripts/hand_tracking_demo.py --camera <index>
"""

from __future__ import annotations

import json
import subprocess
import sys

import cv2


def macos_camera_names() -> list[str]:
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                             capture_output=True, text=True, timeout=15, check=True).stdout
        return [c.get("_name", "?") for c in json.loads(out).get("SPCameraDataType", [])]
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []


def main() -> None:
    if sys.platform == "darwin":
        names = macos_camera_names()
        print("Cameras macOS reports:")
        for name in names or ["(none found: is the iPhone nearby, unlocked, and signed in to the same Apple ID?)"]:
            print(f"  - {name}")
        print()

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    print("OpenCV indices:")
    found = False
    for i in range(6):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ok, frame = cap.read()
            res = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "opened, but no frame yet"
            print(f"  index {i}: {res}")
            found = True
        cap.release()
    if not found:
        print("  none. On macOS, allow camera access for your terminal / VS Code in")
        print("  System Settings > Privacy & Security > Camera, then try again.")


if __name__ == "__main__":
    main()
