"""Live hand tracking from your iPhone (Continuity Camera) or any camera.

    python scripts/hand_tracking_demo.py                       # camera from config (cameras.main)
    python scripts/hand_tracking_demo.py --camera 1            # a different webcam index
    python scripts/hand_tracking_demo.py --camera http://...   # a streaming app's URL
    python scripts/hand_tracking_demo.py --record data/hand_paths/session1.jsonl

Shows the 21 hand landmarks, the palm center, and the gesture (open palm =
"ready to receive"). --record saves timestamped hand data, one JSON object per
line; these recordings become the "real human motion" the RL policy trains on.

Keys: q or Esc = quit, r = pause/resume recording
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from robot_assistant.config import load_config
from robot_assistant.perception.camera import CameraStream
from robot_assistant.perception.filters import OneEuroFilter
from robot_assistant.perception.hands import HandTracker, draw_hand


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", help="webcam index or stream URL (default: cameras.main in config)")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--mirror", action="store_true", help="flip the image like a selfie camera")
    ap.add_argument("--record", type=Path, help="save hand data to this .jsonl file")
    args = ap.parse_args()

    cfg = load_config()
    main_cam = cfg.cameras.get("main")
    source = args.camera if args.camera is not None else (main_cam.source if main_cam else 0)
    width = args.width or (main_cam.width if main_cam else None)
    height = args.height or (main_cam.height if main_cam else None)

    rec = None
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        rec = args.record.open("a")
    recording = rec is not None

    with CameraStream(source, width, height) as cam, HandTracker() as tracker:
        cam.wait_for_frame()
        w, h = cam.resolution
        print(f"Camera {source!r} at {w}x{h}. Press q to quit.")
        if rec:
            rec.write(json.dumps({"type": "header", "source": str(source), "width": w, "height": h,
                                  "created": time.time()}) + "\n")
        palm_filter = OneEuroFilter(min_cutoff=1.0, beta=0.01)  # pixel units
        last_seq, proc_fps, last_done = -1, 0.0, None

        while True:
            frame, ts, seq = cam.latest()
            if frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq
            if args.mirror:
                frame = cv2.flip(frame, 1)
            frame = frame.copy()

            hands = tracker.process(frame, ts)
            done = time.monotonic()
            latency_ms = (done - ts) * 1000
            if last_done is not None:
                inst = 1.0 / max(done - last_done, 1e-6)
                proc_fps = inst if proc_fps == 0 else 0.9 * proc_fps + 0.1 * inst
            last_done = done

            for hand in hands:
                draw_hand(frame, hand)
            if hands:
                smooth = palm_filter(hands[0].palm_px, ts).astype(int)
                cv2.circle(frame, tuple(smooth), 14, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                palm_filter.reset()

            if recording:
                rec.write(json.dumps({
                    "t": ts,
                    "hands": [{
                        "palm_px": hand.palm_px.round(2).tolist(),
                        "gesture": hand.gesture,
                        "score": round(hand.score, 3),
                        "landmarks_norm": hand.landmarks_norm.round(5).tolist(),
                        "landmarks_world": hand.landmarks_world.round(5).tolist(),
                    } for hand in hands],
                }) + "\n")

            hud = f"camera {cam.fps:4.1f} fps | tracking {proc_fps:4.1f} fps | latency {latency_ms:5.1f} ms | hands {len(hands)}"
            cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            if recording:
                cv2.circle(frame, (w - 30, 26), 9, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.imshow("Hand tracking  (q: quit, r: record on/off)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r") and rec:
                recording = not recording
                print("recording" if recording else "recording paused")

    if rec:
        rec.close()
        print(f"Saved hand data to {args.record}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
