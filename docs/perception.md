# Hand tracking in the robot's frame

The arm needs the palm's position **in robot coordinates** (meters, origin on the base axis at table height, x
forward, z up). With one iPhone:

1. **MediaPipe** finds 21 hand landmarks. Each comes both in pixels and in meters relative to the hand, which
   describes its shape but not its position.
2. **solvePnP** matches the two: a hand of known shape that looks small must be far away. That gives the palm in the
   camera frame. It needs the camera's intrinsics.
3. **The camera's pose** relative to the robot, from a printed ArUco marker at a measured spot, moves it into the
   robot frame.
4. A **One-Euro filter** smooths it, and it is stamped with the frame's capture time in the control loop's clock, so
   camera latency counts against the safety shield's perception timeout.

Code: [`perception/hand3d.py`](../robot_assistant/perception/hand3d.py) and
[`perception/live.py`](../robot_assistant/perception/live.py). Calibration:
[`scripts/calibrate_camera.py`](../scripts/calibrate_camera.py).

## Setup (once per camera placement)
```bash
python scripts/calibrate_camera.py print                     # data/print/checkerboard.png + marker.png
python scripts/calibrate_camera.py intrinsics --square 0.025 # MEASURED square size, m; grab 15+ views
python scripts/calibrate_camera.py locate --x 0.30 --y 0     # marker flat on the table at (0.30, 0)
python scripts/run_arm.py --hand camera                      # sim arm follows your real hand
```
- Print at 100% and **measure** the checkerboard square and the marker's black square with a ruler.
- Lock the iPhone's zoom and resolution. Changing either means redoing `intrinsics`. Moving the camera means redoing
  `locate`.
- Marker placement: printed side up, center at (`--x`, `--y`) in robot meters, the printed "right →" pointing along
  robot +x (or pass `--yaw`). A 1 cm placement error moves every hand estimate by 1 cm, so measure carefully.

## Accuracy: what is known and what isn't
- On synthetic projections the math is exact. With 1 px of landmark noise at 0.6 m the median error is under 2 cm
  (`tests/test_hand3d.py`).
- **Real accuracy is unmeasured.** It depends on how well MediaPipe's hand-shape estimate fits a real hand, on lighting
  and on the hand's angle. Depth (distance from the camera) is the weak axis. Measure it before trusting it: hold a
  hand at marked spots on the table and compare.
- Fits with more than 8 px reprojection error are thrown away, for example when the hand is partly hidden.
- Two cameras (`perception/triangulate.py`) avoid the hand-size assumption. That needs both cameras calibrated into
  the same frame, which isn't wired up yet.
