Robotic arm - MuJoCo model
==========================

Files
  arm.xml     the model (5 arm joints + parallel gripper, a floor and a 30 mm test cube)
  meshes/     STL of every part, exported from the SolidWorks assembly

Run it on a Mac (Terminal)
  1. One-time setup (needs Python 3.10+; get it from python.org or `brew install python`):
       python3 -m venv ~/mujoco-env
       source ~/mujoco-env/bin/activate
       pip install mujoco
  2. Open the model (cd into this folder first):
       source ~/mujoco-env/bin/activate
       python -m mujoco.viewer --mjcf=arm.xml

In the viewer
  - Right panel > Control: one slider per servo (yaw, shoulder, elbow, wrist_pitch, wrist_roll, gripper).
    All sliders at 0 = arm straight up. Gripper slider: positive closes, negative opens (0 = 34 mm gap, max open 55 mm).
  - The model starts in the pose saved in SolidWorks, then the servos drive it to the slider values.
  - Double-click a part to select it, Ctrl + right-drag to push it.
  - Backspace resets.

Joints (degrees; same limits as the SolidWorks limit mates)
  yaw          -180 .. 180   base turntable (rides on the marbles; marbles not simulated)
  shoulder      -33 .. 88
  elbow        -150 .. 8
  wrist_pitch   -88 .. 88
  wrist_roll   -180 .. 180
  gripper     -23.1 .. 33.5  drive-gear angle; gears + links keep both fingers parallel

Notes
  - Masses are estimates: printed parts at ~650 kg/m3 (PLA, ~40-50% infill), servos 55 g, bolts steel.
    Total ~1.17 kg. Weigh the real parts and edit the <inertial mass=...> lines if you want it exact.
  - Servo strength: forcerange 1.9 N*m (STS3215 at 7.4 V). Use 2.9 for the 12 V version.
  - Only the grip pads, the floor and the cube collide. The arm parts are visual only, so the arm can pass
    through itself and the floor - keep the poses sensible, like on the real arm.
