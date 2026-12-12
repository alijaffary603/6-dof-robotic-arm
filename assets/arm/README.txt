Robotic arm - MuJoCo model
==========================

Files
  arm.xml     the model (5 arm joints + the new "Pincher" gripper with its claw FIXED, a floor and a 30 mm cube)
  meshes/     STL of every part (mm; arm.xml scales them to m)

Where it came from (2026-12-12)
  - Base, turntable joint, upper arm (Arm1 v1), forearm (Arm2) and their servos: the 2026-12-07 SolidWorks
    export, unchanged.
  - Base plate (Base_Plate_v2), wrist (Arm3 v1 + Arm3 Servo bridge + the wrist-roll servo) and the whole new
    gripper: placed from the SolidWorks assembly "Assem2" (STEP AP214). The STEP was lined up with the old model
    through parts that did not change (Base, Servo2 Holder, Arm1 v1, Arm2: same part frames to 0.2 mm). Checked
    on the unchanged joints: each servo's shaft in the STEP lands on the old joint axis (0.000 deg; shoulder
    0.000 mm, elbow 0.001 mm, wrist pitch 0.15 mm).
  - The wrist-roll axis is the wrist-roll servo's shaft in the STEP. The gripper base sits on that servo's horn.
  - The claw's moving parts (cranks, tie links, jaws, pads, pivots, horn adapter) are at the half-open pose of
    the separate gripper STL export (36.8 mm between the pads, like the old model's 34 mm), lined up with the
    STEP gripper through its fixed parts (0.002 mm). The STEP has the claw wide open (72.9 mm).
  - Zero pose as before: every joint at 0 = arm straight up; wrist roll 0 = the jaws open front-to-back.

Run it on a Mac (Terminal), from the project folder
  .venv/bin/python -m mujoco.viewer --mjcf=assets/arm/arm.xml

In the viewer
  - Right panel > Control: one slider per servo (yaw, shoulder, elbow, wrist_pitch, wrist_roll). The claw has
    no slider: its mates are fixed in the CAD, so nothing in it moves (the sim tracks the opening as a number).
  - The model starts in the pose saved in SolidWorks, then the servos drive it to the slider values.

Joints (degrees; same limits as the SolidWorks limit mates of the 2026-12-07 export)
  yaw          -180 .. 180   base turntable (rides on the marbles; marbles not simulated)
  shoulder      -33 .. 88
  elbow        -150 .. 8
  wrist_pitch   -88 .. 88    NOT re-checked for Arm3 v1: confirm the new wrist's real limits
  wrist_roll   -180 .. 180

Notes
  - Masses are estimates: printed parts at ~650 kg/m3 (PLA, ~40-50% infill), servos 55 g, the gripper's M4 pins
    steel. Turntable 164 g, wrist 97 g, gripper 103 g. Weigh the real parts and edit the <inertial> lines.
  - Only the grip pads, the floor and the cube collide. The arm parts are visual only, so the arm can pass
    through itself and the floor - keep the poses sensible, like on the real arm.
  - When the claw moves in the CAD again: re-export with its joint, set gripper.joint in config/robot.yaml,
    then python scripts/import_arm_model.py --write.
