"""The one interface every arm implements: simulated (MuJoCo) or real (serial).

Controllers, the safety shield and RL policies only ever talk to this, so the
exact same code runs in simulation and on hardware.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..kinematics import ArmChain


class ArmInterface(ABC):
    def __init__(self, chain: ArmChain):
        self.chain = chain

    @abstractmethod
    def joint_positions(self) -> np.ndarray:
        """Current joint angles in radians (measured in sim, estimated on hobby servos)."""

    @abstractmethod
    def command(self, q: np.ndarray, gripper: float | None = None) -> None:
        """Send joint targets (radians). gripper: 0 = closed, 1 = fully open, None = unchanged.

        Callers should pass targets through the SafetyShield first.
        """

    @abstractmethod
    def advance(self, dt: float) -> None:
        """Let dt seconds pass: SimArm simulates physics, RealArm waits in real time."""

    def measure(self, now: float):
        """Full reading for the control core (robot_assistant.control.ArmMeasurement).

        Default: positions only, everything else reported healthy. Real drivers override this.
        """
        from ..control import ArmMeasurement

        return ArmMeasurement(stamp=now, position=self.joint_positions(), torque_on=True)

    def set_torque(self, on: bool) -> None:
        """Switch the servos' holding torque on or off. Default: always on."""

    def clear_faults(self) -> None:
        """After an operator acknowledge: clear faults latched in the hardware itself. Default: none."""

    def tool_pose(self) -> np.ndarray:
        """4x4 world pose of the tool, from forward kinematics on the current joints."""
        return self.chain.fk(self.joint_positions())

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
