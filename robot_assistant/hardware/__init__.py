from .base import ArmInterface

__all__ = ["ArmInterface", "Esp32Arm", "SimArm", "RealArm"]


def __getattr__(name):
    # Lazy imports: SimArm needs mujoco and RealArm needs pyserial; don't load both for either.
    if name == "SimArm":
        from .sim_arm import SimArm

        return SimArm
    if name == "Esp32Arm":
        from .esp32_arm import Esp32Arm

        return Esp32Arm
    if name == "RealArm":
        from .real_arm import RealArm

        return RealArm
    raise AttributeError(name)
