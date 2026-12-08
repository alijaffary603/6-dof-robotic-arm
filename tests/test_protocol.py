"""Serial protocol + RealArm, tested against a fake serial port (no hardware needed)."""

import numpy as np

from robot_assistant.hardware.protocol import decode_feedback, encode_command, joint_to_servo_deg
from robot_assistant.hardware.real_arm import RealArm


class FakeSerial:
    def __init__(self):
        self.written = bytearray()
        self.incoming = bytearray()
        self.closed = False

    def write(self, data):
        self.written += data

    @property
    def in_waiting(self):
        return len(self.incoming)

    def read(self, n):
        out, self.incoming = bytes(self.incoming[:n]), self.incoming[n:]
        return out

    def close(self):
        self.closed = True


def test_zero_joint_angle_maps_to_servo_center(cfg):
    for j in cfg.joints:
        assert joint_to_servo_deg(j, 0.0) == j.servo.center_deg


def test_encode_decode_round_trip(cfg):
    q = cfg.home + np.radians([10, -5, 20, 0, -15, 30])
    line = encode_command(cfg, q, gripper=0.5)
    assert line.startswith(b"J ") and line.endswith(b"\n") and b" G " in line
    # Firmware echoes the same angles back as feedback.
    angles = line.decode().split()[1:7]
    gripper_deg = line.decode().split()[8]
    parsed = decode_feedback(cfg, ("P " + " ".join(angles) + " " + gripper_deg).encode())
    assert parsed is not None
    q_back, g_back = parsed
    np.testing.assert_allclose(q_back, q, atol=np.radians(0.06))  # 0.1 deg formatting precision
    assert abs(g_back - 0.5) < 0.01


def test_decoder_ignores_other_lines(cfg):
    assert decode_feedback(cfg, b"READY") is None
    assert decode_feedback(cfg, b"P 1 2") is None
    assert decode_feedback(cfg, b"P a b c d e f") is None


def test_real_arm_sends_commands_and_reads_feedback(cfg):
    port = FakeSerial()
    arm = RealArm(cfg, connection=port)
    arm.command(cfg.home, gripper=1.0)
    assert port.written.startswith(b"J ")

    q_reported = cfg.home + np.radians([5, 0, 0, 0, 0, 0])
    echo = encode_command(cfg, q_reported, gripper=1.0).decode().replace("J", "P").replace(" G", "")
    port.incoming += b"READY\n" + echo.encode()
    np.testing.assert_allclose(arm.joint_positions(), q_reported, atol=np.radians(0.06))
    assert arm.last_feedback_time is not None

    arm.close()
    assert port.written.endswith(b"S\n") and port.closed


def test_real_arm_clamps_out_of_range_commands(cfg):
    port = FakeSerial()
    arm = RealArm(cfg, connection=port)
    arm.command(np.full(6, 10.0))  # radians, way past every limit
    sent = [float(x) for x in port.written.decode().split()[1:7]]
    for j, deg in zip(cfg.joints, sent):
        lo, hi = sorted(joint_to_servo_deg(j, np.radians(v)) for v in j.limits_deg)
        assert lo - 1e-6 <= deg <= hi + 1e-6
