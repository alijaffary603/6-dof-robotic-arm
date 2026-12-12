"""Voice commands: the phrase parser (what it accepts and, more importantly, rejects), end-of-speech
detection, wiring into the control core, and real audio -> Whisper -> command where available."""

import shutil
import subprocess

import numpy as np
import pytest

from robot_assistant.control import ControlCore, RobotEvent, RobotState
from robot_assistant.voice import Command, parse
from robot_assistant.voice.control import apply
from robot_assistant.voice.speech import SAMPLE_RATE, Endpointer

TOOLS = ["screwdriver"]


@pytest.mark.parametrize("said", [
    "hand me the screwdriver", "Hand me the screwdriver.", "give me the screw driver please",
    "Can I have the screwdriver?", "could i get the screwdriver", "I need the screwdriver",
    "pass me my screwdriver", "Robot, hand me the screwdriver please", "hey robot, can I have the screwdriver",
    "can you hand me the screwdriver", "could you please pass me the screwdriver", "would you give me the screwdriver",
])
def test_handover_phrasings(said):
    assert parse(said, TOOLS) == Command("handover", "screwdriver")


@pytest.mark.parametrize("said, kind", [
    ("stop", "hold"), ("Stop!", "hold"), ("stop stop", "hold"), ("hold on", "hold"), ("wait", "hold"),
    ("freeze", "hold"), ("stop it", "hold"), ("please stop", "hold"), ("stop now", "hold"),
    ("resume", "resume"), ("continue", "resume"), ("keep going", "resume"), ("go ahead please", "resume"),
    ("cancel", "stop"), ("never mind", "stop"), ("forget it", "stop"), ("that's all", "stop"),
])
def test_control_phrasings(said, kind):
    assert parse(said, TOOLS) == Command(kind)


@pytest.mark.parametrize("said", [
    "", "   ", "what time is it", "hand me something", "hand me it", "the screwdriver",
    "don't stop", "do not hand me the screwdriver", "stop the screwdriver", "let go", "release it",
    "drop it", "go home", "uh", "hand me the", "hand me the big heavy red metal hammer",
])
def test_rejects_anything_else_instead_of_guessing(said):
    assert parse(said, TOOLS) is None


def test_two_objects_in_one_request_is_ambiguous():
    assert parse("hand me the screwdriver or the pliers", ["screwdriver", "pliers"]) is None
    assert parse("hand me the airpods and the cup", ["airpods", "cup"]) is None


@pytest.mark.parametrize("said, wanted", [
    ("hand me the airpods", "airpods"), ("can you pass me my air pods", "airpods"),
    ("give me the earbuds case please", "airpods"), ("I need the cup", "cup"), ("hand me the paper cup", "cup"),
    ("hand me the hammer", "hammer"), ("could you give me the red mug", "red mug"),
])
def test_any_object_name_passes_through_and_known_ones_are_normalized(said, wanted):
    """Open vocabulary: whatever is named goes to the camera; the catalog decides if it's allowed."""
    spellings = {"airpods": ["air pods", "earbuds case"], "cup": ["paper cup"]}
    assert parse(said, ["screwdriver", "airpods", "cup"], spellings) == Command("handover", wanted)


def _tone(seconds, amplitude):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _feed(ep, audio, chunk=0.05):
    n = int(chunk * SAMPLE_RATE)
    for i in range(0, len(audio), n):
        if ep.push(audio[i:i + n]):
            return (i + n) / SAMPLE_RATE
    return None


def test_endpointer_stops_soon_after_the_speaker_does():
    audio = np.concatenate([_tone(0.3, 0.0), _tone(0.8, 0.2), _tone(3.0, 0.0)])
    stopped_at = _feed(Endpointer(), audio)
    assert stopped_at == pytest.approx(0.3 + 0.8 + 0.4, abs=0.06)


def test_endpointer_gives_up_on_silence_and_caps_long_speech():
    assert _feed(Endpointer(), _tone(5.0, 0.0)) == pytest.approx(2.5, abs=0.06)
    assert _feed(Endpointer(), _tone(6.0, 0.2)) == pytest.approx(4.0, abs=0.06)


def test_voice_commands_drive_the_control_core_and_the_handover(real_cfg):
    from robot_assistant.hardware import SimArm
    from robot_assistant.skills.handover_task import HandoverTask

    arm = SimArm(real_cfg)
    task = HandoverTask(real_cfg, arm.chain)
    core = ControlCore(real_cfg, arm.chain, task, 0.02)

    def tick(n=3):
        for _ in range(n):
            out = core.update(arm.time, arm.measure(arm.time), None)
            arm.set_torque(out.torque)
            arm.command(out.q_command, gripper=out.gripper)
            arm.advance(0.02)

    core.request(RobotEvent.ENABLE)
    core.request(RobotEvent.START)
    tick()
    assert core.state == RobotState.ACTIVE
    assert apply(Command("handover", "screwdriver"), core.request, task).startswith("handing over the screwdriver")
    tick()
    assert task.phase == "to_rack"
    assert "busy" in apply(Command("handover", "screwdriver"), core.request, task)
    apply(Command("hold"), core.request, task)
    tick()
    assert core.state == RobotState.HOLDING
    apply(Command("resume"), core.request, task)
    tick()
    assert core.state == RobotState.ACTIVE
    apply(Command("stop"), core.request, task)
    tick()
    assert core.state == RobotState.READY
    assert "no handover task" in apply(Command("handover", "screwdriver"), core.request, None)


@pytest.mark.skipif(shutil.which("say") is None, reason="needs macOS `say` to synthesize speech")
def test_real_speech_audio_end_to_end(tmp_path):
    """macOS speaks each phrase into a file; Whisper transcribes it; the parser maps it."""
    pytest.importorskip("faster_whisper")
    from robot_assistant.voice.speech import Transcriber

    transcriber = Transcriber("base.en")
    cases = {"Hand me the screwdriver": Command("handover", "screwdriver"), "Stop": Command("hold"),
             "Can I have the screwdriver please": Command("handover", "screwdriver"),
             "Resume": Command("resume"), "Cancel": Command("stop"), "What time is it": None}
    for i, (phrase, expected) in enumerate(cases.items()):
        clip = tmp_path / f"clip{i}.aiff"
        subprocess.run(["say", "-o", str(clip), phrase], check=True)
        text, _ = transcriber.transcribe(str(clip))
        assert parse(text, TOOLS) == expected, f"{phrase!r} was heard as {text!r}"
