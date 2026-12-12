"""Push-to-talk voice control for the runner: listen on a background thread, apply on the control thread.

Listening and transcribing take a second or two, so they run on their own thread: the control loop never
waits for them (a stalled loop would trip the board's watchdog).
"""

from __future__ import annotations

import queue
import threading

from ..control import RobotEvent
from .commands import Command, parse

EVENTS = {"hold": RobotEvent.HOLD, "resume": RobotEvent.RESUME, "stop": RobotEvent.STOP}


def apply(command: Command, request_event, handover=None) -> str:
    """Carry out a parsed command. request_event(RobotEvent) queues an event for the control core;
    handover is the HandoverTask, if that task is running. Returns what happened, for the log."""
    if command.kind == "handover":
        if handover is None:
            return "no handover task running (start run_arm.py with --task handover)"
        handover.request(command.tool)
        return handover.last_message
    request_event(EVENTS[command.kind])
    return command.kind


class VoiceControl:
    def __init__(self, tools: list[str], model: str = "base.en", spellings: dict[str, list[str]] | None = None):
        from .speech import Transcriber

        self.tools = list(tools)
        self.spellings = spellings or {}
        self.transcriber = Transcriber(model)  # loads the model now (seconds), not on the first command
        self.results: queue.Queue[tuple[str, Command | None, float]] = queue.Queue()
        self._busy = threading.Event()

    @property
    def listening(self) -> bool:
        return self._busy.is_set()

    def listen(self) -> bool:
        """Start listening for one utterance in the background. False if already listening."""
        if self._busy.is_set():
            return False
        self._busy.set()
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self) -> None:
        from .speech import record_utterance

        try:
            text, took = self.transcriber.transcribe(record_utterance())
            self.results.put((text, parse(text, self.tools, self.spellings), took))
        except Exception as e:  # a microphone problem must not take the runner down
            self.results.put((f"(voice error: {e})", None, 0.0))
        finally:
            self._busy.clear()

    def poll(self) -> list[tuple[str, Command | None, float]]:
        out = []
        while not self.results.empty():
            out.append(self.results.get_nowait())
        return out
