"""Turn what someone said into one of a FIXED set of commands, or nothing.

    parse("hand me the screwdriver", tools=["screwdriver"]) -> Command("handover", "screwdriver")
    parse("stop!")                                          -> Command("hold")
    parse("what's the weather")                             -> None   (rejected, never guessed)

Voice only ever issues the same commands as the keyboard, so every motion still goes through the
control core's states and the safety shield. Deliberately NOT supported:
  - "let go" / "release": a misheard phrase must never drop a tool. Release happens only when the
    grab detector feels the person pull on the handle.
  - Free-form instructions. A language model could later map free phrasing onto THIS list (and only
    this list); it would never command motion directly.
A spoken "stop" is a convenience, not a safety function: the e-stop and soft-stop button are.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

KINDS = ("handover", "hold", "resume", "stop")  # stop = end the task, come to rest


@dataclass(frozen=True)
class Command:
    kind: str  # one of KINDS
    tool: str | None = None  # for "handover"

    def describe(self) -> str:
        return f"hand over the {self.tool}" if self.kind == "handover" else self.kind


# Whole-phrase patterns, checked after normalizing (lowercase, no punctuation, single spaces).
_HOLD = r"(stop|hold on|hold it|hold|wait|freeze|pause|halt)"
_RESUME = r"(resume|continue|carry on|go on|keep going|go ahead)"
# Ends the task: the arm comes to rest where it is (it does NOT drive home), so no "go home" phrases.
_STOP = r"(cancel|cancel that|never mind|nevermind|forget it|that's all|that is all|we're done|all done)"
_HANDOVER = (r"((can|could|would|will) you (please )?(hand|give|pass|get|bring) me|"
             r"hand me|give me|pass me|get me|bring me|can i have|could i have|can i get|could i get|"
             r"i need|i want|may i have)")
_POLITE = r"(please|thanks|thank|you|hey|robot|okay|ok|now|the|a|an|my)"

# Things speech recognizers commonly write for tool names.
SPELLINGS = {"screwdriver": ["screwdriver", "screw driver", "screw-driver", "screwdrivers"]}


def normalize(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_politeness(text: str) -> str:
    words = text.split()
    while words and re.fullmatch(_POLITE, words[0]):
        words.pop(0)
    while words and re.fullmatch(_POLITE, words[-1]):
        words.pop()
    return " ".join(words)


def _tool_in(text: str, tools: list[str]) -> str | None:
    found = []
    for tool in tools:
        names = SPELLINGS.get(tool, [tool])
        if any(re.search(rf"\b{re.escape(normalize(n))}\b", text) for n in names):
            found.append(tool)
    return found[0] if len(found) == 1 else None  # two tools named: ambiguous, so reject


def parse(text: str, tools: list[str] = ()) -> Command | None:
    t = _strip_politeness(normalize(text))
    if not t:
        return None
    # Hold is checked first and on its own: "stop" must never be read as anything else.
    if re.fullmatch(rf"{_HOLD}( {_HOLD})*( (it|there|now|please|robot))*", t):
        return Command("hold")
    if re.fullmatch(rf"{_RESUME}( (please|now|robot))*", t):
        return Command("resume")
    if re.fullmatch(rf"{_STOP}( (please|now|robot))*", t):
        return Command("stop")
    m = re.match(rf"{_HANDOVER}\b(?P<rest>.*)", t)
    if m:
        tool = _tool_in(m.group("rest"), list(tools))
        return Command("handover", tool) if tool else None
    return None
