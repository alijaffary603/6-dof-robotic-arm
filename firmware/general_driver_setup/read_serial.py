import argparse
import time

import serial

parser = argparse.ArgumentParser(description="Read the General Driver setup diagnostic.")
parser.add_argument("--port", default="COM6")
parser.add_argument("--seconds", type=float, default=10)
args = parser.parse_args()

with serial.Serial(args.port, 115200, timeout=0.5) as port:
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        line = port.readline()
        if line:
            print(line.decode("utf-8", errors="replace").rstrip(), flush=True)
