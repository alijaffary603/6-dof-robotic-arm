import argparse
import time

import serial

parser = argparse.ArgumentParser(description="Send one command to the General Driver setup diagnostic.")
parser.add_argument("command")
parser.add_argument("--port", default="COM6")
parser.add_argument("--seconds", type=float, default=12)
args = parser.parse_args()

with serial.Serial(args.port, 115200, timeout=0.25) as port:
    time.sleep(2)  # opening the USB port may reset the ESP32
    port.reset_input_buffer()
    port.write((args.command + "\n").encode("ascii"))
    port.flush()
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        line = port.readline()
        if line:
            print(line.decode("utf-8", errors="replace").rstrip(), flush=True)
