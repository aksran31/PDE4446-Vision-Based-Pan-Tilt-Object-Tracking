"""
serial_test.py - the simplest possible check that Python can talk to the Arduino.
No camera, no tracking. Run this FIRST if the rig does not move.

    python tools/serial_test.py --list          (show COM ports)
    python tools/serial_test.py --port COM5     (send test moves, print replies)
"""

import argparse
import time

import serial
from serial.tools import list_ports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list or not args.port:
        for p in list_ports.comports():
            print(p.device, "-", p.description)
        if not args.port:
            return

    ser = serial.Serial(args.port, 115200, timeout=0.2)
    print("Opened. Waiting 2 s for the Arduino to reset...")
    time.sleep(2.0)
    ser.reset_input_buffer()

    for pan, tilt in [(0, 0), (0.3, 0), (0, 0), (-0.3, 0), (0, 0), (0, 0.3), (0, 0), (0, -0.3), (0, 0)]:
        ser.write(f"{pan:.3f} {tilt:.3f}\n".encode())
        time.sleep(0.3)
        reply = ser.read(ser.in_waiting or 2)
        print(f"sent {pan:+.1f} {tilt:+.1f}  -> reply {reply!r}")
        time.sleep(1.2)
    ser.close()
    print("Done. A reply of b'OK' after each line means the link works.")


if __name__ == "__main__":
    main()
