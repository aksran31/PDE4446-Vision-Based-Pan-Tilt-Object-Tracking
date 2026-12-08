"""
pan_tilt_controller.py - talks to the pan-tilt rig (Arduino, PanTiltSerial firmware).

Protocol: one line per command  "<pan> <tilt>\n"  with values -1.0..+1.0,
115200 baud. The board answers "OK" after each valid command.

BaseRig.command() is the single safe entry point. It
  * clamps pan/tilt to the software limits,
  * limits the slew rate (units/second) so the servos never get slammed,
  * limits the send rate (no flooding) but re-sends every KEEPALIVE_S so the
    servos do not relax,
and then calls _write(), which differs between the real and the mock rig.
SerialRig reads the "OK" replies and stops sending if too many are missing.
MockRig does nothing physical: use it to test without hardware.
"""

import time

from src import config


def clamp(value, low, high):
    return max(low, min(high, value))


def list_serial_ports():
    """All serial ports on this computer (for --list-ports)."""
    from serial.tools import list_ports
    return list(list_ports.comports())


def find_arduino_port():
    """Guess the Arduino's COM port from its description. None if not found."""
    try:
        ports = list_serial_ports()
    except ImportError:
        return None
    keys = ("arduino", "ch340", "usb serial", "usb-serial", "wch")
    for p in ports:
        text = f"{p.description} {p.manufacturer or ''}".lower()
        if any(k in text for k in keys):
            return p.device
    return None


class BaseRig:
    """Shared safety logic for real and mock rigs."""

    def __init__(self, limit_pan=config.PAN_LIMIT, limit_tilt=config.TILT_LIMIT,
                 max_slew=config.MAX_SLEW_PER_S, rate_hz=config.SEND_RATE_HZ,
                 keepalive=config.KEEPALIVE_S):
        self.limit_pan, self.limit_tilt = limit_pan, limit_tilt
        self.max_slew = max_slew
        self.min_interval = 1.0 / rate_hz
        self.keepalive = keepalive
        self.pan = 0.0               # last value actually sent
        self.tilt = 0.0
        self.last_send = float("-inf")
        self.sent = 0
        self.error = None            # text of the last hardware error, if any

    def command(self, pan, tilt):
        """Request a pan/tilt position. Returns the (pan, tilt) really sent last."""
        now = time.monotonic()
        pan = clamp(pan, -self.limit_pan, self.limit_pan)
        tilt = clamp(tilt, -self.limit_tilt, self.limit_tilt)

        elapsed = now - self.last_send
        if elapsed < self.min_interval:                 # too soon: don't flood
            return self.pan, self.tilt
        changed = abs(pan - self.pan) > 0.002 or abs(tilt - self.tilt) > 0.002
        if not changed and elapsed < self.keepalive:    # nothing new to say
            return self.pan, self.tilt

        step = self.max_slew * min(elapsed, 0.2)        # slew-rate limit
        new_pan = self.pan + clamp(pan - self.pan, -step, step)
        new_tilt = self.tilt + clamp(tilt - self.tilt, -step, step)
        if self._write(new_pan, new_tilt):
            self.pan, self.tilt = new_pan, new_tilt
            self.last_send = now
            self.sent += 1
        return self.pan, self.tilt

    def recentre(self, timeout=4.0):
        """Glide back to 0,0 (used at shutdown)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.command(0.0, 0.0)
            if abs(self.pan) < 0.01 and abs(self.tilt) < 0.01:
                break
            time.sleep(self.min_interval)

    def status_text(self):
        return f"sent {self.sent}"

    def _write(self, pan, tilt):
        raise NotImplementedError

    def close(self):
        pass


class MockRig(BaseRig):
    """Pretend rig: accepts commands, moves nothing."""

    def _write(self, pan, tilt):
        return True

    def status_text(self):
        return f"MOCK sent {self.sent}"


class SerialRig(BaseRig):
    """The real rig over pyserial."""

    def __init__(self, port, baud=config.SERIAL_BAUD, **kwargs):
        super().__init__(**kwargs)
        import serial                      # imported here so mock mode needs no pyserial
        self._serial_module = serial
        self.ser = serial.Serial(port, baud, timeout=0, write_timeout=0.1)
        print(f"[rig] opened {port}, waiting {config.SERIAL_BOOT_DELAY_S}s for Arduino reset...")
        time.sleep(config.SERIAL_BOOT_DELAY_S)
        self.ser.reset_input_buffer()
        self.pending = 0                   # commands sent but not yet acknowledged
        self.acked = 0
        self.rx_buf = b""
        self.last_ack_time = time.monotonic()
        self._write(0.0, 0.0)              # start at the centre
        self.last_send = time.monotonic()
        self.sent = 1

    def _poll_acks(self):
        """Read any "OK" replies waiting in the serial buffer."""
        n = self.ser.in_waiting
        if not n:
            return
        self.rx_buf += self.ser.read(n)
        count = self.rx_buf.count(b"OK")
        self.rx_buf = self.rx_buf.replace(b"OK", b"")
        self.rx_buf = b"O" if self.rx_buf.endswith(b"O") else b""
        if count:
            self.acked += count
            self.pending = max(0, self.pending - count)
            self.last_ack_time = time.monotonic()

    def _write(self, pan, tilt):
        try:
            self._poll_acks()
            if self.pending >= config.MAX_PENDING_ACKS:
                if time.monotonic() - self.last_ack_time > 0.5:
                    self.pending = 0            # acks lost: assume board is alive, retry
                else:
                    return False                # board is behind: don't flood it
            self.ser.write(f"{pan:.3f} {tilt:.3f}\n".encode("ascii"))
            self.pending += 1
            self.error = None
            return True
        except (self._serial_module.SerialException, OSError) as exc:
            self.error = str(exc)
            return False

    def status_text(self):
        if self.error:
            return f"RIG ERROR: {self.error}"
        return f"sent {self.sent} ack {self.acked} pending {self.pending}"

    def close(self):
        try:
            self.recentre()
        finally:
            try:
                self.ser.close()
            except Exception:
                pass
