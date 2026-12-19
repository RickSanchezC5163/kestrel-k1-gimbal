"""Control two positional servos on the C30D Tank gimbal USB port."""

import argparse
import time

import serial


def command(pan, tilt):
    """Signed degrees from center. Positive increases PWM pulse width."""
    if not all(-135 <= angle <= 135 for angle in (pan, tilt)):
        raise ValueError("Each angle must be within -135..135 degrees from center")
    pan_us, tilt_us = (round(1500 + angle * 1000 / 135) for angle in (pan, tilt))
    payload = f"{pan_us:04d}{tilt_us:04d}".encode("ascii")
    crc = 0
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (0x07 if crc & 0x80 else 0)) & 0xFF
    return b"@" + payload + f"{crc:02X}\n".encode("ascii")


class Gimbal:
    """Use an open pyserial port. Keep the connection open for repeated commands."""

    def __init__(self, port):
        self.port = port
        self.exchange(b"@?\n", b"!GIMBAL1\n")

    def exchange(self, request, expected):
        self.port.reset_input_buffer()
        if self.port.write(request) != len(request):
            raise OSError("Incomplete serial write")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if self.port.read_until(b"\n", 64) == expected:
                return
        raise TimeoutError("No matching C30D gimbal reply; check port, firmware and Tank mode")

    def set_angles(self, pan, tilt):
        frame = command(pan, tilt)
        self.exchange(frame, b"!" + frame[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="dedicated USART1 USB device")
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("probe", help="identify firmware without enabling servo pulses")
    move = cmd.add_parser("set", help="set both offsets from center in degrees")
    move.add_argument("pan", type=float)
    move.add_argument("tilt", type=float)
    args = parser.parse_args()
    try:
        if args.action == "set":
            command(args.pan, args.tilt)
        with serial.Serial(
            args.port, 115200, timeout=0.12, write_timeout=1, exclusive=True
        ) as port:
            gimbal = Gimbal(port)
            if args.action == "set":
                gimbal.set_angles(args.pan, args.tilt)
                print(f"Accepted pan={args.pan:g}°, tilt={args.tilt:g}°")
            else:
                print("C30D GIMBAL1")
    except (ValueError, OSError, serial.SerialException) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
