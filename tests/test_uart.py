"""Run the actual UART interrupt handler against simulated STM32 registers."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from k1_gimbal.gimbal_serial import command

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("cc"), "host UART tests need a C compiler (cc)")
class FirmwareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.executable = Path(build.name) / "uart"
        subprocess.run(
            [
                "cc",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Itests/host",
                "-Ifirmware",
                "tests/host/uart.c",
                "firmware/gimbal_uart.c",
                "-o",
                cls.executable,
            ],
            cwd=ROOT,
            check=True,
        )

    def exchange(self, request, mode="ready"):
        run = subprocess.run(
            [self.executable, mode], input=request, capture_output=True, check=True, timeout=3
        )
        return run.stdout, tuple(map(int, run.stderr.split()))

    def test_probe_never_changes_pulses(self):
        self.assertEqual(self.exchange(b"@?\n"), (b"!GIMBAL1\n", (0, 0)))

    def test_python_commands_echo_and_update_both_channels(self):
        for angles, pwm in [((0, -90), (1500, 833)), ((135, -135), (2500, 500))]:
            frame = command(*angles)
            self.assertEqual(self.exchange(frame), (b"!" + frame[1:], pwm))

    def test_invalid_commands_leave_previous_pulses_untouched(self):
        good = command(0, 0)
        bad_crc = b"@1600" + good[5:]
        # Both out-of-range requests have a valid CRC.
        for bad in [b"@0499150047\n", b"@15002501AB\n", bad_crc]:
            self.assertEqual(self.exchange(good + bad), (b"!" + good[1:], (1500, 1500)))

    def test_resync_at_next_start_marker(self):
        frame = command(-135, 135)
        self.assertEqual(self.exchange(b"noise@150" + frame), (b"!" + frame[1:], (500, 2500)))

    def test_startup_and_self_test_only_allow_probe(self):
        for mode in ["boot", "check"]:
            self.assertEqual(
                self.exchange(b"@?\n" + command(0, 0), mode), (b"!GIMBAL1\n", (0, 0))
            )
