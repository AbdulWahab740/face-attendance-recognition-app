"""ESP32 serial communication via PySerial for SmartAttend AI."""

from __future__ import annotations

import logging
from typing import Any

from config import HardwareConfig

logger = logging.getLogger(__name__)


class HardwareController:
    """Controls ESP32 LED and buzzer feedback over USB serial."""

    def __init__(self, config: HardwareConfig | None = None) -> None:
        self.config = config or HardwareConfig()
        self._serial: Any = None

    @property
    def is_connected(self) -> bool:
        """Return True if the serial port is currently open."""
        return bool(self._serial is not None and getattr(self._serial, "is_open", False))

    def connect(self) -> bool:
        """Attempt to open the configured serial port without crashing if unavailable."""
        if self.is_connected:
            return True

        try:
            import serial
        except ImportError:
            logger.warning("PySerial is not installed; ESP32 hardware feedback disabled.")
            return False

        try:
            self._serial = serial.Serial(
                port=self.config.serial_port,
                baudrate=self.config.baud_rate,
                timeout=self.config.timeout_sec,
            )
            logger.info(
                "Connected to ESP32 on %s @ %d baud.",
                self.config.serial_port,
                self.config.baud_rate,
            )
            return True
        except Exception as exc:
            self._serial = None
            logger.warning(
                "ESP32 unavailable on %s (%s). Continuing without hardware feedback.",
                self.config.serial_port,
                exc,
            )
            return False

    def disconnect(self) -> None:
        """Close the serial port cleanly."""
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception as exc:
                logger.warning("Error closing serial port: %s", exc)
            finally:
                self._serial = None
                logger.info("ESP32 serial port closed.")

    def _send_command(self, command: str) -> bool:
        """Write a newline-terminated command to the ESP32."""
        if not self.is_connected:
            logger.warning("Cannot send '%s': ESP32 is not connected.", command.strip())
            return False

        try:
            payload = command.encode("ascii")
            written = self._serial.write(payload)
            self._serial.flush()
            if written != len(payload):
                logger.error("Incomplete serial write for command '%s'.", command.strip())
                return False
            logger.info("Sent serial command to ESP32: %s", command.strip())
            return True
        except Exception as exc:
            logger.error("Serial communication lost while sending '%s': %s", command.strip(), exc)
            self.disconnect()
            return False

    def send_ok(self) -> bool:
        """Send 'OK\\n' to the ESP32."""
        return self._send_command("OK\n")

    def send_fail(self) -> bool:
        """Send 'FAIL\\n' to the ESP32."""
        return self._send_command("FAIL\n")
