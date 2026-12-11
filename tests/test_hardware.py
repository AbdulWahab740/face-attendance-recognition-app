"""Unit tests for Phase 8 ESP32 PySerial communication."""

from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from config import HardwareConfig
from hardware import HardwareController


def test_hardware_connected_send_ok_and_fail() -> None:
    mock_port = MagicMock()
    mock_port.is_open = True
    mock_port.write.side_effect = lambda data: len(data)
    fake_serial_mod = SimpleNamespace(Serial=MagicMock(return_value=mock_port))

    orig_serial = sys.modules.get("serial")
    sys.modules["serial"] = fake_serial_mod  # type: ignore[assignment]
    try:
        hw = HardwareController(HardwareConfig(serial_port="COM3", baud_rate=115200))
        assert hw.connect() is True
        assert hw.is_connected is True
        assert hw.send_ok() is True
        assert hw.send_fail() is True
        mock_port.write.assert_any_call(b"OK\n")
        mock_port.write.assert_any_call(b"FAIL\n")
        hw.disconnect()
        assert hw.is_connected is False
    finally:
        if orig_serial is None:
            sys.modules.pop("serial", None)
        else:
            sys.modules["serial"] = orig_serial


def test_hardware_disconnected_and_mid_stream_loss() -> None:
    hw = HardwareController(HardwareConfig(serial_port="COM99"))
    assert hw.is_connected is False
    assert hw.send_ok() is False
    assert hw.send_fail() is False

    # Simulate port unavailable when serial module is missing or raises
    orig_import = builtins.__import__
    fake_serial_mod = SimpleNamespace(Serial=MagicMock(side_effect=OSError("Port busy")))
    orig_serial = sys.modules.get("serial")
    sys.modules["serial"] = fake_serial_mod  # type: ignore[assignment]
    try:
        assert hw.connect() is False
        assert hw.is_connected is False
    finally:
        builtins.__import__ = orig_import
        if orig_serial is None:
            sys.modules.pop("serial", None)
        else:
            sys.modules["serial"] = orig_serial

    # Simulate mid-stream serial write error
    mock_port = MagicMock()
    mock_port.is_open = True
    mock_port.write.side_effect = OSError("USB unplugged")
    fake_serial_mod2 = SimpleNamespace(Serial=MagicMock(return_value=mock_port))
    sys.modules["serial"] = fake_serial_mod2  # type: ignore[assignment]
    try:
        assert hw.connect() is True
        assert hw.send_ok() is False
        assert hw.is_connected is False
    finally:
        if orig_serial is None:
            sys.modules.pop("serial", None)
        else:
            sys.modules["serial"] = orig_serial
