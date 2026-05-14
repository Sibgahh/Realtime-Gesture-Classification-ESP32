"""serial_utils.py — ESP32 serial communication helpers."""

import serial
import serial.tools.list_ports
import time
import logging

logger = logging.getLogger(__name__)


def find_esp32_port():
    """Scan COM ports and return the first one that looks like an ESP32.

    Checks for known identifiers in hardware description strings.
    Returns (port, description) or raises RuntimeError if not found.
    """
    ports = list(serial.tools.list_ports.comports())
    esp_candidates = []

    for port in ports:
        desc = (port.description or '').lower()
        hwid = (port.hwid or '').lower()
        # Match common ESP32 identifiers
        if any(tag in desc or tag in hwid for tag in ['esp32', 'usb to uart', 'cp210', 'ch340', 'ch343', 'ftdi']):
            esp_candidates.append(port)

    if not esp_candidates:
        all_ports = ', '.join(f"{p.device} ({p.description})" for p in ports) or 'none'
        raise RuntimeError(
            f"No ESP32 device found. Available ports: {all_ports}\n"
            "Make sure the board is connected and the USB driver is installed."
        )

    if len(esp_candidates) == 1:
        p = esp_candidates[0]
        logger.info(f"Found ESP32 at {p.device} — {p.description}")
        return p.device

    # Multiple candidates — let user choose
    print("Multiple ESP32-like devices found:")
    for i, p in enumerate(esp_candidates, 1):
        print(f"  [{i}] {p.device}  —  {p.description}")
    choice = input("Select device [1]: ").strip() or "1"
    try:
        idx = int(choice) - 1
        return esp_candidates[idx].device
    except (ValueError, IndexError):
        raise RuntimeError(f"Invalid selection: {choice}")


def connect(port: str, baud: int, timeout: float = 2.0) -> serial.Serial:
    """Open a serial connection to the ESP32."""
    try:
        ser = serial.Serial(port, baud, timeout=timeout)
        time.sleep(0.5)  # allow ESP32 to reset after serial connect
        ser.reset_input_buffer()
        logger.info(f"Connected to {port} at {baud} baud")
        return ser
    except serial.SerialException as e:
        raise RuntimeError(f"Failed to open {port}: {e}") from e


def send_command(ser: serial.Serial, command: str):
    """Send a raw command string to ESP32. Include < > delimiters."""
    if not command.startswith('<'):
        command = f"<{command}>"
    ser.write(command.encode('utf-8'))
    logger.debug(f"Sent → {command}")


def read_line(ser: serial.Serial, timeout: float = 5.0) -> str | None:
    """Read one newline-terminated line from ESP32."""
    ser.timeout = timeout
    try:
        line = ser.readline()
        if not line:
            return None
        return line.decode('utf-8', errors='replace').strip()
    except serial.SerialException as e:
        logger.error(f"Serial read error: {e}")
        return None