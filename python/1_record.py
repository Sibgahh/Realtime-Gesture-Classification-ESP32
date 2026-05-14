"""1_record.py — Live data recorder from ESP32 + dual MPU6050.

Usage:
    python 1_record.py

Connect to ESP32 over USB, stream labeled sensor data, save to CSV.
Press 1-5 to select gesture label, r to start/stop recording, q to quit.
"""

import sys
import os

# allow imports from sibling python/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import argparse
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import config
from utils import serial_utils

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Keyboard capture (Windows) ───────────────────────────────────────────────

try:
    import msvcrt

    def kb_hit() -> bool:
        return msvcrt.kbhit()

    def kb_get() -> str:
        return msvcrt.getch().decode('utf-8', errors='replace')

except ImportError:
    # Fallback for non-Windows (Linux/macOS)
    import select, termios, tty

    def kb_hit() -> bool:
        return select.select([sys.stdin], [], [], 0)[0]

    def kb_get() -> str:
        return sys.stdin.read(1)


# ── Protocol constants ───────────────────────────────────────────────────────

LABEL_COMMANDS = {
    '1': 'idle',
    '2': 'up',
    '3': 'down',
    '4': 'left',
    '5': 'right',
}
CMD_START  = '<RECORD:START>'
CMD_STOP   = '<RECORD:STOP>'
CMD_LABEL  = '<LABEL:{label}>'


# ── Live data buffer ─────────────────────────────────────────────────────────

class LiveBuffer:
    def __init__(self, maxlen: int = 100):
        self.maxlen = maxlen
        self._buf = []
        self._lock = threading.Lock()

    def append(self, row: dict):
        with self._lock:
            self._buf.append(row)
            if len(self._buf) > self.maxlen:
                self._buf.pop(0)

    def get_last(self, n: int = 3) -> list[dict]:
        with self._lock:
            return list(self._buf[-n:])

    def clear(self):
        """Atomically discard all buffered rows without returning them."""
        with self._lock:
            self._buf = []

    def drain(self) -> list[dict]:
        with self._lock:
            data, self._buf = self._buf, []
        return data


# ── Recorder ─────────────────────────────────────────────────────────────────

def make_csv_header() -> str:
    cols = ['timestamp', 'label'] + config.SENSOR_COLUMNS['palm'] + config.SENSOR_COLUMNS['arm']
    return ','.join(cols)


def make_csv_row(row: dict) -> str:
    vals = [
        str(row['t']),
        row.get('_label', 'idle'),
        *[f"{row['p'][i]:.6f}" for i in range(6)],
        *[f"{row['a'][i]:.6f}" for i in range(6)],
    ]
    return ','.join(vals)


def run(args):
    # ── 1. Find and connect to ESP32 ───────────────────────────────────────
    if args.port:
        port = args.port
        log.info(f"Using specified port: {port}")
    else:
        try:
            port = serial_utils.find_esp32_port()
        except RuntimeError as e:
            print(f"  ERROR: {e}")
            print("  Make sure the ESP32 is connected and the correct USB driver is installed.")
            manual = input("  Enter COM port manually (e.g. COM3), or press Enter to exit: ").strip()
            if not manual:
                print("  Exiting.")
                return
            port = manual
            log.info(f"Using manual port: {port}")

    ser = serial_utils.connect(port, config.SERIAL_BAUD)

    # ── 2. Prepare CSV output ─────────────────────────────────────────────
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(config.PATH_RAW)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"session_{timestamp_str}.csv"

    # Write header immediately
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write(make_csv_header() + '\n')

    log.info(f"Recording to: {csv_path}")

    # ── 3. State ───────────────────────────────────────────────────────────
    buffer = LiveBuffer()
    recording = False
    current_label = 'idle'
    recording_lock = threading.Lock()
    sample_counts = {lbl: 0 for lbl in config.LABELS}

    def serial_reader():
        """Background thread: read JSON lines from ESP32."""
        while ser.is_open:
            line = serial_utils.read_line(ser, timeout=2.0)
            if line is None:
                continue
            # Parse JSON
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                log.debug(f"Non-JSON line: {line[:80]}")
                continue
            # Inject current label
            row['_label'] = current_label
            buffer.append(row)

            # Debug: log buffer size every 100 rows
            if buffer._buf.__len__() % 100 == 0 and buffer._buf.__len__() > 0:
                log.info(f"[DEBUG] Buffer has {buffer._buf.__len__()} rows buffered, recording={recording}")

            # Print live preview every 50 samples
            if not recording:
                continue
            with recording_lock:
                if buffer.get_last():
                    last = buffer.get_last(1)[0]
                    p = last.get('p', [])
                    a = last.get('a', [])
                    preview = (
                        f"palm_accel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})  "
                        f"arm_accel=({a[0]:.2f},{a[1]:.2f},{a[2]:.2f})  "
                        f"[{current_label}]"
                    )
                    print(f"\r  {preview}   ", end='', flush=True)

    reader_thread = threading.Thread(target=serial_reader, daemon=True)
    reader_thread.start()

    # ── 4. Main loop ───────────────────────────────────────────────────────
    print("\n=== Gesture Data Recorder ===")
    print("Controls: [1] idle  [2] up  [3] down  [4] left  [5] right")
    print("          [r] start/stop recording  [q] quit\n")

    running = True
    while running:
        if kb_hit():
            key = kb_get()

            if key in LABEL_COMMANDS:
                new_label = LABEL_COMMANDS[key]
                if current_label != new_label:
                    current_label = new_label
                    serial_utils.send_command(ser, CMD_LABEL.format(label=new_label))
                    print(f"\n  Label → {new_label}")

            elif key == 'r':
                with recording_lock:
                    log.debug(f"Buffer count at stop: {buffer._buf.__len__()}")
                    if recording:
                        # Stop
                        serial_utils.send_command(ser, CMD_STOP)
                        recording = False
                        # Drain buffer
                        rows = buffer.drain()
                        log.info(f"Drained {len(rows)} rows from buffer")
                        with open(csv_path, 'a', encoding='utf-8') as f:
                            for row in rows:
                                f.write(make_csv_row(row) + '\n')
                        sample_counts[current_label] += len(rows)
                        print(f"\n  ■ Stopped. Saved {len(rows)} rows for '{current_label}'.")
                        print(f"  Session totals: {dict(sample_counts)}")
                        buffer.clear()
                    else:
                        # Start
                        serial_utils.send_command(ser, CMD_START)
                        recording = True
                        print(f"\n  ► Recording '{current_label}'...")

            elif key == 'q':
                print("\n  Quitting...")
                running = False

        time.sleep(0.01)

    # ── 5. Cleanup ─────────────────────────────────────────────────────────
    if recording:
        rows = buffer.drain()
        with open(csv_path, 'a', encoding='utf-8') as f:
            for row in rows:
                f.write(make_csv_row(row) + '\n')
        sample_counts[current_label] += len(rows)

    ser.close()
    print(f"\n=== Recording complete ===")
    print(f"  File: {csv_path}")
    print(f"  Samples per class:")
    for lbl, cnt in sample_counts.items():
        print(f"    {lbl:8s}: {cnt:>4}")
    total = sum(sample_counts.values())
    print(f"    {'TOTAL':8s}: {total:>4}")
    print(f"\n  Next: run python 2_clean.py to validate and merge sessions.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Record gesture data from ESP32 + dual MPU6050")
    parser.add_argument('--port', '-p', help='COM port (auto-detected if omitted)')
    run(parser.parse_args())
