"""Receive multi-channel Leddar M16 data from the ESP32-C6 over BLE (bleak).

Packet (little-endian), one per lidar frame:
    uint32 timestamp_ms
    uint8  n                              number of channel records
    n x { uint8 channel, uint16 distance, uint16 amplitude }

The ESP decides which channels are sent (CHANNELS list in the firmware);
this script reads whatever arrives, so it needs no change when that list does.
Only channels that have an angle defined below are plotted.

Press the CALIBRATE_KEY (default "a") with the plot window focused to
recompute every channel's angle so its height becomes 0 at the current distance.

    pip install bleak matplotlib
"""
import asyncio
import struct
from collections import deque
import math
import matplotlib.pyplot as plt

from bleak import BleakClient, BleakScanner

DEVICE_NAME = "LeddarM16"
CHAR_UUID = "7a1f0002-5c3e-4b8a-9d21-3f6a8e0c1b11"

# ---------------------------------------------------------------------------
# ANGLES (degrees) - EDIT THESE.
# Key = lidar channel number, value = angle for that channel.
# Height_N = TARGET_HEIGHT - distance_N * cos(Angle_N)
# Change the keys if your firmware CHANNELS list uses different channel numbers.
# ---------------------------------------------------------------------------
ANGLE_CH1  = 30.8
ANGLE_CH2  = 30.8
ANGLE_CH3  = 36.0
ANGLE_CH4  = 36.0
ANGLE_CH5  = 41.8
ANGLE_CH6  = 41.8
ANGLE_CH7  = 41.8
ANGLE_CH8  = 48.0
ANGLE_CH9  = 48.0
ANGLE_CH10 = 53.6
ANGLE_CH11 = 53.6
ANGLE_CH12 = 52.4

ANGLES_DEG = {
    1:  ANGLE_CH1,
    2:  ANGLE_CH2,
    3:  ANGLE_CH3,
    4:  ANGLE_CH4,
    5:  ANGLE_CH5,
    6:  ANGLE_CH6,
    7:  ANGLE_CH7,
    8:  ANGLE_CH8,
    9:  ANGLE_CH9,
    10: ANGLE_CH10,
    11: ANGLE_CH11,
    12: ANGLE_CH12,
}

TARGET_HEIGHT = 120      # height (same units as lidar distance) the calibration aims for
CALIBRATE_KEY = "a"      # press this in the plot window to recalibrate angles

# Fixed x-axis range for the height plot (same units as the lidar distance)
X_MIN = -60
X_MAX = 200
# Rolling buffer of the most recent frames, handy for calculations that need
# several samples (moving average, wave height, rate of change, ...).
# Each entry is (timestamp_ms, heights) where heights = {channel: height}.
history = deque(maxlen=200)

HEADER = struct.Struct("<IB")   # timestamp, n   (5 bytes)
RECORD = struct.Struct("<BHH")  # channel, distance, amplitude (5 bytes)

# Live bar chart state
fig = None
ax = None
bars = {}
value_labels = {}

# Most recent frame, so the key handler has something to calibrate from
last_readings = {}


def compute_heights(readings: dict) -> dict:
    """Return {channel: height} for every received channel that has an angle."""
    heights = {}
    for ch, (dist, _amp) in readings.items():
        if ch in ANGLES_DEG:
            heights[ch] = TARGET_HEIGHT - dist * math.cos(math.radians(ANGLES_DEG[ch]))
    return heights


def print_needed_angles(readings):
    """Solve h = TARGET_HEIGHT - dist*cos(angle) = 0 for each channel and
    store the result in ANGLES_DEG."""
    for ch, (dist, _amp) in sorted(readings.items()):
        if ch not in ANGLES_DEG:
            continue  # no bar for this channel, nothing to update
        if dist >= TARGET_HEIGHT:
            ang = math.degrees(math.acos(TARGET_HEIGHT / dist))
            ANGLES_DEG[ch] = ang
            print(f"ch{ch}: angle for h={TARGET_HEIGHT} -> {ang:.1f}°")
        else:
            print(f"ch{ch}: length {dist} < target, impossible (angle unchanged)")

    # Ready to paste back into the file if you want to keep these values
    print("ANGLES_DEG = {")
    for ch in sorted(ANGLES_DEG):
        print(f"    {ch}: {ANGLES_DEG[ch]:.1f},")
    print("}")


def refresh_tick_labels():
    channels_all = sorted(ANGLES_DEG.keys())
    ax.set_yticklabels([f"Channel {ch} ({ANGLES_DEG[ch]:g}°)" for ch in channels_all])
    fig.canvas.draw_idle()


def on_key(event):
    if event.key == CALIBRATE_KEY:
        if not last_readings:
            print("No frame received yet, can't calibrate.")
            return
        print(f"--- Recalibrating angles (key '{CALIBRATE_KEY}') ---")
        print_needed_angles(last_readings)
        refresh_tick_labels()


def handle_frame(timestamp_ms: int, readings: dict):
    global fig, ax, bars, value_labels, last_readings

    last_readings = readings
    heights = compute_heights(readings)

    # Tell me about channels that arrive but have no angle (helps debugging)
    unknown = sorted(set(readings) - set(ANGLES_DEG))
    if unknown:
        print(f"Channels with no angle defined (ignored): {unknown}")

    if heights:
        history.append((timestamp_ms, heights))

    # Create graph once, with one bar for EVERY channel in ANGLES_DEG
    if fig is None:
        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_xlabel("Height = TARGET_HEIGHT - distance * cos(angle)")
        ax.set_ylabel("Channel")
        ax.set_title("Leddar M16 - Channel Heights")
        ax.set_xlim(X_MIN, X_MAX)
        ax.axvline(0, color="black", linewidth=1)   # zero line

        channels_all = sorted(ANGLES_DEG.keys())
        y_positions = list(range(len(channels_all)))
        bar_objects = ax.barh(y_positions, [0] * len(channels_all))
        bars = {ch: bar for ch, bar in zip(channels_all, bar_objects)}

        # Numeric value shown at the left edge of the plot, level with each bar
        value_labels = {
            ch: ax.text(
                0.01, y, "--",
                transform=ax.get_yaxis_transform(),  # x = axes fraction, y = data
                ha="left", va="center",
                fontsize=10, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
                zorder=5,
            )
            for ch, y in zip(channels_all, y_positions)
        }

        ax.set_yticks(y_positions)
        ax.set_yticklabels(
            [f"Channel {ch} ({ANGLES_DEG[ch]:g}°)" for ch in channels_all]
        )
        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show(block=False)

    # Update bars for channels that arrived in this frame
    # (channels missing from a frame keep their last value)
    for ch, h in heights.items():
        bars[ch].set_width(h)  # negative values extend to the left of 0
        value_labels[ch].set_text(f"{h:.1f}")

    ax.set_xlim(X_MIN, X_MAX)
    fig.canvas.draw_idle()
    fig.canvas.flush_events()

    # Console output
    parts = [
        f"ch{ch}: len={readings[ch][0]} h={heights[ch]:.1f} a={readings[ch][1]}"
        for ch in sorted(heights)
    ]
    print(f"t={timestamp_ms} ms | " + " | ".join(parts))

    # Wave height = highest channel height - lowest channel height
    if heights:
        wave_height = max(heights.values()) - min(heights.values())
        print(f"WAVE HEIGHT = {wave_height:.1f}")


def on_data(_sender, data: bytearray):
    if len(data) < HEADER.size:
        print(f"Short packet ({len(data)} bytes): {data.hex()}")
        return

    timestamp, n = HEADER.unpack_from(data, 0)
    expected = HEADER.size + n * RECORD.size
    if len(data) != expected:
        print(
            f"Packet is {len(data)} bytes but expected {expected} - "
            "probably a small BLE MTU truncating it."
        )
        return

    readings = {}
    for i in range(n):
        ch, dist, amp = RECORD.unpack_from(data, HEADER.size + i * RECORD.size)
        readings[ch] = (dist, amp)

    handle_frame(timestamp, readings)


async def main():
    while True:
        print(f'Scanning for "{DEVICE_NAME}"...')
        device = await BleakScanner.find_device_by_name(DEVICE_NAME, timeout=10.0)
        if device is None:
            print("Not found, retrying...")
            continue

        disconnected = asyncio.Event()
        try:
            async with BleakClient(
                device, disconnected_callback=lambda _c: disconnected.set()
            ) as client:
                print(f"Connected to {device.address} (MTU {getattr(client, 'mtu_size', '?')})")
                await client.start_notify(CHAR_UUID, on_data)
                await disconnected.wait()
        except Exception as exc:
            print(f"BLE error: {exc}")

        print("Disconnected, retrying in 1 s...")
        await asyncio.sleep(1.0)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass