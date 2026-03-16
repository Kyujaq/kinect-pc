#!/usr/bin/env python3
"""Stream Kinect mic array audio to Pi satellite over TCP.

Primary path:  Kinect SDK COM audio stream (beamformed, float32 → int16)
Fallback path: sounddevice raw capture (current behaviour — zero regression)

Beam angle is published to MQTT gk/body/audio_beam at ~10 Hz when streaming.
"""
import ctypes
import json
import math
import os
import socket
import threading
import time
import warnings

import numpy as np
import sounddevice as sd

# ── config ────────────────────────────────────────────────────────────────────
PI_HOST = os.environ.get("PI_HOST", "192.168.2.154")
PI_PORT = int(os.environ.get("PI_PORT", "5555"))
MQTT_HOST = os.environ.get("GK_MQTT_HOST", "192.168.2.205")
MQTT_PORT = int(os.environ.get("GK_MQTT_PORT", "1883"))
MQTT_TOPIC_AUDIO_BEAM = "gk/body/audio_beam"

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1024          # int16 samples (~64 ms at 16 kHz) — used for sounddevice fallback
DTYPE = "int16"
DEVICE_MATCH = "Xbox NUI"
RECONNECT_DELAY = 5
BEAM_PUBLISH_INTERVAL = 0.1   # 100 ms → ~10 Hz
SDK_POLL_INTERVAL = 0.005     # 5 ms polling for SDK frames

# ── shared beam angle state ───────────────────────────────────────────────────
_beam_angle_rad = 0.0
_beam_confidence = 0.0
_beam_source = "sounddevice"
_beam_lock = threading.Lock()


def _update_beam(angle_rad: float, confidence: float, source: str = "sdk") -> None:
    global _beam_angle_rad, _beam_confidence, _beam_source
    with _beam_lock:
        _beam_angle_rad = angle_rad
        _beam_confidence = confidence
        _beam_source = source


# ── MQTT beam angle publisher ─────────────────────────────────────────────────
def _beam_publish_loop(stop: threading.Event) -> None:
    """Publish beam angle to MQTT at ~10 Hz.  Daemon thread."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        print("[kinect-mic-streamer] paho-mqtt not installed — beam angle MQTT disabled")
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id="kinect-mic-beam", clean_session=True)
        except AttributeError:
            client = mqtt.Client(client_id="kinect-mic-beam", clean_session=True)  # paho < 2.0
    connected = threading.Event()

    def on_connect(c, ud, flags, rc):
        if rc == 0:
            connected.set()

    client.on_connect = on_connect
    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_start()
    except Exception as e:
        print(f"[kinect-mic-streamer] MQTT connect failed: {e} — beam angle disabled")
        return

    if not connected.wait(timeout=5):
        print("[kinect-mic-streamer] MQTT connect timeout — beam angle disabled")
        client.loop_stop()
        return

    print(f"[kinect-mic-streamer] MQTT connected, publishing beam angle -> {MQTT_TOPIC_AUDIO_BEAM}")

    while not stop.is_set():
        with _beam_lock:
            angle_rad = _beam_angle_rad
            conf = _beam_confidence
            src = _beam_source

        payload = json.dumps({
            "type": "audio_beam",
            "ts": time.time(),
            "source": src,
            "beam_angle_deg": round(math.degrees(angle_rad), 2),
            "confidence": round(conf, 3),
        })
        try:
            client.publish(MQTT_TOPIC_AUDIO_BEAM, payload, qos=0)
        except Exception:
            pass
        stop.wait(BEAM_PUBLISH_INTERVAL)

    client.loop_stop()
    client.disconnect()


# ── SDK audio path ────────────────────────────────────────────────────────────
def _open_sdk_audio_reader():
    """Open Kinect SDK beamformed audio reader.

    Returns (sensor_ptr, reader_ptr) on success, raises RuntimeError on failure.
    The caller owns both references and must call sensor_ptr.Close() on shutdown.
    """
    try:
        from pykinect2.PyKinectV2 import IKinectSensor
    except ImportError as e:
        raise RuntimeError(f"pykinect2 not available: {e}")

    try:
        import comtypes
        comtypes.CoInitialize()
    except Exception:
        pass

    sensor = ctypes.POINTER(IKinectSensor)()
    hr = ctypes.windll.kinect20.GetDefaultKinectSensor(ctypes.byref(sensor))
    if hr != 0 or not sensor:
        raise RuntimeError(f"GetDefaultKinectSensor failed: hr=0x{hr & 0xFFFFFFFF:08x}")

    hr = sensor.Open()
    if hr != 0:
        raise RuntimeError(f"sensor.Open() failed: hr=0x{hr & 0xFFFFFFFF:08x}")

    time.sleep(0.5)  # SDK needs a moment to initialise audio

    audio_source = sensor.AudioSource
    if not audio_source:
        raise RuntimeError("sensor.AudioSource returned NULL")

    reader = audio_source.OpenReader()
    if not reader:
        raise RuntimeError("audio_source.OpenReader() returned NULL")

    return sensor, reader


def _run_sdk(sock: socket.socket, stop: threading.Event) -> None:
    """Capture loop using the Kinect SDK beamformed audio stream."""
    import comtypes

    sensor, reader = _open_sdk_audio_reader()
    print("[kinect-mic-streamer] SDK audio stream opened (beamformed)")

    try:
        while not stop.is_set():
            try:
                frame_list = reader.AcquireLatestBeamFrames()
            except comtypes.COMError:
                # No new frames yet
                time.sleep(SDK_POLL_INTERVAL)
                continue

            if not frame_list:
                time.sleep(SDK_POLL_INTERVAL)
                continue

            try:
                beam_frame = frame_list.OpenAudioBeamFrame(0)
                if not beam_frame:
                    continue

                sub_count = beam_frame.SubFrameCount
                for i in range(sub_count):
                    try:
                        sub_frame = beam_frame.GetSubFrame(i)
                        if not sub_frame:
                            continue

                        frame_len = sub_frame.FrameLengthInBytes  # bytes of float32 data
                        if frame_len == 0:
                            continue

                        buf = (ctypes.c_ubyte * frame_len)()
                        sub_frame.CopyFrameDataToArray(frame_len, buf)

                        # float32 PCM → int16 for TCP
                        float_data = np.frombuffer(bytes(buf), dtype=np.float32)
                        int16_data = np.clip(float_data * 32767.0, -32767.0, 32767.0).astype(np.int16)

                        # Update beam angle (radians, range ±1.22 rad = ±70°)
                        try:
                            angle_rad = float(sub_frame.BeamAngle)
                            confidence = float(sub_frame.BeamAngleConfidence)
                            _update_beam(angle_rad, confidence, "sdk")
                        except Exception:
                            pass

                        try:
                            sock.sendall(int16_data.tobytes())
                        except OSError:
                            stop.set()
                            return

                    except comtypes.COMError:
                        continue

            except comtypes.COMError:
                time.sleep(SDK_POLL_INTERVAL)

    finally:
        try:
            sensor.Close()
        except Exception:
            pass


# ── sounddevice fallback path ─────────────────────────────────────────────────
def _find_device() -> int:
    for i, d in enumerate(sd.query_devices()):
        if DEVICE_MATCH.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i
    available = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
    raise RuntimeError(
        f"Device matching '{DEVICE_MATCH}' not found.\nAvailable inputs: {available}"
    )


def _run_sounddevice(sock: socket.socket, stop: threading.Event) -> None:
    """Capture loop using sounddevice (raw mic — no beamforming)."""
    device_idx = _find_device()
    print(f"[kinect-mic-streamer] Fallback: sounddevice {sd.query_devices(device_idx)['name']!r}")

    def callback(indata, frames, time_info, status):
        if stop.is_set():
            raise sd.CallbackStop()
        try:
            sock.sendall(indata.tobytes())
        except OSError:
            stop.set()
            raise sd.CallbackStop()

    with sd.InputStream(
        device=device_idx,
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        blocksize=BLOCK_SIZE,
        callback=callback,
    ):
        stop.wait()


# ── main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    while True:
        stop = threading.Event()
        sock = None

        # Start MQTT beam angle publisher (daemon)
        beam_thread = threading.Thread(
            target=_beam_publish_loop, args=(stop,), daemon=True
        )
        beam_thread.start()

        try:
            print(f"[kinect-mic-streamer] Connecting to {PI_HOST}:{PI_PORT}...")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(10)
            sock.connect((PI_HOST, PI_PORT))
            sock.settimeout(None)
            print("[kinect-mic-streamer] Connected. Starting audio capture.")

            # Try SDK path first
            sdk_ok = False
            try:
                _run_sdk(sock, stop)
                sdk_ok = True
            except Exception as e:
                print(f"[kinect-mic-streamer] SDK audio failed ({e}) — falling back to sounddevice")

            # Fallback if SDK path failed or exited without stop being set
            if not sdk_ok and not stop.is_set():
                _run_sounddevice(sock, stop)

        except Exception as e:
            print(f"[kinect-mic-streamer] {e}")
        finally:
            stop.set()
            if sock:
                try:
                    sock.close()
                except OSError:
                    pass
            print(f"[kinect-mic-streamer] Reconnecting in {RECONNECT_DELAY}s...")
            time.sleep(RECONNECT_DELAY)


if __name__ == "__main__":
    run()
