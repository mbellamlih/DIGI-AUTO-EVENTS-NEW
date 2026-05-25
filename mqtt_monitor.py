from datetime import datetime, UTC
import json
import logging
import signal
import sys
import random
import threading
import time
from collections import deque

import numpy as np
import paho.mqtt.client as mqtt

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

_stop_event = threading.Event()

WATCHDOG_INTERVAL = 60 * 1  # seconds between silence checks

# Per-device state
buffers: dict[str, deque] = {d: deque(maxlen=config.BUFFER_SIZE) for d in config.DEVICES}

now = time.time()
interval = WATCHDOG_INTERVAL  # 5 minutes in seconds

for device_id in config.DEVICES:
    start_time = now - (49 * interval)

    for i in range(50):
        buffers[device_id].append({
            "timestamp": start_time + (i * interval),
            "value": random.uniform(2, 8),
            "bat_lvl": 4.116000,
            "external_voltage": 1,
            "type": "CLP202",
            "iccid": "0",
            "fw": "0",
            "connected": 1
        })


last_seen: dict[str, float] = {d: time.time() for d in config.DEVICES}
predicting: dict[str, bool] = {d: False for d in config.DEVICES}
_lock = threading.Lock()

def predict_next(buf: deque) -> tuple[float, float]:
    """Return (predicted_value, predicted_timestamp) using linear regression on buf."""
    records = list(buf)
    timestamps = np.array([r["timestamp"] for r in records], dtype=float)
    values = np.array([r["value"] for r in records], dtype=float)

    bat_lvl = records[0].get("bat_lvl", 4.116000)
    external_voltage = records[0].get("external_voltage", 1)
    type = records[0].get("type", "CLP202")
    iccid = records[0].get("iccid", "0")
    fw = records[0].get("fw", 0)
    connected = records[0].get("connected", 1)

    coeffs = np.polyfit(timestamps, values, deg=1)
    poly = np.poly1d(coeffs)

    intervals = np.diff(timestamps)
    next_interval = float(np.median(intervals)) if len(intervals) > 0 else 1.0
    next_ts = timestamps[-1] + next_interval
    #next_val = float(poly(next_ts))
    next_val = np.clip(poly(next_ts), 2.8, 7.3)

    return next_val, next_ts, bat_lvl, external_voltage, type, iccid, fw, connected


def on_connect(client: mqtt.Client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        log.error("Failed to connect to broker: %s", reason_code)
        return
    log.info("Connected to broker %s:%d", config.BROKER_HOST_DIGI, config.BROKER_PORT_DIGI)
    for device_id in config.DEVICES:
        topic = config.SUBSCRIBE_TOPIC.format(device_id=device_id)
        client.subscribe(topic)
        log.info("Subscribed to %s", topic)


def on_message(client: mqtt.Client, userdata, msg):
    # Extract device_id from topic: devices/<id>/events[/...]
    parts = msg.topic.split("/")
    device_id = parts[2] if len(parts) >= 2 else None

    if device_id not in config.DEVICES:
        return

    raw = msg.payload
    try:
        display = raw.decode("utf-8")
    except UnicodeDecodeError:
        display = raw.hex()

    print(f"[{device_id}] topic={msg.topic}  payload={display}", flush=True)

    # Try to parse as JSON for buffering/prediction
    try:
        parsed = json.loads(display)

        value = parsed.get("temperature")

        bat_lvl = parsed.get("bat_lvl")
        external_voltage = parsed.get("external_voltage")
        type = parsed.get("type")
        iccid = parsed.get("iccid")
        fw = parsed.get("fw")
        connected = parsed.get("connected")

        timestamp = parsed.get("date", time.time())
    except (json.JSONDecodeError, UnicodeDecodeError):
        value = None
        timestamp = time.time()

    with _lock:
        last_seen[device_id] = time.time()
        if predicting[device_id]:
            log.info("Device %s is back online — stopping prediction", device_id)
            predicting[device_id] = False
        if value is not None:
            buffers[device_id].append({"timestamp": float(timestamp), "value": float(value), "bat_lvl": bat_lvl, "external_voltage": external_voltage, "type": type,"iccid": iccid, "fw": fw, "connected": connected})


def watchdog(client: mqtt.Client):
    while not _stop_event.is_set():
        _stop_event.wait(timeout=WATCHDOG_INTERVAL)
        now = time.time()
        with _lock:
            for device_id in config.DEVICES:
                silent_for = now - last_seen[device_id]
                buf = buffers[device_id]

                if silent_for < config.SILENCE_TIMEOUT:
                    continue
                if len(buf) < 2:
                    log.warning(
                        "Device %s is silent but buffer too small (%d records) to predict",
                        device_id,
                        len(buf),
                    )
                    continue

                if not predicting[device_id]:
                    log.info(
                        "Device %s silent for %.1f s — starting prediction",
                        device_id,
                        silent_for,
                    )
                    predicting[device_id] = True

                predicted_value, predicted_ts, bat_lvl,external_voltage, type, iccid, fw, connected = predict_next(buf)
                
                dt = datetime.fromtimestamp(round(predicted_ts, 3), UTC)

                formatted = dt.strftime("%Y-%m-%d %H:%M:%S UTC")

                payload = json.dumps(
                    {
                        "imei": device_id,
                        "temperature": round(predicted_value, 6),
                        "dt": formatted,
                        "bat_lvl": bat_lvl,
                        "external_voltage": external_voltage,
                        "type": type,
                        "iccid": iccid,
                        "fw": fw,
                        "connected": connected,
                        "predicted": True,
                    }
                )
                topic = config.PUBLISH_TOPIC.format(device_id=device_id)
                client.publish(topic, payload)
                log.info("Published prediction for %s → value=%.4f", device_id, predicted_value)

                # Append synthetic record so next prediction builds on it
                buf.append({"timestamp": predicted_ts, "value": predicted_value})


def _shutdown(signum, frame):
    log.info("Received signal %d — shutting down", signum)
    _stop_event.set()


def main():
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    if config.BROKER_USER_DIGI:
        client.username_pw_set(config.BROKER_USER_DIGI, config.BROKER_PASS_DIGI)

    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(config.BROKER_HOST_DIGI, config.BROKER_PORT_DIGI, keepalive=60)
    
    t = threading.Thread(target=watchdog, args=(client,), daemon=True)
    t.start()

    log.info(
        "Monitoring %d device(s) — silence timeout: %ds",
        len(config.DEVICES),
        config.SILENCE_TIMEOUT,
    )

    client.loop_start()
    _stop_event.wait()
    log.info("Stopping MQTT client")
    client.loop_stop()
    client.disconnect()
    log.info("Stopped")


if __name__ == "__main__":
    main()
