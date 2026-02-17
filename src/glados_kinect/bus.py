"""Minimal MQTT helper."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable

import paho.mqtt.client as mqtt

from .config import MqttConfig

_LOG = logging.getLogger(__name__)


class MqttBus:
    def __init__(self, config: MqttConfig, client_suffix: str):
        client_id = f"{config.client_prefix}-{client_suffix}-{int(time.time())}"
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        if config.username:
            self._client.username_pw_set(config.username, config.password)
        self._config = config
        self._connected = False
        self._subs: dict[str, Callable[[dict], None]] = {}
        self._subs_lock = threading.Lock()

        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect

    @property
    def connected(self) -> bool:
        return self._connected

    @staticmethod
    def _reason_to_int(reason_code) -> int:
        value = getattr(reason_code, "value", reason_code)
        try:
            return int(value)
        except Exception:
            return -1

    def _on_connect(self, _client: mqtt.Client, _userdata, _flags, reason_code, _properties=None):
        self._connected = self._reason_to_int(reason_code) == 0
        if not self._connected:
            _LOG.warning("MQTT connect failed: reason=%s", reason_code)
            return
        with self._subs_lock:
            topics = list(self._subs.keys())
        for topic in topics:
            self._client.subscribe(topic, qos=0)

    def _on_disconnect(
        self,
        _client: mqtt.Client,
        _userdata,
        _disconnect_flags=None,
        reason_code=None,
        _properties=None,
    ):
        self._connected = False
        _LOG.warning("MQTT disconnected: reason=%s", reason_code)

    def connect(self) -> bool:
        try:
            self._client.connect(self._config.host, self._config.port, keepalive=30)
            return True
        except Exception:
            return False

    def connect_async(self) -> None:
        self._client.connect_async(self._config.host, self._config.port, keepalive=30)
        self._client.reconnect_delay_set(min_delay=1, max_delay=20)

    def loop_start(self) -> None:
        self._client.loop_start()

    def loop_forever(self) -> None:
        self._client.loop_forever()

    def stop(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def publish_json(self, topic: str, payload: dict) -> None:
        try:
            self._client.publish(topic, json.dumps(payload, separators=(",", ":")), qos=0, retain=False)
        except Exception:
            pass

    def subscribe_json(self, topic: str, handler: Callable[[dict], None]) -> None:
        def _on_message(_client: mqtt.Client, _userdata, message: mqtt.MQTTMessage):
            try:
                data = json.loads(message.payload.decode("utf-8"))
            except Exception:
                return
            handler(data)

        with self._subs_lock:
            self._subs[topic] = handler
        self._client.message_callback_add(topic, _on_message)
        if self._connected:
            self._client.subscribe(topic, qos=0)
