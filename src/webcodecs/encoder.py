"""WebCodecs encoder pipeline with configuration, queueing and flush.

An encoder is configured once, then accepts frames whose timestamps increase,
whose first frame is a key frame and whose key frame cadence matches the
negotiated interval.  Frames are buffered as chunks, flushed as a batch, and a
reset returns the encoder to its configured state without losing the settings.
"""

from __future__ import annotations

import re

_FAMILIES = ("vp8", "vp09", "avc1", "opus", "mp4a")
_MAX_SIDE = 4096
_MAX_BITRATE = 100000000
_MAX_RATE = 240
_MAX_INTERVAL = 600
_MAX_QUEUE = 32
_MAX_SIZE = 0xFFFFFF
_MAX_TIME = 1 << 53
_CHUNK_TEXT = re.compile(
    r"^wcc1 ([0-9a-f]{16}) ([0-9a-f]{8}) ([01]) ([0-9a-f]{6})\Z"
)


def parse_codec(text):
    """Split a codec string into its family and dotted hexadecimal parameters."""
    if not isinstance(text, str):
        raise ValueError("invalid codec")
    if not (1 <= len(text) <= 32):
        raise ValueError("invalid codec")
    if text != text.strip():
        raise ValueError("invalid codec")
    parts = text.split(".")
    family = parts[0]
    if family not in _FAMILIES:
        raise ValueError("invalid codec")
    parameters = []
    if len(parts) > 1:
        if len(parts) > 6:
            raise ValueError("invalid codec")
        for item in parts[1:]:
            if not (1 <= len(item) <= 8):
                raise ValueError("invalid codec")
            if any(char not in "0123456789abcdef" for char in item):
                raise ValueError("invalid codec")
            parameters.append(item)
    return {"family": family, "params": parameters}


def configure_encoder(config):
    """Validate the encoder settings and open the pipeline."""
    if not isinstance(config, dict):
        raise ValueError("invalid config")
    codec = parse_codec(config.get("codec"))
    width = config.get("width")
    height = config.get("height")
    bitrate = config.get("bitrate")
    framerate = config.get("framerate")
    latency = config.get("latency")
    interval = config.get("keyframe_interval")
    if type(width) is not int or not (1 <= width <= _MAX_SIDE):
        raise ValueError("invalid width")
    if type(height) is not int or not (1 <= height <= _MAX_SIDE):
        raise ValueError("invalid height")
    if type(bitrate) is not int or not (1 <= bitrate <= _MAX_BITRATE):
        raise ValueError("invalid bitrate")
    if type(framerate) is not int or not (1 <= framerate <= _MAX_RATE):
        raise ValueError("invalid framerate")
    if latency not in ("quality", "realtime"):
        raise ValueError("invalid latency")
    if type(interval) is not int or not (1 <= interval <= _MAX_INTERVAL):
        raise ValueError("invalid interval")
    return {
        "phase": "configured",
        "config": {
            "codec": codec,
            "width": width,
            "height": height,
            "bitrate": bitrate,
            "framerate": framerate,
            "latency": latency,
            "keyframe_interval": interval,
        },
        "chunks": [],
        "index": 0,
        "last": -1,
    }


def encode_frame(state, frame):
    """Queue one frame after checking order, key cadence and queue depth."""
    if not isinstance(state, dict) or state.get("phase") not in ("configured", "encoding"):
        raise ValueError("bad phase")
    if not isinstance(frame, dict):
        raise ValueError("invalid frame")
    timestamp = frame.get("timestamp")
    duration = frame.get("duration")
    key = frame.get("key")
    size = frame.get("size")
    if type(timestamp) is not int or not (0 <= timestamp <= _MAX_TIME):
        raise ValueError("invalid timestamp")
    if type(duration) is not int or not (1 <= duration <= 1000000):
        raise ValueError("invalid duration")
    if type(key) is not bool:
        raise ValueError("invalid frame")
    if type(size) is not int or not (1 <= size <= _MAX_SIZE):
        raise ValueError("invalid size")
    index = state["index"]
    if index == 0 and not key:
        raise ValueError("key frame required")
    if state["phase"] == "encoding" and timestamp <= state["last"]:
        raise ValueError("timestamp not increasing")
    interval = state["config"]["keyframe_interval"]
    if index > 0 and index % interval == 0 and not key:
        raise ValueError("key frame required")
    if len(state["chunks"]) >= _MAX_QUEUE:
        raise ValueError("queue full")
    chunk = {"timestamp": timestamp, "duration": duration, "key": key, "size": size}
    queued = dict(state)
    queued["phase"] = "encoding"
    queued["chunks"] = state["chunks"] + [chunk]
    queued["index"] = index + 1
    queued["last"] = timestamp
    return queued


def flush_encoder(state):
    """Emit every queued chunk and move to the flushed phase."""
    if not isinstance(state, dict) or state.get("phase") != "encoding":
        raise ValueError("bad phase")
    flushed = dict(state)
    flushed["phase"] = "flushed"
    flushed["emitted"] = len(state["chunks"])
    return flushed


def reset_encoder(state):
    """Return to the configured state, dropping the queue and counters."""
    if not isinstance(state, dict) or state.get("phase") not in ("encoding", "flushed"):
        raise ValueError("bad phase")
    reset = dict(state)
    reset["phase"] = "configured"
    reset["chunks"] = []
    reset["index"] = 0
    reset["last"] = -1
    reset.pop("emitted", None)
    return reset


def close_encoder(state):
    """Close the encoder; no further frames, flushes or resets are accepted."""
    if not isinstance(state, dict) or state.get("phase") not in (
        "configured",
        "encoding",
        "flushed",
    ):
        raise ValueError("bad phase")
    closed = dict(state)
    closed["phase"] = "closed"
    return closed


def encode_chunk(chunk):
    """Render one encoded chunk as a fixed width canonical record."""
    if not isinstance(chunk, dict):
        raise ValueError("invalid chunk")
    timestamp = chunk.get("timestamp")
    duration = chunk.get("duration")
    key = chunk.get("key")
    size = chunk.get("size")
    if type(timestamp) is not int or not (0 <= timestamp <= _MAX_TIME):
        raise ValueError("invalid chunk")
    if type(duration) is not int or not (1 <= duration <= 1000000):
        raise ValueError("invalid chunk")
    if type(key) is not bool:
        raise ValueError("invalid chunk")
    if type(size) is not int or not (1 <= size <= _MAX_SIZE):
        raise ValueError("invalid chunk")
    return "wcc1 %016x %08x %d %06x" % (timestamp, duration, 1 if key else 0, size)


def decode_chunk(text):
    """Parse one canonical chunk record and validate every field."""
    if not isinstance(text, str):
        raise ValueError("invalid chunk")
    match = _CHUNK_TEXT.match(text)
    if match is None:
        raise ValueError("invalid chunk")
    timestamp = int(match.group(1), 16)
    duration = int(match.group(2), 16)
    key = match.group(3) == "1"
    size = int(match.group(4), 16)
    if timestamp > _MAX_TIME:
        raise ValueError("invalid chunk")
    if not (1 <= duration <= 1000000):
        raise ValueError("invalid chunk")
    if not (1 <= size <= _MAX_SIZE):
        raise ValueError("invalid chunk")
    return {"timestamp": timestamp, "duration": duration, "key": key, "size": size}