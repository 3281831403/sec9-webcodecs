"""Public contract tests for the WebCodecs encoder pipeline."""

from __future__ import annotations

import pytest

from webcodecs import (
    close_encoder,
    configure_encoder,
    decode_chunk,
    encode_chunk,
    encode_frame,
    flush_encoder,
    parse_codec,
    reset_encoder,
)

CONFIG = {
    "codec": "vp09.00.10.08",
    "width": 1280,
    "height": 720,
    "bitrate": 4000000,
    "framerate": 30,
    "latency": "realtime",
    "keyframe_interval": 3,
}


def _frame(timestamp: int, key: bool, size: int = 1000, duration: int = 33333) -> dict:
    return {"timestamp": timestamp, "duration": duration, "key": key, "size": size}


def _state(interval: int = 3) -> dict:
    config = dict(CONFIG, keyframe_interval=interval)
    return configure_encoder(config)


def test_public_codec_strings() -> None:
    assert parse_codec("vp8") == {"family": "vp8", "params": []}
    assert parse_codec("vp09.00.10.08") == {
        "family": "vp09",
        "params": ["00", "10", "08"],
    }
    assert parse_codec("avc1.42001e") == {"family": "avc1", "params": ["42001e"]}
    assert parse_codec("mp4a.40.2") == {"family": "mp4a", "params": ["40", "2"]}
    for bad in (
        "VP8",
        "h264",
        "",
        "vp09..00",
        "vp09.00.",
        "vp8 ",
        " vp8",
        "vp8.123456789",
        "vp8.00.01.02.03.04.05",
    ):
        with pytest.raises(ValueError):
            parse_codec(bad)
    with pytest.raises(ValueError):
        parse_codec(8)


def test_public_encoder_configuration() -> None:
    state = configure_encoder(CONFIG)
    assert state["phase"] == "configured"
    assert state["config"]["codec"] == {"family": "vp09", "params": ["00", "10", "08"]}
    assert state["config"]["width"] == 1280
    assert state["config"]["keyframe_interval"] == 3
    assert state["chunks"] == []
    assert state["index"] == 0
    bad_configs = (
        dict(CONFIG, width=0),
        dict(CONFIG, width=5000),
        dict(CONFIG, height=0),
        dict(CONFIG, bitrate=0),
        dict(CONFIG, framerate=300),
        dict(CONFIG, latency="low"),
        dict(CONFIG, keyframe_interval=0),
        dict(CONFIG, codec="h264"),
        dict(CONFIG, width="1280"),
    )
    for bad in bad_configs:
        with pytest.raises(ValueError):
            configure_encoder(bad)


def test_public_frame_queue_rules() -> None:
    state = _state()
    with pytest.raises(ValueError):
        encode_frame(state, _frame(0, False))
    state = encode_frame(state, _frame(0, True))
    assert state["phase"] == "encoding"
    assert state["chunks"] == [_frame(0, True)]
    with pytest.raises(ValueError):
        encode_frame(state, _frame(0, True))
    state = encode_frame(state, _frame(33333, False))
    state = encode_frame(state, _frame(66666, False))
    with pytest.raises(ValueError):
        encode_frame(state, _frame(99999, False))
    state = encode_frame(state, _frame(99999, True))
    assert state["index"] == 4
    dense = _state(interval=1)
    for index in range(32):
        dense = encode_frame(dense, _frame(index * 1000, True))
    assert len(dense["chunks"]) == 32
    with pytest.raises(ValueError):
        encode_frame(dense, _frame(32000, True))


def test_public_flush_reset_close() -> None:
    state = _state()
    with pytest.raises(ValueError):
        flush_encoder(state)
    state = encode_frame(state, _frame(0, True))
    flushed = flush_encoder(state)
    assert flushed["phase"] == "flushed"
    assert flushed["emitted"] == 1
    assert state["phase"] == "encoding"
    with pytest.raises(ValueError):
        encode_frame(flushed, _frame(1000, True))
    reset = reset_encoder(flushed)
    assert reset["phase"] == "configured"
    assert reset["index"] == 0
    assert reset["chunks"] == []
    with pytest.raises(ValueError):
        reset_encoder(reset)
    closed = close_encoder(reset)
    assert closed["phase"] == "closed"
    for operation in (
        lambda: encode_frame(closed, _frame(0, True)),
        lambda: flush_encoder(closed),
        lambda: reset_encoder(closed),
        lambda: close_encoder(closed),
    ):
        with pytest.raises(ValueError):
            operation()


def test_public_chunk_record() -> None:
    chunk = {"timestamp": 33333, "duration": 33333, "key": False, "size": 1000}
    assert encode_chunk(chunk) == "wcc1 0000000000008235 00008235 0 0003e8"
    assert decode_chunk("wcc1 0000000000008235 00008235 0 0003e8") == chunk
    assert decode_chunk(encode_chunk(chunk)) == chunk
    key_chunk = {"timestamp": 0, "duration": 1000, "key": True, "size": 16777215}
    assert encode_chunk(key_chunk) == "wcc1 0000000000000000 000003e8 1 ffffff"
    for bad in (
        "WCC1 0000000000008235 00008235 0 0003e8",
        "wcc1 8235 00008235 0 0003e8",
        "wcc1 0000000000008235 00008235 2 0003e8",
        "wcc1 0000000000008235 00008235 0 000000",
        "wcc1 0000000000008235 00000000 0 0003e8",
        "wcc1 0000000000008235 00008235 0 0003e8 ",
    ):
        with pytest.raises(ValueError):
            decode_chunk(bad)
    with pytest.raises(ValueError):
        encode_chunk(dict(chunk, size=0))