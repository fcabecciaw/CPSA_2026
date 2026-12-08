"""The UVC camera: node selection, controls, frames and failure reporting (NFR-004)."""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cpsa.camera import (
    DEPTH_FOURCC,
    RGB_FOURCC,
    CameraError,
    ReplayCamera,
    UvcCamera,
    VideoNode,
    _Captured,
    resolve_device,
    select_video_node,
    yuyv_to_rgb,
)
from cpsa.config import CameraConfig

REAL_F200_CARD = "Intel(R) RealSense(TM) 3D Camer"


def camera_config(**overrides: object) -> CameraConfig:
    settings: dict[str, object] = {
        "device": "/dev/video-test",
        "match": "RealSense",
        "width": 8,
        "height": 4,
        "fps": 30.0,
        "exposure": 100,
        "gain": 200,
        "white_balance": 4000,
        "backlight_compensation": 0,
        "saturation": 110,
        "power_line_hz": 50,
    }
    settings.update(overrides)
    return CameraConfig(**settings)  # type: ignore[arg-type]


def yuyv(width: int, height: int, value: int = 128) -> bytes:
    return bytes([value]) * (width * height * 2)


class FakeStream:
    """A ``_Stream`` that hands out scripted captures, then idles."""

    def __init__(self, captures: Sequence[_Captured], error: Exception | None = None) -> None:
        self._captures = list(captures)
        self._error = error
        self.controls: dict[str, int] = {}
        self.closed = False
        self._lock = threading.Lock()

    def set_control(self, name: str, value: int) -> None:
        self.controls[name] = value

    def read(self) -> _Captured | None:
        with self._lock:
            if self._captures:
                return self._captures.pop(0)
            error = self._error
        if error is not None:
            raise error
        time.sleep(0.001)
        return None

    def close(self) -> None:
        self.closed = True


class Factory:
    def __init__(self, stream: FakeStream) -> None:
        self.stream = stream
        self.calls: list[tuple[str, int, int, float]] = []

    def __call__(self, device: str, width: int, height: int, fps: float) -> FakeStream:
        self.calls.append((device, width, height, fps))
        return self.stream


def wait_until(condition, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.002)


def make_camera(stream: FakeStream, **overrides: object) -> tuple[UvcCamera, Factory]:
    factory = Factory(stream)
    camera = UvcCamera(camera_config(**overrides), stream_factory=factory)
    return camera, factory


def rgb_node(path: str = "/dev/video0", card: str = REAL_F200_CARD) -> VideoNode:
    return VideoNode(path, card, frozenset({RGB_FOURCC}))


def depth_node(path: str = "/dev/video1", card: str = REAL_F200_CARD) -> VideoNode:
    return VideoNode(path, card, frozenset({DEPTH_FOURCC}))


# --------------------------------------------------------------------------- #
# Node selection
# --------------------------------------------------------------------------- #


def test_the_rgb_node_is_chosen_by_card_and_formats() -> None:
    nodes = [
        VideoNode("/dev/video0", "Integrated Webcam", frozenset({RGB_FOURCC})),
        depth_node(),
        rgb_node("/dev/video2"),
    ]

    assert select_video_node(nodes, match="RealSense").path == "/dev/video2"


def test_a_node_offering_yuyv_and_z16_is_not_the_rgb_node() -> None:
    both = VideoNode("/dev/video0", "F200", frozenset({RGB_FOURCC, DEPTH_FOURCC}))

    with pytest.raises(RuntimeError):
        select_video_node([both], match="F200")


def test_match_is_case_insensitive_and_skips_other_cards() -> None:
    nodes = [rgb_node("/dev/video0", "creative vf0800"), rgb_node("/dev/video1", "F200 RGB")]

    assert select_video_node(nodes, match="f200").path == "/dev/video1"


def test_the_default_match_finds_the_truncated_kernel_card_name() -> None:
    nodes = [rgb_node("/dev/video4", REAL_F200_CARD)]

    assert select_video_node(nodes, match="RealSense").path == "/dev/video4"


def test_no_candidate_lists_what_was_found() -> None:
    nodes = [VideoNode("/dev/video0", "Integrated Webcam", frozenset({"MJPG"}))]

    with pytest.raises(RuntimeError, match="no camera node matching"):
        select_video_node(nodes, match="RealSense")


def test_an_explicit_device_is_returned_unchanged_without_listing() -> None:
    def lister() -> list[VideoNode]:
        raise AssertionError("an explicit device must not probe V4L2")

    assert resolve_device("/dev/video7", lister=lister) == "/dev/video7"


def test_auto_device_is_resolved_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="cpsa.camera"):
        resolved = resolve_device(
            "auto", match="F200", lister=lambda: [depth_node(card="F200"), rgb_node(card="F200")]
        )

    assert resolved == "/dev/video0"
    assert "Camera device 'auto' selected /dev/video0" in caplog.text


def test_auto_without_a_camera_raises() -> None:
    with pytest.raises(RuntimeError, match="no V4L2 nodes"):
        resolve_device("auto", lister=list)


# --------------------------------------------------------------------------- #
# Capture
# --------------------------------------------------------------------------- #


def test_frames_carry_v4l2_timestamps_and_the_configured_controls() -> None:
    data = yuyv(8, 4, 128)
    stream = FakeStream(
        [
            _Captured(ts=5.0, data=data, monotonic=True),
            _Captured(ts=5.033, data=data, monotonic=True),
        ]
    )
    camera, factory = make_camera(stream)
    frames = []
    camera.start(frames.append)
    try:
        wait_until(lambda: len(frames) == 2)
    finally:
        camera.stop()

    assert factory.calls == [("/dev/video-test", 8, 4, 30.0)]
    assert [frame.seq for frame in frames] == [0, 1]
    assert [frame.t for frame in frames] == [5.0, 5.033]
    assert stream.controls == {
        "auto_exposure": 1,
        "exposure_time_absolute": 100,
        "gain": 200,
        "power_line_frequency": 1,
        "white_balance_automatic": 0,
        "white_balance_temperature": 4000,
        "backlight_compensation": 0,
        "saturation": 110,
    }
    rgb = frames[0].decode()
    assert rgb.shape == (4, 8, 3) and rgb.dtype == np.uint8
    assert np.all(np.abs(rgb.astype(int) - 128) <= 5)
    assert stream.closed and not camera.running


def test_auto_white_balance_leaves_the_temperature_control_alone() -> None:
    stream = FakeStream([])
    camera, _ = make_camera(stream, white_balance="auto")
    camera.start(lambda frame: None)
    try:
        assert stream.controls["white_balance_automatic"] == 1
        assert stream.controls["backlight_compensation"] == 0
        assert "white_balance_temperature" not in stream.controls
    finally:
        camera.stop()


def test_the_image_controls_are_applied_again_after_a_restart() -> None:
    stream = FakeStream([])
    camera, _ = make_camera(stream)
    camera.start(lambda frame: None)
    camera.stop()
    stream.controls.clear()

    camera.start(lambda frame: None)
    try:
        assert stream.controls == {
            "auto_exposure": 1,
            "exposure_time_absolute": 100,
            "gain": 200,
            "power_line_frequency": 1,
            "white_balance_automatic": 0,
            "white_balance_temperature": 4000,
            "backlight_compensation": 0,
            "saturation": 110,
        }
    finally:
        camera.stop()


def test_non_monotonic_buffer_timestamps_fall_back_and_warn_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = yuyv(8, 4)
    stream = FakeStream(
        [
            _Captured(ts=1.0, data=data, monotonic=False),
            _Captured(ts=2.0, data=data, monotonic=False),
        ]
    )
    camera, _ = make_camera(stream)
    before = time.monotonic()
    frames = []
    camera.start(frames.append)
    try:
        wait_until(lambda: len(frames) == 2)
    finally:
        camera.stop()
    after = time.monotonic()

    assert all(before - 1.0 <= frame.t <= after + 1.0 for frame in frames)
    assert frames[0].t != 1.0
    assert caplog.text.count("not CLOCK_MONOTONIC") == 1


def test_a_stream_error_is_reported_once_and_stops_delivery() -> None:
    stream = FakeStream([_Captured(ts=1.0, data=yuyv(8, 4), monotonic=True)], error=OSError("lost"))
    camera, _ = make_camera(stream)
    frames: list[object] = []
    errors: list[Exception] = []
    camera.start(frames.append, errors.append)
    try:
        wait_until(lambda: errors)
    finally:
        camera.stop()

    assert len(frames) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], OSError)
    assert not camera.running


def test_a_failing_frame_callback_does_not_stop_delivery() -> None:
    data = yuyv(8, 4)
    stream = FakeStream(
        [
            _Captured(ts=1.0, data=data, monotonic=True),
            _Captured(ts=1.033, data=data, monotonic=True),
        ]
    )
    camera, _ = make_camera(stream)
    frames = []
    calls = 0

    def on_frame(frame: object) -> None:
        nonlocal calls
        calls += 1
        frames.append(frame)
        if calls == 1:
            raise RuntimeError("consumer failed")

    camera.start(on_frame)
    try:
        wait_until(lambda: calls == 2)
    finally:
        camera.stop()

    assert [frame.seq for frame in frames] == [0, 1]


def test_start_is_exclusive_and_stop_is_idempotent() -> None:
    stream = FakeStream([])
    camera, _ = make_camera(stream)
    camera.start(lambda frame: None)
    try:
        with pytest.raises(RuntimeError):
            camera.start(lambda frame: None)
    finally:
        camera.stop()
    camera.stop()

    assert stream.closed


def test_a_control_failure_closes_the_stream_and_raises() -> None:
    class BrokenStream(FakeStream):
        def set_control(self, name: str, value: int) -> None:
            raise RuntimeError("no such control")

    stream = BrokenStream([])
    camera, _ = make_camera(stream)

    with pytest.raises(RuntimeError):
        camera.start(lambda frame: None)

    assert stream.closed
    assert not camera.running


def test_the_camera_can_be_started_again_after_it_stopped() -> None:
    stream = FakeStream([_Captured(ts=1.0, data=yuyv(8, 4), monotonic=True)])
    camera, factory = make_camera(stream)
    frames = []
    camera.start(frames.append)
    wait_until(lambda: len(frames) == 1)
    camera.stop()

    camera.start(frames.append)
    try:
        wait_until(lambda: len(factory.calls) == 2)
    finally:
        camera.stop()

    assert factory.calls[0] == factory.calls[1]


def test_auto_resolves_the_node_again_on_a_restart() -> None:
    listing = [rgb_node("/dev/video0")]
    factory = Factory(FakeStream([]))
    camera = UvcCamera(
        camera_config(device="auto"), device_lister=lambda: list(listing), stream_factory=factory
    )
    camera.start(lambda frame: None)
    camera.stop()
    listing[0] = rgb_node("/dev/video3")
    camera.start(lambda frame: None)
    camera.stop()

    assert [call[0] for call in factory.calls] == ["/dev/video0", "/dev/video3"]


# --------------------------------------------------------------------------- #
# YUYV conversion
# --------------------------------------------------------------------------- #


def test_yuyv_to_rgb_decodes_one_frame() -> None:
    width, height = 64, 48
    raw = np.random.default_rng(5).integers(0, 256, size=width * height * 2, dtype=np.uint8)

    rgb = yuyv_to_rgb(raw.tobytes(), width, height)

    assert rgb.shape == (height, width, 3)
    assert rgb.dtype == np.uint8


def test_yuyv_to_rgb_can_mirror_the_frame_left_to_right() -> None:
    width, height = 64, 48
    raw = np.random.default_rng(7).integers(0, 256, size=width * height * 2, dtype=np.uint8)

    plain = yuyv_to_rgb(raw.tobytes(), width, height)
    mirrored = yuyv_to_rgb(raw.tobytes(), width, height, mirror=True)

    np.testing.assert_array_equal(mirrored, plain[:, ::-1, :])


def test_yuyv_to_rgb_turns_the_frame_for_a_camera_on_its_side() -> None:
    width, height = 64, 48
    raw = np.random.default_rng(9).integers(0, 256, size=width * height * 2, dtype=np.uint8)
    plain = yuyv_to_rgb(raw.tobytes(), width, height)

    clockwise = yuyv_to_rgb(raw.tobytes(), width, height, rotation=90)
    counter = yuyv_to_rgb(raw.tobytes(), width, height, rotation=270)
    mirrored = yuyv_to_rgb(raw.tobytes(), width, height, mirror=True, rotation=90)

    assert clockwise.shape == counter.shape == (width, height, 3)
    np.testing.assert_array_equal(clockwise, np.rot90(plain, k=-1))
    np.testing.assert_array_equal(counter, np.rot90(plain, k=1))
    # The mirror comes first, then the turn.
    np.testing.assert_array_equal(mirrored, np.rot90(plain[:, ::-1, :], k=-1))


def test_yuyv_to_rgb_rejects_a_truncated_buffer() -> None:
    with pytest.raises(ValueError):
        yuyv_to_rgb(b"\x80\x80", 8, 4)


def test_live_controls_reach_the_open_stream_and_survive_a_restart() -> None:
    stream = FakeStream([])
    camera, _ = make_camera(stream)
    camera.start(lambda frame: None)
    try:
        stream.controls.clear()
        camera.set_controls(gain=640, exposure=200, saturation=110)

        # Saturation did not change, so only two control transfers are made.
        assert stream.controls == {"gain": 640, "exposure_time_absolute": 200}
        assert (camera.config.gain, camera.config.exposure, camera.config.saturation) == (
            640,
            200,
            110,
        )
    finally:
        camera.stop()

    stream.controls.clear()
    camera.start(lambda frame: None)
    try:
        assert stream.controls["gain"] == 640
        assert stream.controls["exposure_time_absolute"] == 200
    finally:
        camera.stop()


def test_live_controls_on_a_stopped_camera_only_update_its_settings() -> None:
    stream = FakeStream([])
    camera, _ = make_camera(stream)

    camera.set_controls(saturation=90)

    assert stream.controls == {}
    assert camera.config.saturation == 90


# --------------------------------------------------------------------------- #
# The replay source: the board measures fps without anybody in front of it
# --------------------------------------------------------------------------- #


def write_image(path: Path, image: np.ndarray) -> None:
    """Write one RGB test image as a PNG (the replay source reads it back)."""
    import cv2

    assert cv2.imwrite(str(path), image[:, :, ::-1])  # OpenCV writes BGR


def replay_config(tmp_path: Path, **overrides: object) -> tuple[CameraConfig, Path]:
    """A camera config whose source is ``tmp_path/replay``, plus the directory."""
    directory = tmp_path / "replay"
    directory.mkdir(exist_ok=True)
    settings: dict[str, object] = {
        "fps": 100.0,
        "replay_dir": directory,
        "replay_hold_frames": 2,
        "replay_jitter_px": 0,
    }
    settings.update(overrides)
    return camera_config(**settings), directory


def collect(camera: ReplayCamera, count: int, timeout: float = 3.0) -> list[np.ndarray]:
    """Start the camera, decode ``count`` frames and stop it."""
    frames: list[np.ndarray] = []
    camera.start(lambda frame: frames.append(frame.decode()))
    try:
        deadline = time.monotonic() + timeout
        while len(frames) < count:
            assert time.monotonic() < deadline, "the replay source delivered too few frames"
            time.sleep(0.002)
    finally:
        camera.stop()
    return frames[:count]


def test_the_replay_source_loops_the_images_in_name_order(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path)
    for name, value in (("b.png", 10), ("a.png", 200), ("c.png", 120)):
        write_image(directory / name, np.full((4, 8, 3), value, dtype=np.uint8))

    frames = collect(ReplayCamera(config), 8)

    # Sorted by name: a, b, c; each image held two frames.
    values = [int(frame[0, 0, 0]) for frame in frames]
    assert values[:6] == [200, 200, 10, 10, 120, 120]
    assert values[6:] == [200, 200]  # it loops


def test_the_replay_source_letterboxes_and_mirrors_like_the_camera(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path, replay_hold_frames=60)
    square = np.full((8, 8, 3), 90, dtype=np.uint8)
    square[:, :4] = 200  # the left half: the mirror has to move it right
    write_image(directory / "square.png", square)

    plain = collect(ReplayCamera(config), 1)[0]
    mirrored = collect(ReplayCamera(replace(config, mirror=False)), 1)[0]

    assert plain.shape == (4, 8, 3)
    # 8x8 into 8x4: a 4x4 image centred, so two black columns on each side.
    assert (plain[:, :2] == 0).all() and (plain[:, 6:] == 0).all()
    # Mirror (the default): 8x8 flipped first, so the marker ends on the right.
    assert (plain[:, 4:6] == 200).all() and (plain[:, 2:4] == 90).all()
    # No mirror: the marker stays on the left of the letterbox.
    assert (mirrored[:, 2:4] == 200).all() and (mirrored[:, 4:6] == 90).all()


def test_the_replay_source_follows_a_live_rotation(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path, replay_hold_frames=60)
    write_image(directory / "square.png", np.full((8, 8, 3), 90, dtype=np.uint8))
    camera = ReplayCamera(config)
    frames: list[tuple[int, int]] = []
    camera.start(lambda frame: frames.append((frame.width, frame.decode().shape[1])))
    try:
        deadline = time.monotonic() + 3.0
        while not frames and time.monotonic() < deadline:
            time.sleep(0.01)
        camera.set_controls(gain=300, rotation=90)
        count = len(frames)
        while len(frames) < count + 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        camera.stop()

    assert frames[0] == (8, 8)
    # Portrait 4x8 after the switch: the photos are letterboxed again, upright.
    assert frames[-1] == (4, 4)
    assert camera.config.rotation == 90


def test_the_replay_source_jitters_every_frame_by_a_few_pixels(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path, replay_jitter_px=2, replay_hold_frames=60)
    image = np.full((4, 8, 3), 10, dtype=np.uint8)
    image[1:3, 2:6] = 90  # a block whose position the decode reveals
    write_image(directory / "block.png", image)

    frames = collect(ReplayCamera(config), 12)

    tops = {
        (
            int(np.flatnonzero((frame[:, :, 0] == 90).any(axis=1))[0]),
            int(np.flatnonzero((frame[:, :, 0] == 90).any(axis=0))[0]),
        )
        for frame in frames
    }
    assert len(tops) > 1  # the scene moves, so the still gate keeps inferring
    for row, column in tops:
        assert abs(row - 1) <= 2 and abs(column - 2) <= 2


@pytest.mark.benchmark
def test_the_replay_source_keeps_the_camera_cadence(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path, fps=100.0, replay_hold_frames=1)
    write_image(directory / "one.png", np.full((4, 8, 3), 40, dtype=np.uint8))
    stamps: list[float] = []
    camera = ReplayCamera(config)

    camera.start(lambda frame: stamps.append(frame.t))
    try:
        deadline = time.monotonic() + 3.0
        while len(stamps) < 8:
            assert time.monotonic() < deadline, "the replay source delivered too few frames"
            time.sleep(0.002)
    finally:
        camera.stop()

    gaps = [later - earlier for earlier, later in zip(stamps, stamps[1:], strict=False)]
    assert statistics.median(gaps) == pytest.approx(0.01, rel=0.5)
    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:], strict=False))


def test_the_replay_source_needs_a_directory_of_images(tmp_path: Path) -> None:
    missing = ReplayCamera(camera_config(replay_dir=tmp_path / "missing"))
    with pytest.raises(CameraError, match="not found"):
        missing.start(lambda frame: None)

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("not an image", encoding="utf-8")
    with pytest.raises(CameraError, match="no .*images"):
        ReplayCamera(camera_config(replay_dir=empty)).start(lambda frame: None)


def test_an_unreadable_replay_image_is_skipped(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path, replay_hold_frames=60)
    (directory / "broken.png").write_bytes(b"not a png")
    write_image(directory / "good.png", np.full((4, 8, 3), 70, dtype=np.uint8))

    image = collect(ReplayCamera(config), 1)[0]

    assert (image == 70).all()


def test_the_replay_source_starts_once_and_stops_cleanly(tmp_path: Path) -> None:
    config, directory = replay_config(tmp_path)
    write_image(directory / "one.png", np.full((4, 8, 3), 40, dtype=np.uint8))
    camera = ReplayCamera(config)
    camera.start(lambda frame: None)
    try:
        assert camera.running
        assert camera.image_count == 1
        with pytest.raises(RuntimeError):
            camera.start(lambda frame: None)
    finally:
        camera.stop()

    assert not camera.running
    camera.stop()  # idempotent
