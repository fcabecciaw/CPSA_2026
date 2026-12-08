"""The detection loop: pipelining, publishing, throttling and camera recovery."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cpsa.calibration import Calibration, CalibrationStore
from cpsa.camera import CameraNotFound, VideoFrame
from cpsa.channel import CommandChannel, FrameChannel
from cpsa.config import (
    CameraConfig,
    LogConfig,
    ModelConfig,
    MovenetConfig,
    ShowcaseConfig,
    SmoothingConfig,
    StillConfig,
    TrackerConfig,
    WebConfig,
)
from cpsa.movenet import MovenetPose
from cpsa.pipeline import Pipeline, StartError, cap_admits
from cpsa.yolox import OBJECT_CLASSES, PERSON_CLASSES, Detection, Pass

WIDTH, HEIGHT = 8, 4


class Sink:
    """Records what the pipeline publishes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.messages: list[tuple[str, dict]] = []

    def put(self, topic: str, data: dict) -> bool:
        with self._lock:
            self.messages.append((topic, dict(data)))
        return True

    def topics(self, topic: str) -> list[dict]:
        with self._lock:
            return [data for name, data in self.messages if name == topic]


class FakeCamera:
    def __init__(self) -> None:
        self.running = False
        self.starts = 0
        self.stops = 0
        self.on_frame: Callable[[VideoFrame], None] | None = None
        self.on_error: Callable[[Exception], None] | None = None
        self.controls: list[dict[str, int]] = []
        self._seq = 0

    def set_controls(self, **controls: int) -> None:
        self.controls.append(dict(controls))

    def start(
        self,
        on_frame: Callable[[VideoFrame], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.on_frame = on_frame
        self.on_error = on_error
        self.running = True
        self.starts += 1

    def stop(self) -> None:
        self.running = False
        self.stops += 1

    def push(self, value: int = 0) -> None:
        if not self.running or self.on_frame is None:
            raise AssertionError("the camera is not running")
        rgb = np.full((HEIGHT, WIDTH, 3), value, dtype=np.uint8)
        frame = VideoFrame(
            seq=self._seq, t=time.monotonic(), width=WIDTH, height=HEIGHT, decode=lambda: rgb
        )
        self._seq += 1
        self.on_frame(frame)

    def fail(self, error: Exception) -> None:
        self.running = False
        if self.on_error is not None:
            self.on_error(error)


class FakeDetector:
    def __init__(self, detections: Sequence[Detection] = ()) -> None:
        self.detections = list(detections)
        self.stage_ms = {"preprocess": 1.0, "dpu": 2.0, "decode": 0.5}
        self.calls: list[str] = []
        self.passes: list[Pass | None] = []
        self.frames: list[np.ndarray] = []
        self.closed = False
        self.zooms: list[tuple[float, tuple[float, float]]] = []
        self._token = 0

    def set_zoom(self, zoom: float, zoom_center: tuple[float, float] = (0.5, 0.5)) -> None:
        self.zooms.append((zoom, zoom_center))
        self.calls.append("set_zoom")

    def submit(self, rgb: np.ndarray, pass_: Pass | None = None) -> int:
        self.calls.append("submit")
        self.passes.append(pass_)
        self.frames.append(rgb)
        self._token += 1
        return self._token

    def wait(self, token: int) -> list[Detection]:
        self.calls.append("wait")
        return list(self.detections)

    def close(self) -> None:
        """Release the graph and the buffers, as a model swap does (R2-G)."""
        self.closed = True
        self.calls.append("close")


class SyncDetector:
    """A detector with only ``detect``: the synchronous path."""

    def __init__(self, detections: Sequence[Detection] = ()) -> None:
        self.detections = list(detections)
        self.stage_ms = {"preprocess": 1.0, "dpu": 2.0, "decode": 0.5}
        self.calls = 0
        self.passes: list[Pass | None] = []

    def detect(self, rgb: np.ndarray, pass_: Pass | None = None) -> list[Detection]:
        self.calls += 1
        self.passes.append(pass_)
        return list(self.detections)


class PassDetector(FakeDetector):
    """A detector that returns the detections of the pass it is running.

    The real graph reports only the classes of its pass, so the whole-frame
    pass cannot see the bottle in the crop and the zoomed one cannot see the
    person at the edge: this fake keeps the same split for the loop tests.
    """

    def __init__(self, persons: Sequence[Detection], objects: Sequence[Detection]) -> None:
        super().__init__()
        self.persons = list(persons)
        self.objects = list(objects)
        self._by_token: dict[int, Pass | None] = {}

    def submit(self, rgb: np.ndarray, pass_: Pass | None = None) -> int:
        token = super().submit(rgb, pass_)
        self._by_token[token] = pass_
        return token

    def wait(self, token: int) -> list[Detection]:
        self.calls.append("wait")
        pass_ = self._by_token.pop(token)
        if pass_ is not None and pass_.persons_only:
            return list(self.persons)
        return list(self.objects)


class FakePoseDetector:
    """The MoveNet runner as the loop sees it: a token and one pose."""

    def __init__(self, pose: MovenetPose | None = None) -> None:
        self.pose = pose if pose is not None else DEFAULT_POSE
        self.stage_ms = {"preprocess": 0.4, "dpu": 1.5, "decode": 0.3}
        self.calls: list[str] = []
        self.closed = False
        self._token = 0

    def submit(self, rgb: np.ndarray) -> int:
        self.calls.append("submit")
        self._token += 1
        return self._token

    def wait(self, token: int) -> MovenetPose:
        self.calls.append("wait")
        return self.pose

    def close(self) -> None:
        """Release the graph and the buffers, as a model swap does (R2-G)."""
        self.closed = True
        self.calls.append("close")


class FakeQueue:
    """The ``multiprocessing`` queue surface the command channel needs."""

    def __init__(self, maxsize: int = 8) -> None:
        self._items: deque[tuple[str, dict[str, Any]]] = deque()
        self._maxsize = maxsize

    def put_nowait(self, item: tuple[str, dict[str, Any]]) -> None:
        if len(self._items) >= self._maxsize:
            import queue

            raise queue.Full
        self._items.append(item)

    def get_nowait(self) -> tuple[str, dict[str, Any]]:
        if not self._items:
            import queue

            raise queue.Empty
        return self._items.popleft()

    def close(self) -> None:
        pass


PERSON = Detection(box=(1.0, 1.0, 5.0, 3.0), score=0.75, class_id=0)
BOTTLE = Detection(box=(2.0, 1.2, 3.0, 2.8), score=0.42, class_id=39)
KEYPOINTS = np.array(
    [[1.0 + index % 6, 1.0 + index // 6, 0.9] for index in range(17)], dtype=np.float32
)
DEFAULT_POSE = MovenetPose(keypoints=KEYPOINTS, score=0.75)

DISABLED_STILL = StillConfig(enabled=False, motion_thr=1.0, force_every_s=0.5)
STILL = StillConfig(enabled=True, motion_thr=1.0, force_every_s=30.0)

DEFAULT_TRACKER = TrackerConfig(
    enabled=True,
    iou_match=0.3,
    alpha=0.35,
    fast_alpha=0.8,
    deadband_iou=0.9,
    min_hits=2,
    max_misses=6,
    still=DISABLED_STILL,
)

DEFAULT_SMOOTHING = SmoothingConfig(
    enabled=True,
    min_cutoff=1.0,
    beta=0.02,
    d_cutoff=1.0,
    deadband_px=1.5,
    show_score=0.35,
    hide_score=0.25,
    show_frames=2,
    hide_frames=4,
)


def feed(camera: FakeCamera, count: int = 3, *, value: int = 0, delay: float = 0.03) -> None:
    """Push frames slowly enough that the loop takes each one from the slot."""
    for _ in range(count):
        camera.push(value)
        time.sleep(delay)


def config(
    tmp_path: Path,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
    tracker: TrackerConfig | None = None,
    movenet_enabled: bool = True,
    publish_hz: float = 30.0,
    zoom: float = 1.0,
    alternate: bool = False,
    kind: str = "yolox",
) -> ShowcaseConfig:
    model = tmp_path / "yolox_nano.xmodel"
    model.write_bytes(b"fake xmodel")
    movenet_model = tmp_path / "movenet.xmodel"
    movenet_model.write_bytes(b"fake movenet xmodel")
    # Only a YOLOv5 run installs the YOLOv5 file, so the calibration tests keep
    # reporting YOLOX as the only installed detector.
    yolov5_model = tmp_path / "yolov5_nano.xmodel"
    if kind == "yolov5":
        yolov5_model.write_bytes(b"fake yolov5 xmodel")
    return ShowcaseConfig(
        camera=CameraConfig(
            device="auto",
            match="RealSense",
            width=width,
            height=height,
            fps=60.0,
            exposure=100,
            gain=300,
            white_balance=4000,
            backlight_compensation=0,
            saturation=110,
            power_line_hz=50,
        ),
        tracker=tracker if tracker is not None else DEFAULT_TRACKER,
        model=ModelConfig(
            path=model,
            conf_thr=0.35,
            iou_thr=0.45,
            zoom=zoom,
            alternate=alternate,
            kind=kind,
            yolov5_path=yolov5_model,
        ),
        movenet=MovenetConfig(
            path=movenet_model,
            enabled=movenet_enabled,
            publish_hz=publish_hz,
            smoothing=DEFAULT_SMOOTHING,
        ),
        labels="it",
        web=WebConfig(
            host="127.0.0.1",
            port=8080,
            video_fps=60.0,
            jpeg_quality=70,
            static_dir=Path("web/dist"),
        ),
        log=LogConfig(level="INFO"),
    )


def build(
    tmp_path: Path,
    *,
    detector: object | None = None,
    pose: FakePoseDetector | None = None,
    camera: FakeCamera | None = None,
    tracker: TrackerConfig | None = None,
    commands: CommandChannel | None = None,
    movenet_enabled: bool = True,
    publish_hz: float = 30.0,
    zoom: float = 1.0,
    alternate: bool = False,
    kind: str = "yolox",
    detector_factory: Callable[[ModelConfig], object] | None = None,
    pose_factory: Callable[[MovenetConfig], FakePoseDetector] | None = None,
    calibration_store: CalibrationStore | None = None,
) -> tuple[Pipeline, FakeCamera, Sink, FrameChannel]:
    camera = camera if camera is not None else FakeCamera()
    pose = pose if pose is not None else FakePoseDetector()
    sink = Sink()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    pipeline = Pipeline(
        config(
            tmp_path,
            tracker=tracker,
            movenet_enabled=movenet_enabled,
            publish_hz=publish_hz,
            zoom=zoom,
            alternate=alternate,
            kind=kind,
        ),
        channel=channel,
        messages=sink,  # type: ignore[arg-type]
        detector_factory=detector_factory
        or (lambda model: detector if detector is not None else FakeDetector()),
        movenet_factory=pose_factory or (lambda settings: pose),
        camera_factory=lambda settings: camera,
        commands=commands,
        calibration_store=calibration_store,
    )
    return pipeline, camera, sink, channel


def wait_until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.002)


class RunningPipeline:
    """Start a pipeline in a thread and stop it at the end of the test."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.stop = threading.Event()
        self.thread = threading.Thread(target=pipeline.run, args=(self.stop,), daemon=True)

    def __enter__(self) -> RunningPipeline:
        self.pipeline.start()
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop.set()
        self.thread.join(timeout=3.0)
        assert not self.thread.is_alive()


# --------------------------------------------------------------------------- #
# The frame cadence (a8614b1)
# --------------------------------------------------------------------------- #


def _admitted(arrivals: list[float], max_fps: float) -> int:
    next_due = 0.0
    count = 0
    for now in arrivals:
        admit, next_due = cap_admits(now, next_due, 1.0 / max_fps)
        count += admit
    return count


def test_the_cap_keeps_every_jittered_frame_at_the_camera_rate() -> None:
    # 60 fps camera with +-1 ms jitter: a strict cadence test dropped about a third.
    jitter = [0.001 if index % 2 else -0.001 for index in range(600)]
    arrivals = [1.0 + index / 60.0 + offset for index, offset in enumerate(jitter)]

    assert _admitted(arrivals, max_fps=60.0) == 600


def test_the_cap_still_halves_a_camera_twice_as_fast() -> None:
    arrivals = [1.0 + index / 60.0 for index in range(600)]

    assert _admitted(arrivals, max_fps=30.0) == 300


def test_a_late_frame_does_not_build_credit_for_a_burst() -> None:
    period = 1.0 / 30.0
    admit, next_due = cap_admits(10.0, 1.0, period)

    assert admit is True
    assert cap_admits(10.0 + period / 2, next_due, period)[0] is False


# --------------------------------------------------------------------------- #
# Starting
# --------------------------------------------------------------------------- #


def test_a_missing_model_fails_before_the_camera_opens(tmp_path: Path) -> None:
    camera = FakeCamera()
    pipeline, _, _, channel = build(tmp_path, camera=camera)
    try:
        pipeline._config = ShowcaseConfig(  # type: ignore[misc]
            camera=pipeline._config.camera,
            tracker=pipeline._config.tracker,
            model=ModelConfig(path=tmp_path / "missing.xmodel", conf_thr=0.35, iou_thr=0.45),
            movenet=pipeline._config.movenet,
            labels="it",
            web=pipeline._config.web,
            log=pipeline._config.log,
        )
        with pytest.raises(StartError) as excinfo:
            pipeline.start()
    finally:
        channel.close()
        channel.unlink()

    assert excinfo.value.code == "model_missing"
    assert camera.starts == 0


def test_a_detector_that_cannot_load_is_a_dpu_error(tmp_path: Path) -> None:
    def factory(model: object) -> FakeDetector:
        raise RuntimeError("no VART")

    sink = Sink()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    camera = FakeCamera()
    pipeline = Pipeline(
        config(tmp_path),
        channel=channel,
        messages=sink,  # type: ignore[arg-type]
        detector_factory=factory,
        camera_factory=lambda settings: camera,
    )
    try:
        with pytest.raises(StartError) as excinfo:
            pipeline.start()
    finally:
        channel.close()
        channel.unlink()

    assert excinfo.value.code == "dpu_error"
    assert camera.starts == 0


@pytest.mark.parametrize(
    ("error", "code"),
    [(CameraNotFound("no node"), "camera_missing"), (RuntimeError("busy"), "camera_error")],
)
def test_a_camera_that_cannot_open_reports_the_failure(
    tmp_path: Path, error: Exception, code: str
) -> None:
    class Broken(FakeCamera):
        def start(self, on_frame, on_error=None) -> None:
            raise error

    sink = Sink()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    pipeline = Pipeline(
        config(tmp_path),
        channel=channel,
        messages=sink,  # type: ignore[arg-type]
        detector_factory=lambda model: FakeDetector(),
        movenet_factory=lambda settings: FakePoseDetector(),
        camera_factory=lambda settings: Broken(),
    )
    try:
        with pytest.raises(StartError) as excinfo:
            pipeline.start()
    finally:
        channel.close()
        channel.unlink()

    assert excinfo.value.code == code


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


def test_a_frame_reaches_the_video_and_the_state_with_labels(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            # One frame is in flight while the previous one is decoded, so the
            # first published state follows the second frame.
            feed(camera, value=90)
            wait_until(lambda: sink.topics("showcase.state"))
            state = sink.topics("showcase.state")[0]
            frame = channel.read()
    finally:
        channel.close()
        channel.unlink()

    assert state["model"] == "yolox_nano"
    assert state["width"] == WIDTH and state["height"] == HEIGHT
    assert state["counts"] == [{"label": "persona", "count": 1}]
    assert state["objects"][0]["label"] == "persona"
    assert state["objects"][0]["class_id"] == 0
    assert frame is not None
    seq, image = frame
    assert seq >= 1
    assert not np.all(image == 90)  # the box and the tag were drawn
    assert image[2, 3].tolist() != [90, 90, 90]  # inside the PERSON box


def test_the_state_counts_a_bottle_inside_the_person_box(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON, BOTTLE])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            # The bottle needs its second frame to be shown (score < 0.6) and
            # the state is published at 10 Hz, so wait for a state with both.
            feed(camera, count=10, value=90, delay=0.04)
            wait_until(
                lambda: any(len(state["counts"]) == 2 for state in sink.topics("showcase.state"))
            )
            state = next(item for item in sink.topics("showcase.state") if len(item["counts"]) == 2)
    finally:
        channel.close()
        channel.unlink()

    assert state["counts"] == [
        {"label": "bottiglia", "count": 1},
        {"label": "persona", "count": 1},
    ]
    assert [item["class_id"] for item in state["objects"]] == [PERSON.class_id, BOTTLE.class_id]


@pytest.mark.benchmark  # wall-clock: frames paced by sleep, a loaded host drops one
def test_the_tracker_keeps_the_published_box_still(tmp_path: Path) -> None:
    detector = FakeDetector()
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    offsets = [-0.05, 0.05, -0.03, 0.03, 0.0, -0.05]
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            for offset in offsets:
                detector.detections = [
                    Detection(box=(1.0 + offset, 1.0, 5.0 + offset, 3.0), score=0.8, class_id=0)
                ]
                camera.push()
                time.sleep(0.06)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
    finally:
        channel.close()
        channel.unlink()

    boxes = {
        tuple(item["box"]) for state in sink.topics("showcase.state") for item in state["objects"]
    }
    # The first published box is whichever jittered frame was born; from then
    # on the tracker must never move it.
    assert len(boxes) == 1


def test_a_live_rotation_turns_the_frame_and_drops_the_old_tracks(tmp_path: Path) -> None:
    detector = FakeDetector([Detection(box=(1.0, 1.0, 5.0, 3.0), score=0.8, class_id=0)])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    portrait = np.zeros((WIDTH, HEIGHT, 3), dtype=np.uint8)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            for _ in range(4):
                camera.push()
                time.sleep(0.02)
            wait_until(lambda: any(state["objects"] for state in sink.topics("showcase.state")))
            assert pipeline.set_calibration({"rotation": 90})
            pipeline._calibration_worker.wait_idle()
            assert camera.controls[-1]["rotation"] == 90
            detector.detections = []
            on_frame = camera.on_frame
            assert on_frame is not None
            # The DPU pipelining finishes frame N when N + 1 arrives: two frames.
            for seq in (99, 100):
                on_frame(
                    VideoFrame(
                        seq=seq,
                        t=time.monotonic(),
                        width=HEIGHT,
                        height=WIDTH,
                        decode=lambda: portrait,
                    )
                )
                time.sleep(0.02)
            wait_until(
                lambda: any(state["width"] == HEIGHT for state in sink.topics("showcase.state"))
            )
            frame = channel.read()
    finally:
        channel.close()
        channel.unlink()

    turned = [state for state in sink.topics("showcase.state") if state["width"] == HEIGHT]
    assert turned[0]["height"] == WIDTH
    # The landscape person is not carried into the portrait frame.
    assert turned[0]["objects"] == []
    assert frame is not None and frame[1].shape == (WIDTH, HEIGHT, 3)


def test_a_disabled_tracker_publishes_the_raw_boxes(tmp_path: Path) -> None:
    detector = FakeDetector()
    disabled = TrackerConfig(
        enabled=False,
        iou_match=0.3,
        alpha=0.35,
        fast_alpha=0.8,
        deadband_iou=0.9,
        min_hits=2,
        max_misses=6,
        still=DISABLED_STILL,
    )
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, tracker=disabled)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            for offset in (0.0, 0.0, 0.0, 0.75, 0.75, 0.75):
                detector.detections = [
                    Detection(box=(1.0 + offset, 1.0, 5.0 + offset, 3.0), score=0.8, class_id=0)
                ]
                camera.push()
                time.sleep(0.08)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
    finally:
        channel.close()
        channel.unlink()

    boxes = {
        tuple(item["box"]) for state in sink.topics("showcase.state") for item in state["objects"]
    }
    assert len(boxes) >= 2


# --------------------------------------------------------------------------- #
# The motion gate in front of the DPU (F-S6)
# --------------------------------------------------------------------------- #


def tracker_with_still(**overrides: object) -> TrackerConfig:
    """The default tracker with the motion gate configured for one test."""
    settings: dict[str, object] = {
        "enabled": True,
        "motion_thr": 1.0,
        "force_every_s": 30.0,
    }
    settings.update(overrides)
    return replace(DEFAULT_TRACKER, still=StillConfig(**settings))  # type: ignore[arg-type]


def test_a_still_scene_stops_the_detector_and_keeps_the_published_objects(
    tmp_path: Path,
) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(
        tmp_path, detector=detector, tracker=tracker_with_still()
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 16, delay=0.02)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
            submits = detector.calls.count("submit")
            before = sink.topics("showcase.state")[-1]["objects"]

            # No frame moves the 8x4 camera: the loop draws the same boxes and
            # keeps publishing state, but the DPU is not touched again.
            feed(camera, 16, delay=0.02)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 3)
            time.sleep(0.05)
            submits_after = detector.calls.count("submit")
            after = sink.topics("showcase.state")[-1]["objects"]
    finally:
        channel.close()
        channel.unlink()

    assert submits > 0
    assert submits_after == submits
    assert after == before
    assert [item["label"] for item in after] == ["persona"]


def test_motion_goes_to_the_detector_at_once(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(
        tmp_path, detector=detector, tracker=tracker_with_still()
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 12, delay=0.02)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
            submits = detector.calls.count("submit")

            camera.push(200)
            wait_until(lambda: detector.calls.count("submit") > submits)
            submits_after = detector.calls.count("submit")
    finally:
        channel.close()
        channel.unlink()

    assert submits_after == submits + 1


def test_a_still_scene_is_refreshed_every_force_every_s(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(
        tmp_path,
        detector=detector,
        tracker=tracker_with_still(force_every_s=0.15),
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 6, delay=0.02)
            wait_until(lambda: sink.topics("showcase.state"))
            submits = detector.calls.count("submit")

            # 14 still frames over about 0.4 s: the gate skips most of them but
            # the refresh timer lets a new still object through every 0.15 s.
            feed(camera, 14, delay=0.03)
            time.sleep(0.1)
            submitted = detector.calls.count("submit") - submits
    finally:
        channel.close()
        channel.unlink()

    assert 2 <= submitted < 14


@pytest.mark.benchmark  # wall-clock: frames paced by sleep, a loaded host drops one
def test_a_disabled_gate_infers_on_every_frame(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(
        tmp_path, detector=detector, tracker=tracker_with_still(enabled=False)
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 6, delay=0.02)
            wait_until(lambda: sink.topics("showcase.state"))
            submits = detector.calls.count("submit")

            feed(camera, 10, delay=0.03)
            time.sleep(0.1)
            submitted = detector.calls.count("submit") - submits
    finally:
        channel.close()
        channel.unlink()

    assert submitted == 10


# --------------------------------------------------------------------------- #
# The alternating passes: whole frame for persons, crop for everything else
# --------------------------------------------------------------------------- #

#: A person walking in at the left edge: the crop of a zoomed pass never sees it.
EDGE_PERSON = Detection(box=(0.0, 0.0, 1.5, 4.0), score=0.8, class_id=0)
#: A small object in the middle: the whole frame shrinks it below a stride cell.
CENTRE_BOTTLE = Detection(box=(3.0, 1.5, 4.5, 3.0), score=0.5, class_id=39)


def shown_labels(sink: Sink) -> list[str]:
    """The labels of the newest published state, sorted."""
    return sorted(item["label"] for item in sink.topics("showcase.state")[-1]["objects"])


def test_the_alternating_passes_are_the_whole_frame_then_the_zoom(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, zoom=1.5, alternate=True)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 8, delay=0.03)
            wait_until(lambda: len(detector.passes) >= 4)
            passes = list(detector.passes[:4])
    finally:
        channel.close()
        channel.unlink()

    assert passes == [
        Pass(1.0, PERSON_CLASSES),
        Pass(1.5, OBJECT_CLASSES),
        Pass(1.0, PERSON_CLASSES),
        Pass(1.5, OBJECT_CLASSES),
    ]


def test_without_alternation_every_frame_runs_the_configured_zoom(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, zoom=1.5, alternate=False)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 8, delay=0.03)
            wait_until(lambda: len(detector.passes) >= 4)
            passes = list(detector.passes[:4])
    finally:
        channel.close()
        channel.unlink()

    assert passes == [None, None, None, None]


def test_a_person_at_the_frame_edge_survives_the_zoom_passes(tmp_path: Path) -> None:
    detector = PassDetector([EDGE_PERSON], [CENTRE_BOTTLE])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, zoom=1.5, alternate=True)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 14, value=90, delay=0.04)
            wait_until(
                lambda: any(len(state["objects"]) == 2 for state in sink.topics("showcase.state"))
            )
            # Ten more frames: half of them are zooms that cannot see the edge.
            feed(camera, 10, value=90, delay=0.03)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
            time.sleep(0.1)
            labels = shown_labels(sink)
    finally:
        channel.close()
        channel.unlink()

    assert labels == ["bottiglia", "persona"]


def test_a_small_object_in_the_crop_survives_the_whole_frame_passes(tmp_path: Path) -> None:
    detector = PassDetector([EDGE_PERSON], [CENTRE_BOTTLE])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, zoom=1.5, alternate=True)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 14, value=90, delay=0.04)
            wait_until(
                lambda: any(len(state["objects"]) == 2 for state in sink.topics("showcase.state"))
            )
            feed(camera, 10, value=90, delay=0.03)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
            time.sleep(0.1)
            latest = sink.topics("showcase.state")[-1]["objects"]
            classes = sorted(item["class_id"] for item in latest)
    finally:
        channel.close()
        channel.unlink()

    assert classes == [0, 39]


def test_the_alternating_passes_still_go_through_the_motion_gate(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(
        tmp_path,
        detector=detector,
        tracker=tracker_with_still(),
        zoom=1.5,
        alternate=True,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 16, delay=0.02)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
            passes = list(detector.passes[:4])
            submits = detector.calls.count("submit")

            # The frames do not move: alternating does not defeat the gate, so
            # the DPU is not touched again.
            feed(camera, 16, delay=0.02)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 3)
            time.sleep(0.05)
            submits_after = detector.calls.count("submit")
    finally:
        channel.close()
        channel.unlink()

    assert {item.zoom for item in passes if item is not None} == {1.0, 1.5}
    assert submits > 0
    assert submits_after == submits


def test_the_stage_flags_name_the_pass_of_each_frame() -> None:
    from cpsa.pipeline import _pass_flags

    assert _pass_flags(None) == {}
    assert _pass_flags(Pass(1.0, PERSON_CLASSES)) == {"full": 1.0, "zoom": 0.0}
    assert _pass_flags(Pass(1.5, OBJECT_CLASSES)) == {"full": 0.0, "zoom": 1.0}


def test_a_detector_without_submit_runs_the_synchronous_path(tmp_path: Path) -> None:
    detector = SyncDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera)
            wait_until(lambda: sink.topics("showcase.state"))
            # States are throttled to 10 Hz; feed over more than one period.
            feed(camera, 6, delay=0.06)
            wait_until(lambda: len(sink.topics("showcase.state")) >= 2)
    finally:
        channel.close()
        channel.unlink()

    assert detector.calls >= 2


def test_the_state_is_throttled_to_ten_hertz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cpsa import pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "STATE_PERIOD_S", 10.0)
    pipeline, camera, sink, channel = build(tmp_path)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 5)
            wait_until(lambda: sink.topics("showcase.state"))
            time.sleep(0.1)
    finally:
        channel.close()
        channel.unlink()

    assert len(sink.topics("showcase.state")) == 1


def test_the_next_frame_is_submitted_before_the_previous_is_waited_for(
    tmp_path: Path,
) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 4)
            wait_until(lambda: detector.calls.count("wait") >= 2)
    finally:
        channel.close()
        channel.unlink()

    # The pipeline submits the second frame before it waits for the first one:
    # that overlap is what makes a 60 fps loop possible.
    assert detector.calls[:3] == ["submit", "submit", "wait"]
    assert detector.calls.count("submit") >= detector.calls.count("wait") >= 2


def test_a_detector_failure_does_not_stop_the_loop(tmp_path: Path) -> None:
    class Flaky(FakeDetector):
        def submit(self, rgb: np.ndarray) -> int:
            if not self.calls:
                self.calls.append("submit")
                raise RuntimeError("DPU job failed")
            return super().submit(rgb)

    detector = Flaky([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            camera.push()
            wait_until(
                lambda: sink.topics("status") and "dpu_error" in sink.topics("status")[-1]["errors"]
            )
            feed(camera)
            wait_until(lambda: sink.topics("showcase.state"))
    finally:
        channel.close()
        channel.unlink()

    assert sink.topics("showcase.state")


def test_the_camera_error_is_published_and_the_camera_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cpsa import pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "CAMERA_RETRY_S", 0.01)
    camera = FakeCamera()
    pipeline, _, sink, channel = build(tmp_path, camera=camera)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera)
            wait_until(lambda: sink.topics("showcase.state"))
            camera.fail(CameraNotFound("unplugged"))

            def recovered() -> bool:
                """A ``status`` with ``camera: ok`` published after the failure."""
                seen_missing = False
                for status in sink.topics("status"):
                    if status["camera"] == "missing":
                        seen_missing = True
                    elif seen_missing and status["camera"] == "ok":
                        return True
                return False

            wait_until(lambda: camera.starts == 2)
            wait_until(recovered)
            statuses = sink.topics("status")
    finally:
        channel.close()
        channel.unlink()

    assert camera.stops >= 1
    assert any(status["camera"] == "missing" for status in statuses)
    assert any("camera_missing" in status["errors"] for status in statuses)


def test_stop_releases_the_camera_and_the_detector(tmp_path: Path) -> None:
    detector = FakeDetector()
    pipeline, camera, _sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
        wait_until(lambda: camera.stops >= 1)
        assert pipeline._runner is None  # type: ignore[attr-defined]
    finally:
        channel.close()
        channel.unlink()

    assert detector.closed
    assert camera.stops >= 1
    assert not camera.running


def test_the_stage_timings_are_logged_once_per_period(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cpsa import pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "TIMING_PERIOD_S", 0.01)
    pipeline, camera, sink, channel = build(tmp_path)
    try:
        with (
            caplog.at_level(logging.INFO, logger="cpsa.pipeline"),
            RunningPipeline(pipeline),
        ):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 8, delay=0.02)
            wait_until(lambda: "showcase stages over" in caplog.text)
    finally:
        channel.close()
        channel.unlink()

    assert "showcase stages over" in caplog.text
    assert "track=" in caplog.text
    assert "movenet_dpu" not in caplog.text
    assert "full=" in caplog.text
    assert "zoom=" in caplog.text
    assert "total_fps=" in caplog.text


def test_status_reports_starting_before_the_loop_and_running_after(tmp_path: Path) -> None:
    pipeline, camera, sink, channel = build(tmp_path)
    try:
        assert pipeline.status()["state"] == "starting"
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera)
            wait_until(lambda: sink.topics("status"))
            running = pipeline.status()
    finally:
        channel.close()
        channel.unlink()

    assert running["state"] == "running"
    assert running["camera"] == "ok"
    assert running["model"] == "yolox_nano"
    assert running["fps"] is not None and running["fps"] >= 0.0


# --------------------------------------------------------------------------- #
# One DPU model at a time (R2-G)
# --------------------------------------------------------------------------- #


def test_start_loads_yolox_and_leaves_movenet_alone(tmp_path: Path) -> None:
    builds: list[str] = []
    pose = FakePoseDetector()

    def pose_factory(settings: MovenetConfig) -> FakePoseDetector:
        builds.append(settings.name)
        return pose

    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, pose_factory=pose_factory)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 3)
            wait_until(lambda: sink.topics("showcase.state"))
            status = pipeline.status()
    finally:
        channel.close()
        channel.unlink()

    assert builds == []
    assert pose.calls == []
    assert status["active_model"] == "yolox"
    assert status["switching"] is False
    assert status["swap_ms"] is None


def test_the_swap_drains_and_releases_before_it_builds_the_other_model(
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class RecordingDetector(FakeDetector):
        def submit(self, rgb: np.ndarray) -> int:
            events.append("yolox.submit")
            return super().submit(rgb)

        def wait(self, token: int) -> list[Detection]:
            events.append("yolox.wait")
            return super().wait(token)

        def close(self) -> None:
            events.append("yolox.close")
            super().close()

    class RecordingPose(FakePoseDetector):
        def submit(self, rgb: np.ndarray) -> int:
            events.append("movenet.submit")
            return super().submit(rgb)

        def wait(self, token: int) -> MovenetPose:
            events.append("movenet.wait")
            return super().wait(token)

        def close(self) -> None:
            events.append("movenet.close")
            super().close()

    def pose_factory(settings: MovenetConfig) -> RecordingPose:
        events.append("movenet.build")
        return RecordingPose()

    pipeline, camera, _sink, channel = build(
        tmp_path,
        detector_factory=lambda model: RecordingDetector([PERSON]),
        pose_factory=pose_factory,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 3)
            wait_until(lambda: "yolox.wait" in events)
            assert pipeline.set_model("movenet") is True
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            feed(camera, 3)
            wait_until(lambda: "movenet.wait" in events)
            time.sleep(0.05)
    finally:
        channel.close()
        channel.unlink()

    released = events.index("yolox.close")
    assert released < events.index("movenet.build")
    # The job in flight was waited for before the graph and its buffers went.
    assert events[:released].count("yolox.submit") == events[:released].count("yolox.wait")
    # And YOLOX never touches the DPU again while MoveNet is loaded.
    assert "yolox.submit" not in events[released:]
    assert "movenet.submit" in events[released:]


def test_a_set_to_the_loaded_model_is_a_no_op(tmp_path: Path) -> None:
    detector = FakeDetector([PERSON])
    pipeline, camera, _sink, channel = build(tmp_path, detector=detector)
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 2)
            assert pipeline.set_model("yolox") is True
            time.sleep(0.1)
            status = pipeline.status()
            assert pipeline._requested_model is None  # type: ignore[attr-defined]
            assert not detector.closed
    finally:
        channel.close()
        channel.unlink()

    assert status["active_model"] == "yolox"
    assert status["swap_ms"] is None


def test_switching_is_visible_in_status_while_the_model_loads(tmp_path: Path) -> None:
    loading = threading.Event()
    release = threading.Event()

    def pose_factory(settings: MovenetConfig) -> FakePoseDetector:
        loading.set()
        assert release.wait(2.0)
        return FakePoseDetector()

    pipeline, camera, _sink, channel = build(
        tmp_path,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=pose_factory,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 2)
            assert pipeline.set_model("movenet") is True
            wait_until(loading.is_set)
            during = pipeline.status()
            release.set()
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            after = pipeline.status()
    finally:
        channel.close()
        channel.unlink()

    assert during["switching"] is True
    assert during["active_model"] == "yolox"
    assert after["switching"] is False
    assert after["swap_ms"] is not None and after["swap_ms"] >= 0.0


def test_a_second_set_during_a_swap_queues_the_way_back(tmp_path: Path) -> None:
    loading = threading.Event()
    release = threading.Event()
    builds: list[str] = []

    def pose_factory(settings: MovenetConfig) -> FakePoseDetector:
        builds.append(settings.name)
        loading.set()
        assert release.wait(2.0)
        return FakePoseDetector()

    pipeline, camera, _sink, channel = build(
        tmp_path,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=pose_factory,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 2)
            assert pipeline.set_model("movenet") is True
            wait_until(loading.is_set)
            # The dashboard clicks YOLOX again while MoveNet is still loading:
            # the request is kept, so the loop swaps back after it.
            assert pipeline.set_model("yolox") is True
            release.set()
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            wait_until(lambda: pipeline.status()["active_model"] == "yolox")
            back = pipeline.status()
    finally:
        channel.close()
        channel.unlink()

    assert builds == ["movenet"]
    assert back["switching"] is False
    assert back["swap_ms"] is not None


def test_a_failed_load_restores_the_previous_model(tmp_path: Path) -> None:
    builds: list[str] = []

    def pose_factory(settings: MovenetConfig) -> FakePoseDetector:
        builds.append(settings.name)
        raise RuntimeError("no VART for movenet")

    pipeline, camera, sink, channel = build(
        tmp_path,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=pose_factory,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 2)
            wait_until(lambda: sink.topics("showcase.state"))
            assert pipeline.set_model("movenet") is True
            wait_until(lambda: pipeline.status()["swap_ms"] is not None)
            failed = pipeline.status()
            states_before = len(sink.topics("showcase.state"))
            # The restored model keeps the loop alive, and its good frames do
            # not hide the failure the swap reported.
            feed(camera, 4, delay=0.06)
            wait_until(lambda: sink.topics("showcase.state"))
            time.sleep(0.05)
            recovered = pipeline.status()
    finally:
        channel.close()
        channel.unlink()

    assert builds == ["movenet"]
    assert failed["active_model"] == "yolox"
    assert failed["switching"] is False
    assert "dpu_error" in failed["errors"]
    assert sink.topics("showcase.state")
    assert len(sink.topics("showcase.state")) >= states_before
    assert "dpu_error" in recovered["errors"]


def test_each_view_runs_and_publishes_only_its_own_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cpsa import pipeline as pipeline_module

    drawn: list[str] = []

    def boxes(rgb: np.ndarray, objects: object) -> np.ndarray:
        drawn.append("boxes")
        return rgb

    def skeleton(rgb: np.ndarray, keypoints: object) -> np.ndarray:
        drawn.append("skeleton")
        return rgb

    monkeypatch.setattr(pipeline_module, "draw_overlay", boxes)
    monkeypatch.setattr(pipeline_module, "draw_skeleton", skeleton)
    pipeline, camera, sink, channel = build(
        tmp_path,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=lambda settings: FakePoseDetector(),
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 3)
            wait_until(lambda: "boxes" in drawn)
            objects_before = len(sink.topics("showcase.state"))

            assert pipeline.set_model("movenet") is True
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            feed(camera, 4, delay=0.08)
            wait_until(lambda: "skeleton" in drawn)
            time.sleep(0.1)
            objects_during = len(sink.topics("showcase.state"))
            poses = len(sink.topics("pose.state"))

            assert pipeline.set_model("yolox") is True
            wait_until(lambda: pipeline.status()["active_model"] == "yolox")
            poses_after_swap = len(sink.topics("pose.state"))
            feed(camera, 4, delay=0.08)
            wait_until(lambda: len(sink.topics("showcase.state")) > objects_during)
            time.sleep(0.1)
            poses_end = len(sink.topics("pose.state"))
    finally:
        channel.close()
        channel.unlink()

    assert drawn[0] == "boxes"
    assert poses >= 1
    # F-E1: each state belongs to the model that produced it.
    assert objects_during == objects_before
    assert poses_end == poses_after_swap


def test_pose_state_is_throttled_to_the_configured_rate(tmp_path: Path) -> None:
    pipeline, camera, sink, channel = build(
        tmp_path,
        publish_hz=5.0,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=lambda settings: FakePoseDetector(),
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            assert pipeline.set_model("movenet") is True
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            objects = len(sink.topics("showcase.state"))
            feed(camera, 8, delay=0.07)
            wait_until(lambda: sink.topics("pose.state"))
            time.sleep(0.05)
    finally:
        channel.close()
        channel.unlink()

    poses = sink.topics("pose.state")
    assert 1 <= len(poses) <= 4
    assert len(sink.topics("showcase.state")) == objects


def test_a_model_set_command_reaches_the_pipeline(tmp_path: Path) -> None:
    commands = CommandChannel(FakeQueue())
    pipeline, camera, sink, channel = build(
        tmp_path,
        commands=commands,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=lambda settings: FakePoseDetector(),
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            commands.put("model.set", {"model": "movenet"})
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            feed(camera)
            wait_until(lambda: sink.topics("status")[-1]["active_model"] == "movenet")
    finally:
        channel.close()
        channel.unlink()

    assert sink.topics("status")[-1]["active_model"] == "movenet"
    assert sink.topics("status")[-1]["swap_ms"] is not None


def test_an_unknown_model_is_rejected_without_switching(tmp_path: Path) -> None:
    builds: list[str] = []

    def pose_factory(settings: MovenetConfig) -> FakePoseDetector:
        builds.append(settings.name)
        return FakePoseDetector()

    pipeline, camera, _sink, channel = build(
        tmp_path,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose_factory=pose_factory,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            assert pipeline.set_model("medical") is False
            assert pipeline.status()["active_model"] == "yolox"
            assert pipeline.set_model("movenet") is True
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
    finally:
        channel.close()
        channel.unlink()

    assert builds == ["movenet"]


def test_movenet_disabled_rejects_the_swap(tmp_path: Path) -> None:
    calls: list[str] = []

    def factory(settings: object) -> FakePoseDetector:
        calls.append("built")
        return FakePoseDetector()

    sink = Sink()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    camera = FakeCamera()
    pipeline = Pipeline(
        config(tmp_path, movenet_enabled=False),
        channel=channel,
        messages=sink,  # type: ignore[arg-type]
        detector_factory=lambda model: FakeDetector([PERSON]),
        movenet_factory=factory,
        camera_factory=lambda settings: camera,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 4)
            wait_until(lambda: sink.topics("showcase.state"))
            time.sleep(0.1)
            assert pipeline.set_model("movenet") is False
    finally:
        channel.close()
        channel.unlink()

    assert calls == []
    assert sink.topics("pose.state") == []
    assert pipeline.status()["active_model"] == "yolox"


def test_a_movenet_frame_failure_does_not_stop_the_loop(tmp_path: Path) -> None:
    class FlakyPose(FakePoseDetector):
        def submit(self, rgb: np.ndarray) -> int:
            if not self.calls:
                self.calls.append("submit")
                raise RuntimeError("MoveNet DPU job failed")
            return super().submit(rgb)

    pose = FlakyPose()
    pipeline, camera, sink, channel = build(
        tmp_path,
        detector_factory=lambda model: FakeDetector([PERSON]),
        pose=pose,
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            assert pipeline.set_model("movenet") is True
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            camera.push()
            wait_until(
                lambda: sink.topics("status") and "dpu_error" in sink.topics("status")[-1]["errors"]
            )
            feed(camera, 4)
            wait_until(lambda: sink.topics("pose.state"))
            wait_until(lambda: "dpu_error" not in pipeline.status()["errors"])
    finally:
        channel.close()
        channel.unlink()

    # The loop keeps submitting after the failed frame, and the error of a
    # failed frame is cleared by the next good one.
    assert pose.calls.count("submit") >= 2
    assert "dpu_error" not in pipeline.status()["errors"]


# --------------------------------------------------------------------------- #
# Live calibration (debug panel)
# --------------------------------------------------------------------------- #


def test_the_status_reports_the_yaml_calibration_by_default(tmp_path: Path) -> None:
    pipeline, _camera, _sink, channel = build(tmp_path)
    try:
        assert pipeline.status()["calibration"] == {
            "detector": "yolox",
            "detectors": ["yolox"],
            "zoom": 1.0,
            "zoom_center": [0.5, 0.5],
            "gain": 300,
            "exposure": 100,
            "saturation": 110,
            "rotation": 0,
            "person_conf": 0.35,
            "held_conf": 0.35,
            "object_conf": 0.35,
        }
    finally:
        channel.close()
        channel.unlink()


def test_a_calibration_command_reaches_the_detector_the_camera_and_the_file(
    tmp_path: Path,
) -> None:
    commands = CommandChannel(FakeQueue())
    detector = FakeDetector([PERSON])
    store = CalibrationStore(tmp_path / "cal" / "calibration.json")
    pipeline, camera, sink, channel = build(
        tmp_path, detector=detector, commands=commands, calibration_store=store
    )
    try:
        with RunningPipeline(pipeline):
            feed(camera, 2)
            commands.put(
                "calibration.set",
                {"zoom": 1.5, "zoom_center": [0.4, 0.6], "gain": 640, "exposure": 200},
            )
            wait_until(lambda: detector.zooms == [(1.5, (0.4, 0.6))])
            wait_until(lambda: (sink.topics("status")[-1]["calibration"] or {}).get("gain") == 640)
            wait_until(lambda: store.path.exists() and bool(camera.controls))
            submits_before = detector.calls.count("submit")
            feed(camera, 2)
            wait_until(lambda: detector.calls.count("submit") > submits_before)
    finally:
        channel.close()
        channel.unlink()

    expected = {
        "detector": "yolox",
        "detectors": ["yolox"],
        "zoom": 1.5,
        "zoom_center": [0.4, 0.6],
        "gain": 640,
        "exposure": 200,
        "saturation": 110,
        "rotation": 0,
        "person_conf": 0.35,
        "held_conf": 0.35,
        "object_conf": 0.35,
    }
    assert sink.topics("status")[-1]["calibration"] == expected
    assert camera.controls[-1] == {"gain": 640, "exposure": 200, "saturation": 110, "rotation": 0}
    assert store.load() == {
        "detector": "yolox",
        "zoom": 1.5,
        "zoom_center": (0.4, 0.6),
        "gain": 640,
        "exposure": 200,
        "saturation": 110,
        "rotation": 0,
        "person_conf": 0.35,
        "held_conf": 0.35,
        "object_conf": 0.35,
    }
    # The zoom changed in place: the runner was closed only by the final stop,
    # and the frames after it went to the same runner.
    assert detector.calls.count("close") == 1
    assert "submit" in detector.calls[detector.calls.index("set_zoom") :]


def test_a_reset_restores_the_yaml_values_and_removes_the_file(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "calibration.json")
    detector = FakeDetector()
    pipeline, camera, _sink, channel = build(tmp_path, detector=detector, calibration_store=store)
    try:
        pipeline.start()
        assert pipeline.set_calibration({"zoom": 1.8, "saturation": 60})
        pipeline._calibration_worker.wait_idle()
        assert store.path.exists()

        pipeline.reset_calibration()
        pipeline._calibration_worker.wait_idle()
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert not store.path.exists()
    assert pipeline.calibration == Calibration(
        zoom=1.0, zoom_center=(0.5, 0.5), gain=300, exposure=100, saturation=110
    )
    assert detector.zooms[-1] == (1.0, (0.5, 0.5))
    assert camera.controls[-1] == {"gain": 300, "exposure": 100, "saturation": 110, "rotation": 0}


def test_a_stored_calibration_overrides_the_yaml_at_start(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "calibration.json")
    store.save(Calibration(zoom=1.4, zoom_center=(0.5, 0.3), gain=500, exposure=200, saturation=90))
    models: list[ModelConfig] = []
    cameras: list[CameraConfig] = []
    camera = FakeCamera()
    channel = FrameChannel.create(WIDTH, HEIGHT)

    def detector_factory(model: ModelConfig) -> FakeDetector:
        models.append(model)
        return FakeDetector()

    def camera_factory(settings: CameraConfig) -> FakeCamera:
        cameras.append(settings)
        return camera

    pipeline = Pipeline(
        config(tmp_path),
        channel=channel,
        messages=Sink(),  # type: ignore[arg-type]
        detector_factory=detector_factory,
        movenet_factory=lambda settings: FakePoseDetector(),
        camera_factory=camera_factory,
        calibration_store=store,
    )
    try:
        pipeline.start()
        status = pipeline.status()
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert (models[0].zoom, models[0].zoom_center) == (1.4, (0.5, 0.3))
    assert (cameras[0].gain, cameras[0].exposure, cameras[0].saturation) == (500, 200, 90)
    assert status["calibration"]["gain"] == 500

    # The YAML stays the base: a reset goes back to it, not to the file.
    pipeline.reset_calibration()
    assert pipeline.calibration.gain == 300


def test_a_model_swap_back_to_yolox_keeps_the_calibrated_zoom(tmp_path: Path) -> None:
    models: list[ModelConfig] = []

    def detector_factory(model: ModelConfig) -> FakeDetector:
        models.append(model)
        return FakeDetector()

    commands = CommandChannel(FakeQueue())
    pipeline, camera, _sink, channel = build(
        tmp_path, commands=commands, detector_factory=detector_factory
    )
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            commands.put("calibration.set", {"zoom": 1.6})
            commands.put("model.set", {"model": "movenet"})
            wait_until(lambda: pipeline.status()["active_model"] == "movenet")
            commands.put("model.set", {"model": "yolox"})
            wait_until(lambda: len(models) == 2)
    finally:
        channel.close()
        channel.unlink()

    assert models[0].zoom == 1.0
    assert models[1].zoom == 1.6


def test_an_invalid_calibration_from_the_channel_changes_nothing(tmp_path: Path) -> None:
    pipeline, camera, sink, channel = build(tmp_path)
    try:
        before = pipeline.calibration
        assert not pipeline.set_calibration({"gain": 5})
        assert not pipeline.set_calibration({"zoom": 1.2, "contrast": 3})
    finally:
        channel.close()
        channel.unlink()

    assert pipeline.calibration == before
    assert camera.controls == []
    assert sink.topics("status") == []


# --------------------------------------------------------------------------- #
# Object detector switch: YOLOX-nano <-> YOLOv5-nano (calibration.set detector)
# --------------------------------------------------------------------------- #


class DetectorFactory:
    """Builds a fake runner per kind, records every build, can fail one kind."""

    def __init__(self, fail: set[str] | None = None) -> None:
        self.fail = fail if fail is not None else set()
        self.built: list[tuple[str, FakeDetector]] = []

    def __call__(self, model: ModelConfig) -> FakeDetector:
        if model.kind in self.fail:
            raise RuntimeError(f"{model.kind} graph rejected")
        runner = FakeDetector([PERSON])
        self.built.append((model.kind, runner))
        return runner

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.built]


def build_with_yolov5(
    tmp_path: Path,
    factory: DetectorFactory,
    *,
    commands: CommandChannel | None = None,
    store: CalibrationStore | None = None,
    installed: bool = True,
    kind: str = "yolox",
) -> tuple[Pipeline, FakeCamera, Sink, FrameChannel]:
    base = config(tmp_path)
    yolov5 = tmp_path / "yolov5_nano.xmodel"
    if installed:
        yolov5.write_bytes(b"fake yolov5 xmodel")
    settings = replace(base, model=replace(base.model, yolov5_path=yolov5, kind=kind))
    camera = FakeCamera()
    sink = Sink()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    pipeline = Pipeline(
        settings,
        channel=channel,
        messages=sink,  # type: ignore[arg-type]
        detector_factory=factory,
        movenet_factory=lambda settings: FakePoseDetector(),
        camera_factory=lambda settings: camera,
        commands=commands,
        calibration_store=store,
    )
    return pipeline, camera, sink, channel


def test_calibration_swaps_the_object_detector_with_the_exclusive_swap(tmp_path: Path) -> None:
    commands = CommandChannel(FakeQueue())
    factory = DetectorFactory()
    store = CalibrationStore(tmp_path / "calibration.json")
    pipeline, camera, sink, channel = build_with_yolov5(
        tmp_path, factory, commands=commands, store=store
    )
    try:
        with RunningPipeline(pipeline):
            feed(camera, 2)
            first = factory.built[0][1]
            commands.put("calibration.set", {"detector": "yolov5"})
            wait_until(lambda: factory.kinds() == ["yolox", "yolov5"])
            wait_until(lambda: pipeline.status()["model"] == "yolov5_nano")
            feed(camera, 2)
            second = factory.built[1][1]
            wait_until(lambda: "submit" in second.calls)
            pipeline._calibration_worker.wait_idle()
    finally:
        channel.close()
        channel.unlink()

    # Released before the other graph was built; the frames went to YOLOv5.
    assert first.closed
    assert sink.topics("status")[-1]["calibration"]["detector"] == "yolov5"
    assert sink.topics("status")[-1]["calibration"]["detectors"] == ["yolox", "yolov5"]
    assert any(status["switching"] for status in sink.topics("status"))
    assert sink.topics("showcase.state")[-1]["model"] == "yolov5_nano"
    assert store.load()["detector"] == "yolov5"
    assert sink.topics("status")[-1]["active_model"] == "yolox"


def test_the_job_in_flight_is_drained_before_the_detector_is_released(tmp_path: Path) -> None:
    factory = DetectorFactory()
    pipeline, _camera, _sink, channel = build_with_yolov5(tmp_path, factory)
    try:
        pipeline.start()
        yolox = factory.built[0][1]
        token = yolox.submit(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
        pending = _pending_frame(token)
        assert pipeline.set_calibration({"detector": "yolov5"})

        assert pipeline._apply_model_request(pending) is None
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert yolox.calls[-3:] == ["submit", "wait", "close"]
    assert factory.kinds() == ["yolox", "yolov5"]


def _pending_frame(token: int) -> Any:
    """A ``_PendingFrame`` holding only a DPU token, as a frame in flight."""
    from cpsa.pipeline import _PendingFrame

    fields = {name: None for name in _PendingFrame.__dataclass_fields__}
    fields.update(token=token, camera_ms=0.0)
    return _PendingFrame(**fields)


def test_a_detector_that_fails_to_load_rolls_back_and_says_so(tmp_path: Path) -> None:
    factory = DetectorFactory(fail={"yolov5"})
    store = CalibrationStore(tmp_path / "calibration.json")
    pipeline, _camera, sink, channel = build_with_yolov5(tmp_path, factory, store=store)
    try:
        pipeline.start()
        assert pipeline.set_calibration({"detector": "yolov5", "gain": 640})
        pipeline._apply_model_request(None)
        pipeline._calibration_worker.wait_idle()
        status = pipeline.status()
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert factory.kinds() == ["yolox", "yolox"]
    assert factory.built[0][1].closed
    assert status["calibration"]["detector"] == "yolox"
    assert status["calibration"]["gain"] == 640
    assert status["model"] == "yolox_nano"
    assert "dpu_error" in status["errors"]
    assert store.load()["detector"] == "yolox"
    # No retry loop: the restored detector matches the calibration.
    pipeline._apply_model_request(None)
    assert factory.kinds() == ["yolox", "yolox"]
    assert sink.topics("status")[-1]["calibration"]["detector"] == "yolox"


def test_an_uninstalled_yolov5_is_refused(tmp_path: Path) -> None:
    factory = DetectorFactory()
    pipeline, _camera, _sink, channel = build_with_yolov5(tmp_path, factory, installed=False)
    try:
        assert not pipeline.set_calibration({"detector": "yolov5"})
        assert pipeline.status()["calibration"]["detectors"] == ["yolox"]
        assert pipeline.calibration.detector == "yolox"
    finally:
        channel.close()
        channel.unlink()


def test_the_skeleton_view_keeps_the_choice_for_the_way_back(tmp_path: Path) -> None:
    factory = DetectorFactory()
    pipeline, _camera, _sink, channel = build_with_yolov5(tmp_path, factory)
    try:
        pipeline.start()
        assert pipeline.set_model("movenet")
        pipeline._apply_model_request(None)
        assert pipeline.set_calibration({"detector": "yolov5"})
        pipeline._apply_model_request(None)
        assert factory.kinds() == ["yolox"]  # MoveNet stays loaded

        assert pipeline.set_model("yolox")
        pipeline._apply_model_request(None)
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert factory.kinds() == ["yolox", "yolov5"]


def test_a_stored_yolov5_that_cannot_load_starts_with_yolox(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "calibration.json")
    store.save(
        Calibration(
            zoom=1.0,
            zoom_center=(0.5, 0.5),
            gain=300,
            exposure=100,
            saturation=110,
            detector="yolov5",
        )
    )
    factory = DetectorFactory(fail={"yolov5"})
    pipeline, _camera, _sink, channel = build_with_yolov5(tmp_path, factory, store=store)
    try:
        pipeline.start()
        pipeline._calibration_worker.wait_idle()
        status = pipeline.status()
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert factory.kinds() == ["yolox"]
    assert status["calibration"]["detector"] == "yolox"
    assert store.load()["detector"] == "yolox"


def test_a_yolov5_kind_without_its_model_starts_with_yolox(tmp_path: Path) -> None:
    factory = DetectorFactory()
    pipeline, _camera, _sink, channel = build_with_yolov5(
        tmp_path, factory, installed=False, kind="yolov5"
    )
    try:
        pipeline.start()
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert factory.kinds() == ["yolox"]


def test_yolov5_ignores_the_zoom(tmp_path: Path) -> None:
    class PlainDetector(FakeDetector):
        set_zoom = None  # type: ignore[assignment]  # YOLOv5 has no crop

    built: list[ModelConfig] = []

    def factory(model: ModelConfig) -> FakeDetector:
        built.append(model)
        return PlainDetector([PERSON]) if model.kind == "yolov5" else FakeDetector([PERSON])

    base = config(tmp_path)
    yolov5 = tmp_path / "yolov5_nano.xmodel"
    yolov5.write_bytes(b"x")
    settings = replace(base, model=replace(base.model, yolov5_path=yolov5, kind="yolov5"))
    channel = FrameChannel.create(WIDTH, HEIGHT)
    pipeline = Pipeline(
        settings,
        channel=channel,
        messages=Sink(),  # type: ignore[arg-type]
        detector_factory=factory,
        movenet_factory=lambda settings: FakePoseDetector(),
        camera_factory=lambda settings: FakeCamera(),
    )
    try:
        pipeline.start()
        assert pipeline.set_calibration({"zoom": 1.8})
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert [model.kind for model in built] == ["yolov5"]
    assert pipeline.calibration.zoom == 1.8


# --------------------------------------------------------------------------- #
# Live detection thresholds (calibration.set person/held/object_conf)
# --------------------------------------------------------------------------- #


class ThresholdDetector(FakeDetector):
    """A fake runner of either kind that records the live threshold tables."""

    def __init__(self, kind: str) -> None:
        super().__init__([PERSON])
        self.kind = kind
        self.tables: list[dict[int, float]] = []

    def set_class_thresholds(self, class_thr: Mapping[int, float]) -> None:
        self.tables.append(dict(class_thr))


@pytest.mark.parametrize("kind", ["yolox", "yolov5"])
def test_new_thresholds_reach_the_active_detector_without_a_reload(
    tmp_path: Path, kind: str
) -> None:
    built: list[ThresholdDetector] = []

    def factory(model: ModelConfig) -> ThresholdDetector:
        built.append(ThresholdDetector(model.kind))
        return built[-1]

    commands = CommandChannel(FakeQueue())
    store = CalibrationStore(tmp_path / "calibration.json")
    base = config(tmp_path)
    yolov5 = tmp_path / "yolov5_nano.xmodel"
    yolov5.write_bytes(b"x")
    model = replace(
        base.model,
        kind=kind,
        yolov5_path=yolov5,
        class_conf={"person": 0.40, "bottle": 0.30, "book": 0.35},
        object_conf=0.45,
    )
    camera = FakeCamera()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    pipeline = Pipeline(
        replace(base, model=model),
        channel=channel,
        messages=Sink(),  # type: ignore[arg-type]
        detector_factory=factory,
        movenet_factory=lambda settings: FakePoseDetector(),
        camera_factory=lambda settings: camera,
        commands=commands,
        calibration_store=store,
    )
    try:
        with RunningPipeline(pipeline):
            feed(camera, 2)
            commands.put(
                "calibration.set", {"person_conf": 0.6, "held_conf": 0.2, "object_conf": 0.7}
            )
            wait_until(lambda: bool(built[0].tables))
            pipeline._calibration_worker.wait_idle()
            status = pipeline.status()
    finally:
        channel.close()
        channel.unlink()

    assert [runner.kind for runner in built] == [kind]  # no reload
    table = built[0].tables[-1]
    assert table[0] == 0.6  # person
    assert table[39] == 0.2  # bottle: the loosest held class
    assert table[73] == 0.25  # book: keeps its 0.05 offset
    assert table[62] == 0.7  # tv: every other class
    assert status["calibration"]["person_conf"] == 0.6
    assert store.load()["held_conf"] == 0.2


def test_a_reset_restores_the_yaml_thresholds(tmp_path: Path) -> None:
    detector = ThresholdDetector("yolox")
    pipeline, _camera, _sink, channel = build(tmp_path, detector=detector)
    try:
        pipeline.start()
        assert pipeline.set_calibration({"object_conf": 0.8})
        pipeline.reset_calibration()
    finally:
        pipeline.stop()
        channel.close()
        channel.unlink()

    assert detector.tables[0][62] == 0.8
    assert detector.tables[-1][62] == 0.35  # conf_thr of the test config
    assert pipeline.calibration.object_conf == 0.35


def test_a_replay_directory_starts_the_camera_of_the_app(tmp_path: Path) -> None:
    import cv2

    replay = tmp_path / "replay"
    replay.mkdir()
    assert cv2.imwrite(str(replay / "frame.png"), np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
    settings = config(tmp_path)
    sink = Sink()
    channel = FrameChannel.create(WIDTH, HEIGHT)
    detector = FakeDetector([PERSON])
    pipeline = Pipeline(
        replace(settings, camera=replace(settings.camera, replay_dir=replay)),
        channel=channel,
        messages=sink,  # type: ignore[arg-type]
        detector_factory=lambda model: detector,
        movenet_factory=lambda movenet: FakePoseDetector(),
    )
    try:
        with RunningPipeline(pipeline):
            # No camera_factory: the pipeline builds the source from the config.
            wait_until(lambda: sink.topics("showcase.state"))
            frame = channel.read()
    finally:
        channel.close()
        channel.unlink()

    assert detector.calls.count("submit") >= 1
    assert frame is not None
    assert any(status["camera"] == "ok" for status in sink.topics("status"))


def test_the_yolov5_view_overlaps_the_dpu_without_a_pass_schedule(tmp_path: Path) -> None:
    """The 640x640 detector always sees the whole frame, and still pipelines.

    Its ``submit`` takes the pass the loop would give YOLOX and ignores it, so
    the same loop must keep two jobs in flight: frame N is on the DPU while
    frame N-1 is decoded, tracked and drawn.
    """
    detector = FakeDetector([PERSON])
    pipeline, camera, sink, channel = build(tmp_path, detector=detector, kind="yolov5")
    try:
        with RunningPipeline(pipeline):
            wait_until(lambda: camera.on_frame is not None)
            feed(camera, 5)
            wait_until(lambda: detector.calls.count("wait") >= 2)
    finally:
        channel.close()
        channel.unlink()

    assert detector.calls[:3] == ["submit", "submit", "wait"]
    assert detector.calls.count("submit") >= detector.calls.count("wait") >= 2
    # YOLOv5 has no zoom and no class split: every submit carried no pass.
    assert set(detector.passes) == {None}
