"""
pipeline_runner.py — 하위 호환 래퍼.

내부적으로 TcpServer + VisionEngine + SignalBridge 를 조립합니다.
MainWindow 의 시그널 연결 코드를 한 줄도 바꾸지 않아도 동작합니다.

리팩터링 완료 후에도 이 파일을 얇은 퍼사드(Facade)로 유지하거나,
MainWindow 에서 세 객체를 직접 다루도록 교체할 수 있습니다.
"""

from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal

from camera_session  import CameraSession
from pipeline_config import PipelineConfig
from signal_bridge   import SignalBridge
from tcp_server      import TcpServer
from vision_engine   import VisionEngine


class PipelineRunner(QThread):
    """TcpServer + VisionEngine + SignalBridge 조립 퍼사드.

    Signals (MainWindow 에서 기존 방식대로 연결):
        log_message      (str, str)
        image_ready      (str)
        pointcloud_ready (object)
        frame_started    (int)
        result_ready     (dict)
        client_status    (bool, str)
        error            (str)
        finished_ok      ()
    """

    log_message      = pyqtSignal(str, str)
    image_ready      = pyqtSignal(str)
    pointcloud_ready = pyqtSignal(object)
    frame_started    = pyqtSignal(int)
    result_ready     = pyqtSignal(dict)
    client_status    = pyqtSignal(bool, str)
    error            = pyqtSignal(str)
    finished_ok      = pyqtSignal()

    def __init__(
        self,
        cfg: PipelineConfig,
        cam_session: CameraSession,
    ) -> None:
        super().__init__()
        self._cfg = cfg

        self._engine = VisionEngine(cam_session, cfg)
        self._tcp    = TcpServer(cfg.tcp_host, cfg.tcp_port)
        self._bridge = SignalBridge()

        self._wire()

    # ── 시그널 배선 ───────────────────────────────────────────────

    def _wire(self) -> None:
        # TcpServer → VisionEngine
        self._tcp.request_received.connect(self._engine.request)

        # VisionEngine → SignalBridge
        self._engine.result_ready.connect(self._bridge.on_result)

        # SignalBridge → TcpServer (응답 전송)
        self._bridge.tcp_response.connect(self._tcp.send)

        # 내부 시그널 → PipelineRunner 외부 시그널 (MainWindow 연결용)
        self._bridge.ui_update.connect(self.result_ready)
        self._bridge.image_ready.connect(self.image_ready)
        self._bridge.log_ready.connect(self.log_message)

        self._engine.log_message.connect(self.log_message)
        self._engine.frame_started.connect(self.frame_started)
        self._engine.error.connect(self.error)

        self._tcp.client_status.connect(self.client_status)
        self._tcp.log_message.connect(self.log_message)

        # VisionEngine 에서 pointcloud_ready 추출
        self._engine.result_ready.connect(self._emit_pointcloud)

    def _emit_pointcloud(self, result: dict) -> None:
        pts = result.get("points_mm")
        if pts is not None:
            self.pointcloud_ready.emit(pts)

    # ── QThread.run() ─────────────────────────────────────────────

    def run(self) -> None:
        self._engine.start()
        self._tcp.start()

        # 두 스레드가 모두 종료될 때까지 대기
        self._tcp.wait()
        self._engine.stop()
        self._engine.wait()

        self.finished_ok.emit()

    # ── 외부 인터페이스 ──────────────────────────────────────────

    def stop(self) -> None:
        """MainWindow._on_stop() 에서 호출."""
        self._tcp.stop()
        self._engine.stop()
