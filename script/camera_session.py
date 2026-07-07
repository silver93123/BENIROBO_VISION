"""
camera_session.py — 앱 전체에서 카메라 핸들을 하나만 유지하는 세션.

[1순위 개선] 카메라 자원 경쟁 제거.

기존 구조:
    - CameraWorker(QThread) 와 PipelineRunner(QThread) 가
      각자 create_camera() 를 호출 → SDK 레벨 충돌 위험.
    - 충돌 방지를 "먼저 해제하세요" 경고 메시지로만 막고 있었음.

개선:
    - CameraSession 이 핸들을 단일 소유.
    - connect() 에서 이미 열려 있으면 RuntimeError 즉시 발생.
    - threading.Lock 으로 멀티스레드 동시 접근 보호.
    - VisionEngine 과 CameraWorker 모두 이 세션을 주입받아 사용.
"""

from __future__ import annotations

import threading
from typing import Optional


class CameraSession:
    """카메라 핸들 단일 보유 클래스.

    MainWindow 가 하나의 인스턴스를 소유하고,
    CameraWorker / VisionEngine 에 주입합니다.

    Example:
        session = CameraSession()
        session.connect(backend_cfg)   # 연결
        frame = session.capture()      # 캡쳐 (어느 스레드에서든 안전)
        session.disconnect()           # 해제
    """

    def __init__(self) -> None:
        self._cam  = None
        self._cfg: Optional[dict] = None
        self._lock = threading.Lock()

    # ── 공개 인터페이스 ──────────────────────────────────────────

    def connect(self, backend_cfg: dict) -> None:
        """카메라를 열고 워밍업합니다.

        Args:
            backend_cfg: config_mapper.map_ui_camera_config_to_backend()
                         반환값.

        Raises:
            RuntimeError: 이미 카메라가 연결되어 있을 때.
            Exception:    SDK 레벨 연결 실패 시 그대로 전파.
        """
        with self._lock:
            if self._cam is not None:
                raise RuntimeError(
                    "이미 카메라가 연결되어 있습니다. "
                    "먼저 disconnect() 를 호출하세요."
                )
            # 지연 임포트 — BACKEND_ROOT sys.path 설정 이후 호출됨
            from src.camera import create_camera  # noqa: PLC0415

            cam = create_camera(backend_cfg)
            cam.open()

            warmup = backend_cfg.get("warmup_frames", 3)
            for _ in range(warmup):
                cam.capture()

            self._cam = cam
            self._cfg = backend_cfg

    def capture(self):
        """현재 연결된 카메라에서 한 프레임을 캡쳐합니다.

        Returns:
            FrameData (src.camera 인터페이스)

        Raises:
            RuntimeError: 카메라가 연결되지 않은 상태.
        """
        with self._lock:
            if self._cam is None:
                raise RuntimeError(
                    "카메라가 연결되지 않았습니다. connect() 를 먼저 호출하세요."
                )
            return self._cam.capture()

    def disconnect(self) -> None:
        """카메라 연결을 해제합니다. 이미 해제된 상태면 무시합니다."""
        with self._lock:
            if self._cam is not None:
                try:
                    self._cam.close()
                except Exception:
                    pass   # 종료 중 예외는 무시
            self._cam = None
            self._cfg = None

    # ── 프로퍼티 ─────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        """현재 카메라가 열려 있는지 여부."""
        with self._lock:
            return self._cam is not None

    @property
    def current_config(self) -> Optional[dict]:
        """현재 연결에 사용된 backend_cfg. 미연결 시 None."""
        with self._lock:
            return self._cfg

    # ── 컨텍스트 매니저 지원 ──────────────────────────────────────

    def __enter__(self) -> "CameraSession":
        return self

    def __exit__(self, *_) -> None:
        self.disconnect()
