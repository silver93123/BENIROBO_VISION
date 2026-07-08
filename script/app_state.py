"""
app_state.py — UI 에서 "적용" 된 설정을 보관하는 상태 컨테이너.

MainWindow 가 소유하고, 파이프라인 시작 시 PipelineConfig 조립에 사용합니다.
"""

from __future__ import annotations

from typing import Optional


class AppState:
    """최근 적용된 카메라 / 검출 / 경로 설정 보관."""

    def __init__(self, backend_root: str = "") -> None:
        self.applied_camera_config:    Optional[dict] = None
        self.applied_detection_config: Optional[dict] = None
        # 경로 설정 — out_dir / log_dir / backend_root
        self.applied_paths: dict = {
            "backend_root": backend_root,
            "out_dir":      "",
            "log_dir":      "",
        }

    def update_camera(self, cfg: dict) -> None:
        self.applied_camera_config = cfg

    def update_detection(self, cfg: dict) -> None:
        self.applied_detection_config = cfg

    def update_paths(self, cfg: dict) -> None:
        """SettingPage.config_applied 수신 시 호출."""
        self.applied_paths.update(cfg.get("paths", {}))