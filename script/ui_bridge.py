"""
ui_bridge.py — UIBridge: config/config.yaml 저장 / 복원.

앱 재시작 시 마지막 적용 설정을 자동으로 불러옵니다.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vision_ui import MainWindow


class UIBridge:
    """config.yaml 영속화 담당."""

    _CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "config.yaml")

    def __init__(self, win: "MainWindow") -> None:
        self.win = win

    def load_config(self) -> dict:
        if not os.path.exists(self._CONFIG_PATH):
            self.win.log.push(f"config.yaml 없음: {self._CONFIG_PATH}", "WARN")
            return {}
        try:
            import yaml
            with open(self._CONFIG_PATH, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            self.win.log.push(f"config 로드 오류: {e}", "ERR")
            return {}

    def save_config(self, config: dict) -> None:
        try:
            import yaml
            os.makedirs(os.path.dirname(self._CONFIG_PATH), exist_ok=True)
            with open(self._CONFIG_PATH, "w", encoding="utf-8") as f:
                yaml.dump(config, f, allow_unicode=True)
            self.win.log.push("설정 저장 완료.", "OK")
        except Exception as e:
            self.win.log.push(f"설정 저장 오류: {e}", "ERR")
