"""
pages/setting_page.py — Setting 탭 페이지.

저장 경로 / 로그 파일 경로 / 백엔드 루트를 UI에서 직접 변경할 수 있게 합니다.
변경 후 [적용] 버튼을 누르면 config.yaml에 반영되고
다음 파이프라인 실행부터 즉시 적용됩니다.
"""

from __future__ import annotations

import os
from pathlib import Path

from PyQt6.QtCore    import pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from styles import (
    BORDER_LT, BG_CANVAS, BG_WHITE, BG_HEADER, BG_BTN, BG_HOVER,
    BRAND, DANGER, SUCCESS, TEXT_DIM, TEXT_PRI, TEXT_SEC,
    apply_btn, field_style, group_style, hline,
)


class _PathRow(QWidget):
    """라벨 + 경로 입력란 + 폴더선택 버튼 한 줄."""

    def __init__(self, label: str, placeholder: str = "",
                 dir_only: bool = True) -> None:
        super().__init__()
        self._dir_only = dir_only
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)

        lbl = QLabel(label)
        lbl.setFixedWidth(110)
        lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:11px;")
        h.addWidget(lbl)

        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setStyleSheet(field_style() + f"""
            QLineEdit {{
                background:{BG_WHITE}; color:{TEXT_PRI};
                border:1px solid {BORDER_LT}; border-radius:4px;
                padding:3px 6px; font-size:11px; min-height:24px;
            }}
            QLineEdit:focus {{ border-color:{BRAND}; }}
        """)
        self.edit.setSizePolicy(QSizePolicy.Policy.Expanding,
                                QSizePolicy.Policy.Fixed)
        h.addWidget(self.edit, stretch=1)

        btn = QPushButton("📂")
        btn.setFixedSize(28, 28)
        btn.setToolTip("경로 선택")
        btn.setStyleSheet(f"""
            QPushButton {{
                background:{BG_BTN}; color:{TEXT_PRI};
                border:1px solid {BORDER_LT}; border-radius:4px; font-size:13px;
            }}
            QPushButton:hover {{ background:{BG_HOVER}; border-color:{BRAND}; }}
        """)
        btn.clicked.connect(self._browse)
        h.addWidget(btn)

    def _browse(self) -> None:
        current = self.edit.text().strip() or str(Path.home())
        if self._dir_only:
            path = QFileDialog.getExistingDirectory(
                self, "폴더 선택", current
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "파일 선택", current, "All Files (*)"
            )
        if path:
            self.edit.setText(path)

    def value(self) -> str:
        return self.edit.text().strip()

    def set_value(self, v: str) -> None:
        self.edit.setText(str(v) if v else "")


class SettingPage(QWidget):
    """Setting 탭 — 저장 경로 / 로그 경로 / 백엔드 루트 설정."""

    # 적용 버튼 클릭 시 발행 — MainWindow 에서 수신해 상태 반영
    config_applied = pyqtSignal(dict)

    def __init__(self, backend_root: str = "") -> None:
        super().__init__()
        self.setStyleSheet(f"background:{BG_CANVAS};")

        # ── 스크롤 래퍼 ──────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border:none; background:transparent; }")

        inner = QWidget()
        inner.setStyleSheet(f"background:{BG_CANVAS};")
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(24, 20, 24, 20)
        iv.setSpacing(16)

        # ── [ 백엔드 경로 ] ───────────────────────────────────────
        grp_backend = self._make_group("[ 백엔드 루트 경로 ]")
        gv_b = grp_backend.layout()

        desc_b = QLabel(
            "프로젝트 루트입니다.\n"
            "환경변수 BENIROBO_BACKEND_ROOT 가 없을 때 이 값이 사용됩니다."
        )
        desc_b.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        desc_b.setWordWrap(True)
        gv_b.addWidget(desc_b)

        self._row_backend = _PathRow("백엔드 루트", "/home/silver/binpicking_vision/FINE_RTMDet_v2")
        self._row_backend.set_value(backend_root)
        gv_b.addWidget(self._row_backend)
        iv.addWidget(grp_backend)

        # ── [ 캡처 / 결과 저장 경로 ] ────────────────────────────
        grp_save = self._make_group("[ 캡처 / 결과 저장 경로 ]")
        gv_s = grp_save.layout()

        desc_s = QLabel(
            "파이프라인 실행 중 캡처 이미지, PLY, JSON 결과가 저장되는 루트 폴더입니다.\n"
            "하위에 intensity/, results/, metadata/ 폴더가 자동 생성됩니다."
        )
        desc_s.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        desc_s.setWordWrap(True)
        gv_s.addWidget(desc_s)

        self._row_out = _PathRow("결과 저장 폴더", "예) /home/silver/.../data/captures/live")
        gv_s.addWidget(self._row_out)
        iv.addWidget(grp_save)

        # ── [ 로그 파일 경로 ] ────────────────────────────────────
        grp_log = self._make_group("[ 로그 파일 경로 ]")
        gv_l = grp_log.layout()

        desc_l = QLabel(
            "binpicking.log 파일이 저장될 폴더를 지정합니다.\n"
            "비워두면 결과 저장 폴더와 동일한 위치에 저장됩니다."
        )
        desc_l.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        desc_l.setWordWrap(True)
        gv_l.addWidget(desc_l)

        self._row_log = _PathRow("로그 폴더", "비워두면 결과 저장 폴더와 동일")
        gv_l.addWidget(self._row_log)
        iv.addWidget(grp_log)

        # ── 현재 경로 미리보기 ────────────────────────────────────
        grp_preview = self._make_group("[ 현재 적용 경로 확인 ]")
        gv_p = grp_preview.layout()
        self._preview_lbl = QLabel("경로가 아직 적용되지 않았습니다.")
        self._preview_lbl.setStyleSheet(
            f"color:{TEXT_DIM}; font-size:10px;"
            " font-family:'D2Coding','Consolas','Monospace';"
        )
        self._preview_lbl.setWordWrap(True)
        gv_p.addWidget(self._preview_lbl)
        iv.addWidget(grp_preview)

        iv.addStretch()

        # ── 하단 버튼 바 ─────────────────────────────────────────
        btn_bar = QWidget()
        btn_bar.setStyleSheet(
            f"background:{BG_HEADER}; border-top:1px solid {BORDER_LT};"
        )
        bh = QHBoxLayout(btn_bar)
        bh.setContentsMargins(16, 8, 16, 8)
        bh.setSpacing(8)

        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        bh.addWidget(self._status_lbl)
        bh.addStretch()

        btn_reset = apply_btn("기본값 복원", TEXT_SEC)
        btn_reset.clicked.connect(self._on_reset)
        bh.addWidget(btn_reset)

        self._btn_apply = apply_btn("적용", BRAND)
        self._btn_apply.setFixedWidth(80)
        self._btn_apply.clicked.connect(self._on_apply)
        bh.addWidget(self._btn_apply)

        # ── 레이아웃 조립 ─────────────────────────────────────────
        scroll.setWidget(inner)
        root_v = QVBoxLayout(self)
        root_v.setContentsMargins(0, 0, 0, 0)
        root_v.setSpacing(0)
        root_v.addWidget(scroll, stretch=1)
        root_v.addWidget(hline())
        root_v.addWidget(btn_bar)

    # ── 공개 인터페이스 ──────────────────────────────────────────

    def get_config(self) -> dict:
        """현재 입력값을 dict 로 반환."""
        out_dir = self._row_out.value()
        log_dir = self._row_log.value()
        backend = self._row_backend.value()
        return {
            "paths": {
                "backend_root": backend,
                "out_dir":      out_dir,
                "log_dir":      log_dir or out_dir,  # 비어있으면 out_dir과 동일
            }
        }

    def set_config(self, cfg: dict) -> None:
        """config.yaml 에서 복원한 dict 를 반영."""
        paths = cfg.get("paths", {})
        if paths.get("backend_root"):
            self._row_backend.set_value(paths["backend_root"])
        if paths.get("out_dir"):
            self._row_out.set_value(paths["out_dir"])
        # log_dir 이 out_dir 과 같으면 빈칸으로 표시 (UX 간소화)
        log = paths.get("log_dir", "")
        out = paths.get("out_dir", "")
        self._row_log.set_value("" if log == out else log)
        self._refresh_preview(paths)

    # ── 내부 슬롯 ────────────────────────────────────────────────

    def _on_apply(self) -> None:
        cfg = self.get_config()
        paths = cfg["paths"]

        # 유효성 검사: out_dir 은 필수
        if not paths["out_dir"]:
            self._set_status("결과 저장 폴더를 입력해주세요.", err=True)
            return

        # 폴더 생성 시도
        try:
            Path(paths["out_dir"]).mkdir(parents=True, exist_ok=True)
            Path(paths["log_dir"]).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._set_status(f"폴더 생성 실패: {e}", err=True)
            return

        self._refresh_preview(paths)
        self._set_status("경로 설정이 적용되었습니다.", err=False)
        self.config_applied.emit(cfg)

    def _on_reset(self) -> None:
        """기본값으로 복원."""
        default_backend = "/home/silver/binpicking_vision/FINE_RTMDet_v2"
        self._row_backend.set_value(default_backend)
        self._row_out.set_value(
            str(Path(default_backend) / "data" / "captures" / "live")
        )
        self._row_log.set_value("")
        self._set_status("기본값으로 복원했습니다.", err=False)

    def _refresh_preview(self, paths: dict) -> None:
        out = paths.get("out_dir", "—")
        log = paths.get("log_dir", "—")
        bk  = paths.get("backend_root", "—")
        self._preview_lbl.setText(
            f"백엔드 루트 : {bk}\n"
            f"결과 저장   : {out}\n"
            f"로그 저장   : {log}"
        )

    def _set_status(self, msg: str, err: bool = False) -> None:
        color = DANGER if err else SUCCESS
        self._status_lbl.setText(msg)
        self._status_lbl.setStyleSheet(f"color:{color}; font-size:10px;")

    @staticmethod
    def _make_group(title: str) -> QGroupBox:
        grp = QGroupBox(title)
        grp.setStyleSheet(group_style())
        v = QVBoxLayout(grp)
        v.setContentsMargins(12, 8, 12, 12)
        v.setSpacing(8)
        return grp