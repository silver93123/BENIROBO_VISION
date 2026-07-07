"""
pages/camera_page.py — Camera 탭 페이지.

포함:
    PointCloudPreview   등각투영 포인트클라우드 미리보기 위젯
    CaptureTestPanel    IR 이미지 + 포인트클라우드 분할 뷰
    CameraPage          카메라 선택 / 파라미터 설정 폼
"""

from __future__ import annotations

import math
import os

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui  import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QScrollArea, QSizePolicy, QSpinBox,
    QSplitter, QVBoxLayout, QWidget,
)

from styles import (
    BG_APP, BG_CANVAS, BG_HEADER, BG_WHITE, BG_HOVER,
    BRAND, BORDER, BORDER_LT, SUCCESS, TEXT_DIM, TEXT_PRI, TEXT_SEC,
    apply_btn, field_style, group_style, vline,
)

# ── 카메라 프리셋 ─────────────────────────────────────────────────
CAMERA_PRESETS: dict[str, dict] = {
    "Orbbec Femto Bolt": {
        "resolutions":   ["640×576", "320×288", "512×512", "1024×1024"],
        "depth_min_mm":  500,
        "depth_max_mm":  5000,
        "exposure_us":   8000,
        "exposure_min":  100,
        "exposure_max":  100_000,
        "driver":        "드라이버: pyorbbecsdk2",
    },
    "LUCID Helios2 (ToF)": {
        "resolutions":   ["640×480", "320×240"],
        "depth_min_mm":  200,
        "depth_max_mm":  6000,
        "exposure_us":   1000,
        "exposure_min":  100,
        "exposure_max":  10_000,
        "driver":        "드라이버: lucid_sdk / arena_api",
    },
    "Intel RealSense D435i": {
        "resolutions":   ["1280×720", "848×480", "640×480", "424×240"],
        "depth_min_mm":  105,
        "depth_max_mm":  10_000,
        "exposure_us":   8500,
        "exposure_min":  1,
        "exposure_max":  200_000,
        "driver":        "드라이버: pyrealsense2",
    },
    "Microsoft Azure Kinect": {
        "resolutions":   ["1280×720 (NFOV)", "320×288 (NFOV Binned)",
                          "1024×1024 (WFOV)", "512×512 (WFOV Binned)"],
        "depth_min_mm":  250,
        "depth_max_mm":  5460,
        "exposure_us":   16_000,
        "exposure_min":  500,
        "exposure_max":  1_000_000,
        "driver":        "드라이버: pyk4a",
    },
    "Custom / Other": {
        "resolutions":   ["1280×720", "640×480"],
        "depth_min_mm":  100,
        "depth_max_mm":  10_000,
        "exposure_us":   10_000,
        "exposure_min":  1,
        "exposure_max":  1_000_000,
        "driver":        "드라이버: camera_driver.py 직접 구현",
    },
}


def _project_pts(verts, rx, ry, scale, cx, cy):
    """간단한 등각투영 (PointCloudPreview 전용)."""
    cxr, sxr = math.cos(rx), math.sin(rx)
    cyr, syr = math.cos(ry), math.sin(ry)
    pts = []
    for x, y, z in verts:
        x2 =  x * cyr + z * syr
        z2 = -x * syr + z * cyr
        y3 =  y * cxr - z2 * sxr
        z3 =  y * sxr + z2 * cxr
        pts.append((cx + x2 * scale, cy - y3 * scale, z3))
    return pts


# ══════════════════════════════════════════════════════════════════
# PointCloudPreview
# ══════════════════════════════════════════════════════════════════

class PointCloudPreview(QWidget):
    """캡쳐 포인트클라우드(mm) 를 등각투영 산점도로 미리보기."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(280, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:{BG_CANVAS}; border:1px solid {BORDER_LT};")
        self._pts = None
        self._rx  = math.radians(-25)
        self._ry  = math.radians(35)

    def set_points(self, pts_mm) -> None:
        if pts_mm is not None and len(pts_mm) > 4000:
            idx = np.random.choice(len(pts_mm), 4000, replace=False)
            pts_mm = np.asarray(pts_mm)[idx]
        self._pts = pts_mm
        self.update()

    def clear(self) -> None:
        self._pts = None
        self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(BG_CANVAS))

        if self._pts is None or len(self._pts) == 0:
            p.setPen(QColor(TEXT_DIM))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "포인트 클라우드 없음")
            return

        W, H   = self.width(), self.height()
        pts     = np.asarray(self._pts, dtype=float)
        center  = pts.mean(axis=0)
        centered = pts - center
        radii   = np.linalg.norm(centered, axis=1)
        scale_n = float(radii.max()) if radii.max() > 0 else 1.0
        norm    = centered / scale_n
        scale   = min(W, H) * 0.42

        proj  = _project_pts(norm.tolist(), self._rx, self._ry, scale, W / 2, H / 2)
        zs    = [z for _, _, z in proj]
        zmin, zmax = min(zs), max(zs)
        zrange = (zmax - zmin) or 1.0

        p.setPen(Qt.PenStyle.NoPen)
        for sx, sy, sz in proj:
            t   = (sz - zmin) / zrange
            col = QColor(int(40 + t * 30), int(110 + t * 110), int(170 + t * 70))
            p.setBrush(col)
            p.drawEllipse(int(sx) - 1, int(sy) - 1, 2, 2)


# ══════════════════════════════════════════════════════════════════
# CaptureTestPanel
# ══════════════════════════════════════════════════════════════════

class CaptureTestPanel(QWidget):
    """IR 이미지 + 포인트클라우드 분할 뷰 (Camera 탭 내부)."""

    capture_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet(f"background:{BG_CANVAS};")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # 상단 바
        bar = QWidget()
        bar.setFixedHeight(32)
        bar.setStyleSheet(f"background:{BG_HEADER}; border-bottom:1px solid {BORDER_LT};")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(8, 0, 8, 0)
        bh.setSpacing(8)
        lbl = QLabel("캡쳐 테스트")
        lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:600;")
        bh.addWidget(lbl)
        bh.addWidget(vline())

        self.btn_capture = apply_btn("캡쳐 (IR + PCD)", BRAND)
        self.btn_capture.setFixedHeight(24)
        self.btn_capture.setEnabled(False)
        self.btn_capture.clicked.connect(self.capture_requested.emit)
        bh.addWidget(self.btn_capture)

        self._conn_lbl = QLabel("● 카메라 미연결")
        self._conn_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px; font-weight:600;")
        bh.addWidget(self._conn_lbl)
        bh.addStretch()

        self._stats_lbl = QLabel("—")
        self._stats_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        bh.addWidget(self._stats_lbl)
        v.addWidget(bar)

        # 분할 뷰
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet(f"QSplitter::handle {{ background:{BORDER_LT}; }}")

        left_w = QWidget()
        left_w.setStyleSheet(f"background:{BG_CANVAS};")
        lv = QVBoxLayout(left_w)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        left_hdr = QLabel("IR / Intensity")
        left_hdr.setStyleSheet(
            f"background:{BG_HEADER}; color:{TEXT_SEC};"
            f" font-size:10px; font-weight:700; padding:4px 8px;"
            f" border-bottom:1px solid {BORDER_LT};"
        )
        self._ir_lbl = QLabel("IR 이미지 없음\n(카메라 연결 후 캡쳐)")
        self._ir_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ir_lbl.setStyleSheet(
            f"background:{BG_CANVAS}; color:{TEXT_DIM}; font-size:13px;"
        )
        self._ir_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        lv.addWidget(left_hdr)
        lv.addWidget(self._ir_lbl, stretch=1)

        right_w = QWidget()
        right_w.setStyleSheet(f"background:{BG_CANVAS};")
        rv = QVBoxLayout(right_w)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        right_hdr = QLabel("포인트 클라우드")
        right_hdr.setStyleSheet(
            f"background:{BG_HEADER}; color:{TEXT_SEC};"
            f" font-size:10px; font-weight:700; padding:4px 8px;"
            f" border-bottom:1px solid {BORDER_LT};"
        )
        self.pc_view = PointCloudPreview()
        rv.addWidget(right_hdr)
        rv.addWidget(self.pc_view, stretch=1)

        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setSizes([1, 1])
        v.addWidget(splitter, stretch=1)

    # ── 공개 인터페이스 ──────────────────────────────────────────

    def set_connection_state(self, connected: bool) -> None:
        if connected:
            self._conn_lbl.setText("● 카메라 연결됨")
            self._conn_lbl.setStyleSheet(
                f"color:{SUCCESS}; font-size:10px; font-weight:600;"
            )
        else:
            self._conn_lbl.setText("● 카메라 미연결")
            self._conn_lbl.setStyleSheet(
                f"color:{TEXT_DIM}; font-size:10px; font-weight:600;"
            )
        self.btn_capture.setEnabled(connected)

    def show_ir_image(self, path: str) -> None:
        if not path or not os.path.exists(path):
            return
        pix = QPixmap(path)
        if pix.isNull():
            return
        self._ir_lbl.setPixmap(
            pix.scaled(
                self._ir_lbl.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def show_pointcloud(self, points_mm) -> None:
        self.pc_view.set_points(points_mm)

    def show_capture_stats(self, data: dict) -> None:
        pct = 100.0 * data["valid"] / data["total"] if data["total"] else 0.0
        self._stats_lbl.setText(
            f"{data['width']}×{data['height']}   "
            f"유효 {data['valid']}/{data['total']} ({pct:.1f}%)   "
            f"Z {data['z_min']:.0f}~{data['z_max']:.0f}mm"
        )
        self._stats_lbl.setStyleSheet(
            f"color:{SUCCESS}; font-size:10px; font-weight:600;"
        )


# ══════════════════════════════════════════════════════════════════
# CameraPage
# ══════════════════════════════════════════════════════════════════

class CameraPage(QWidget):
    """Camera 탭 — 카메라 선택 / 파라미터 설정 폼 + 캡쳐 테스트 전환."""

    config_applied = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet(f"background:{BG_WHITE};")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 상단 바
        bar = QWidget()
        bar.setFixedHeight(32)
        bar.setStyleSheet(f"background:{BG_HEADER}; border-bottom:1px solid {BORDER_LT};")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(10, 0, 10, 0)
        lbl = QLabel("Camera  설정 화면")
        lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:600;")
        bh.addWidget(lbl)
        bh.addStretch()
        self._btn_back = apply_btn("⚙ 설정으로", TEXT_SEC)
        self._btn_back.setFixedHeight(22)
        self._btn_back.clicked.connect(self.show_settings_view)
        self._btn_back.setVisible(False)
        bh.addWidget(self._btn_back)
        root.addWidget(bar)

        # 스택: 0=설정 폼, 1=캡쳐 테스트
        self._stack = QStackedWidget() if False else __import__(
            "PyQt6.QtWidgets", fromlist=["QStackedWidget"]
        ).QStackedWidget()
        root.addWidget(self._stack, stretch=1)

        # 설정 폼
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ border:none; background:{BG_WHITE}; }}"
            f"QScrollBar:vertical {{ background:{BG_APP}; width:6px; border:none; }}"
            f"QScrollBar::handle:vertical {{ background:{BORDER_LT}; border-radius:3px; }}"
        )
        body = QWidget()
        body.setStyleSheet(field_style() + group_style() + f"background:{BG_WHITE};")
        bv = QVBoxLayout(body)
        bv.setContentsMargins(32, 24, 32, 32)
        bv.setSpacing(20)
        fs = field_style()
        gs = group_style()

        # 카메라 선택 그룹
        grp_cam = QGroupBox("카메라 선택")
        grp_cam.setStyleSheet(gs)
        gcl = QFormLayout(grp_cam)
        gcl.setContentsMargins(16, 16, 16, 12)
        gcl.setSpacing(10)
        gcl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._cam_combo = QComboBox()
        self._cam_combo.addItems(list(CAMERA_PRESETS.keys()))
        self._cam_combo.setFixedWidth(260)
        self._cam_combo.setStyleSheet(fs)
        self._cam_combo.currentTextChanged.connect(self._on_cam_changed)

        self._driver_lbl = QLabel()
        self._driver_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        gcl.addRow(self._row_lbl("카메라 모델"), self._cam_combo)
        gcl.addRow("", self._driver_lbl)
        bv.addWidget(grp_cam)

        # 해상도 그룹
        grp_res = QGroupBox("해상도")
        grp_res.setStyleSheet(gs)
        grl = QFormLayout(grp_res)
        grl.setContentsMargins(16, 16, 16, 12)
        grl.setSpacing(10)
        grl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._res_combo = QComboBox()
        self._res_combo.setFixedWidth(220)
        self._res_combo.setStyleSheet(fs)
        grl.addRow(self._row_lbl("해상도"), self._res_combo)
        bv.addWidget(grp_res)

        # 깊이 범위 그룹
        grp_depth = QGroupBox("깊이 탐지 범위")
        grp_depth.setStyleSheet(gs)
        gdl = QFormLayout(grp_depth)
        gdl.setContentsMargins(16, 16, 16, 12)
        gdl.setSpacing(10)
        gdl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._depth_min = QSpinBox()
        self._depth_min.setRange(1, 50000)
        self._depth_min.setSuffix("  mm")
        self._depth_min.setFixedWidth(140)
        self._depth_min.setStyleSheet(fs)
        self._depth_max = QSpinBox()
        self._depth_max.setRange(1, 50000)
        self._depth_max.setSuffix("  mm")
        self._depth_max.setFixedWidth(140)
        self._depth_max.setStyleSheet(fs)
        depth_row = QWidget()
        depth_row.setStyleSheet("background:transparent;")
        drh = QHBoxLayout(depth_row)
        drh.setContentsMargins(0, 0, 0, 0)
        drh.setSpacing(10)
        for w in [QLabel("최솟값"), self._depth_min, QLabel("—"),
                  QLabel("최댓값"), self._depth_max]:
            drh.addWidget(w)
        drh.addStretch()
        for lbl in depth_row.findChildren(QLabel):
            lbl.setStyleSheet(
                f"color:{TEXT_SEC}; font-size:11px; background:transparent;"
            )
        gdl.addRow(self._row_lbl("탐지 범위"), depth_row)
        gdl.addRow("", self._hint("카메라 사양 내에서 설정하세요."))
        bv.addWidget(grp_depth)

        # 노출 시간 그룹
        grp_exp = QGroupBox("노출 시간")
        grp_exp.setStyleSheet(gs)
        gel = QFormLayout(grp_exp)
        gel.setContentsMargins(16, 16, 16, 12)
        gel.setSpacing(10)
        gel.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._exposure = QSpinBox()
        self._exposure.setRange(1, 1_000_000)
        self._exposure.setSuffix("  μs")
        self._exposure.setFixedWidth(160)
        self._exposure.setStyleSheet(fs)
        exp_row = QWidget()
        exp_row.setStyleSheet("background:transparent;")
        erh = QHBoxLayout(exp_row)
        erh.setContentsMargins(0, 0, 0, 0)
        erh.setSpacing(10)
        erh.addWidget(self._exposure)
        erh.addStretch()
        gel.addRow(self._row_lbl("노출 시간"), exp_row)
        gel.addRow("", self._hint("값이 클수록 밝아지나 모션 블러가 증가합니다."))
        bv.addWidget(grp_exp)

        # 적용 버튼
        btn_row = QWidget()
        btn_row.setStyleSheet("background:transparent;")
        brh = QHBoxLayout(btn_row)
        brh.setContentsMargins(0, 0, 0, 0)
        brh.setSpacing(10)
        brh.addStretch()
        btn_reset = apply_btn("초기값 복원", TEXT_SEC)
        btn_apply = apply_btn("적용", BRAND)
        btn_reset.clicked.connect(self._on_reset)
        btn_apply.clicked.connect(self._on_apply)
        brh.addWidget(btn_reset)
        brh.addWidget(btn_apply)
        bv.addWidget(btn_row)
        bv.addStretch()

        scroll.setWidget(body)
        self._stack.addWidget(scroll)

        # 캡쳐 테스트 패널
        self.capture_panel = CaptureTestPanel()
        self._stack.addWidget(self.capture_panel)

        self._on_cam_changed(self._cam_combo.currentText())

    # ── 뷰 전환 ──────────────────────────────────────────────────

    def show_capture_view(self) -> None:
        self._stack.setCurrentIndex(1)
        self._btn_back.setVisible(True)

    def show_settings_view(self) -> None:
        self._stack.setCurrentIndex(0)
        self._btn_back.setVisible(False)

    # ── 설정 get / set ────────────────────────────────────────────

    def get_config(self) -> dict:
        return {"camera": {
            "model":        self._cam_combo.currentText(),
            "resolution":   self._res_combo.currentText(),
            "depth_min_mm": self._depth_min.value(),
            "depth_max_mm": self._depth_max.value(),
            "exposure_us":  self._exposure.value(),
        }}

    def set_config(self, cfg: dict) -> None:
        cam = cfg.get("camera", {})
        if cam.get("model") in CAMERA_PRESETS:
            self._cam_combo.setCurrentText(cam["model"])
        if "resolution" in cam:
            idx = self._res_combo.findText(cam["resolution"])
            if idx >= 0:
                self._res_combo.setCurrentIndex(idx)
        if "depth_min_mm" in cam:
            self._depth_min.setValue(cam["depth_min_mm"])
        if "depth_max_mm" in cam:
            self._depth_max.setValue(cam["depth_max_mm"])
        if "exposure_us" in cam:
            self._exposure.setValue(cam["exposure_us"])

    # ── 슬롯 ─────────────────────────────────────────────────────

    def _on_cam_changed(self, name: str) -> None:
        p = CAMERA_PRESETS.get(name, {})
        self._res_combo.clear()
        self._res_combo.addItems(p.get("resolutions", []))
        self._depth_min.setValue(p.get("depth_min_mm", 100))
        self._depth_max.setValue(p.get("depth_max_mm", 5000))
        self._exposure.setRange(p.get("exposure_min", 1), p.get("exposure_max", 1_000_000))
        self._exposure.setValue(p.get("exposure_us", 10_000))
        self._driver_lbl.setText(p.get("driver", ""))

    def _on_reset(self) -> None:
        self._on_cam_changed(self._cam_combo.currentText())

    def _on_apply(self) -> None:
        self.config_applied.emit(self.get_config())

    # ── 헬퍼 ─────────────────────────────────────────────────────

    @staticmethod
    def _row_lbl(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color:{TEXT_PRI}; font-size:11px; font-weight:600;")
        l.setFixedWidth(90)
        return l

    @staticmethod
    def _hint(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        l.setWordWrap(True)
        return l


# ── 지연 임포트 방지용 재노출 ─────────────────────────────────────
from PyQt6.QtWidgets import QStackedWidget  # noqa: E402, F401
CameraPage.__init__.__doc__  # suppress linter
