"""
pages/detection_page.py — Detection 탭 페이지.

RTMDet 모델 경로, 검출 파라미터, ICP 정합 파라미터, TCP 설정 폼.
"""

from __future__ import annotations

from PyQt6.QtCore    import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from styles import (
    BG_APP, BG_HEADER, BG_WHITE, BRAND, BORDER_LT,
    TEXT_DIM, TEXT_PRI, TEXT_SEC,
    apply_btn, field_style, group_style,
)


class DetectionPage(QWidget):
    """Detection 탭 — RTMDet / ICP / TCP 파라미터 설정 폼."""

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
        lbl = QLabel("Detection  설정 화면")
        lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:600;")
        bh.addWidget(lbl)
        bh.addStretch()
        root.addWidget(bar)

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

        # ── RTMDet 모델 ──────────────────────────────────────────
        grp_model = QGroupBox("RTMDet 모델")
        grp_model.setStyleSheet(gs)
        gml = QFormLayout(grp_model)
        gml.setContentsMargins(16, 16, 16, 12)
        gml.setSpacing(10)
        gml.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._config_edit = QLineEdit()
        self._config_edit.setReadOnly(True)
        self._config_edit.setStyleSheet(fs)
        self._config_edit.setPlaceholderText("선택 안 됨")
        btn_cfg = apply_btn("찾아보기...", TEXT_SEC)
        btn_cfg.setFixedWidth(90)
        btn_cfg.clicked.connect(self._browse_config)
        row_cfg = self._hrow([self._config_edit, btn_cfg], stretch_first=True)
        gml.addRow(self._row_lbl("Config (.py)"), row_cfg)

        self._ckpt_edit = QLineEdit()
        self._ckpt_edit.setReadOnly(True)
        self._ckpt_edit.setStyleSheet(fs)
        self._ckpt_edit.setPlaceholderText("선택 안 됨")
        btn_ckpt = apply_btn("찾아보기...", TEXT_SEC)
        btn_ckpt.setFixedWidth(90)
        btn_ckpt.clicked.connect(self._browse_checkpoint)
        row_ckpt = self._hrow([self._ckpt_edit, btn_ckpt], stretch_first=True)
        gml.addRow(self._row_lbl("Checkpoint (.pth)"), row_ckpt)

        self._device_combo = QComboBox()
        self._device_combo.addItems(["cuda:0", "cpu"])
        self._device_combo.setFixedWidth(160)
        self._device_combo.setStyleSheet(fs)
        gml.addRow(self._row_lbl("Device"), self._device_combo)
        bv.addWidget(grp_model)

        # ── 검출 파라미터 ─────────────────────────────────────────
        grp_det = QGroupBox("검출 파라미터")
        grp_det.setStyleSheet(gs)
        gdl = QFormLayout(grp_det)
        gdl.setContentsMargins(16, 16, 16, 12)
        gdl.setSpacing(10)
        gdl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._score_th = self._dspin(0.0, 1.0, 0.30, step=0.01, dec=2, fs=fs)
        gdl.addRow(self._row_lbl("신뢰도 임계값"), self._score_th)
        gdl.addRow("", self._hint("이 값 미만인 검출은 무시합니다. (0~1)"))

        self._mask_iou_th = self._dspin(0.0, 1.0, 0.60, step=0.01, dec=2, fs=fs)
        gdl.addRow(self._row_lbl("중복제거 IoU"), self._mask_iou_th)
        gdl.addRow("", self._hint(
            "마스크 IoU가 이 값 이상이면 낮은 점수 쪽을 제거합니다."
        ))

        self._min_pts = self._spin(1, 100_000, 100, fs=fs)
        gdl.addRow(self._row_lbl("최소 포인트 수"), self._min_pts)
        gdl.addRow("", self._hint(
            "인스턴스 3D 포인트가 이보다 적으면 ICP를 시도하지 않습니다."
        ))
        bv.addWidget(grp_det)

        # ── ICP 정합 파라미터 ─────────────────────────────────────
        grp_icp = QGroupBox("ICP 정합 파라미터")
        grp_icp.setStyleSheet(gs)
        gil = QFormLayout(grp_icp)
        gil.setContentsMargins(16, 16, 16, 12)
        gil.setSpacing(10)
        gil.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._icp_fit_th = self._dspin(0.0, 1.0, 0.50, step=0.01, dec=2, fs=fs)
        gil.addRow(self._row_lbl("ICP fitness 임계값"), self._icp_fit_th)
        gil.addRow("", self._hint(
            "정합 점수가 이 값 미만이면 픽포인트를 계산하지 않습니다."
        ))

        self._voxel_cad   = self._dspin(0.1, 50.0, 2.0,  step=0.1, dec=1,
                                         suffix="  mm", fs=fs)
        self._voxel_scene = self._dspin(0.1, 50.0, 3.0,  step=0.1, dec=1,
                                         suffix="  mm", fs=fs)
        voxel_row = self._hrow(
            [QLabel("CAD"), self._voxel_cad, QLabel("Scene"), self._voxel_scene]
        )
        for lbl in voxel_row.findChildren(QLabel):
            lbl.setStyleSheet(
                f"color:{TEXT_SEC}; font-size:11px; background:transparent;"
            )
        gil.addRow(self._row_lbl("Voxel 크기"), voxel_row)

        self._outlier_nb  = self._spin(1, 200, 20, fs=fs)
        self._outlier_std = self._dspin(0.1, 10.0, 1.5, step=0.1, dec=1, fs=fs)
        outlier_row = self._hrow(
            [QLabel("이웃 수"), self._outlier_nb,
             QLabel("표준편차 배수"), self._outlier_std]
        )
        for lbl in outlier_row.findChildren(QLabel):
            lbl.setStyleSheet(
                f"color:{TEXT_SEC}; font-size:11px; background:transparent;"
            )
        gil.addRow(self._row_lbl("이상치 제거"), outlier_row)

        self._xyz_max = self._spin(1, 50_000, 2000, suffix="  mm", fs=fs)
        gil.addRow(self._row_lbl("XYZ 최대 범위"), self._xyz_max)
        gil.addRow("", self._hint(
            "정합 결과 위치가 원점에서 이 거리를 넘으면 이상치로 폐기."
        ))

        self._max_workers = self._spin(1, 32, 4, fs=fs)
        gil.addRow(self._row_lbl("ICP 병렬 스레드"), self._max_workers)
        gil.addRow("", self._hint(
            "ThreadPoolExecutor 최대 스레드 수 (ICP 병렬화)."
        ))
        bv.addWidget(grp_icp)

        # ── 저장 옵션 ─────────────────────────────────────────────
        grp_save = QGroupBox("저장 옵션")
        grp_save.setStyleSheet(gs)
        gsl = QFormLayout(grp_save)
        gsl.setContentsMargins(16, 16, 16, 12)
        gsl.setSpacing(10)
        gsl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._save_pcd_chk = QCheckBox("프레임마다 PLY로 저장")
        self._save_pcd_chk.setChecked(True)
        self._save_pcd_chk.setStyleSheet(f"color:{TEXT_PRI}; font-size:11px;")
        gsl.addRow(self._row_lbl("포인트클라우드"), self._save_pcd_chk)
        gsl.addRow("", self._hint(
            "검출 성공 시 *_colored.ply, 실패 시 *_point.ply로 저장됩니다. "
            "끄면 두 경우 모두 저장하지 않습니다."
        ))
        bv.addWidget(grp_save)

        # ── TCP 설정 ──────────────────────────────────────────────
        grp_run = QGroupBox("실행 설정 (TCP)")
        grp_run.setStyleSheet(gs)
        grl = QFormLayout(grp_run)
        grl.setContentsMargins(16, 16, 16, 12)
        grl.setSpacing(10)
        grl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._tcp_host = QLineEdit("0.0.0.0")
        self._tcp_host.setFixedWidth(160)
        self._tcp_host.setStyleSheet(fs)
        self._tcp_port = self._spin(1, 65535, 29999, fs=fs)
        tcp_row = self._hrow(
            [QLabel("Host"), self._tcp_host, QLabel("Port"), self._tcp_port]
        )
        for lbl in tcp_row.findChildren(QLabel):
            lbl.setStyleSheet(
                f"color:{TEXT_SEC}; font-size:11px; background:transparent;"
            )
        grl.addRow(self._row_lbl("TCP 바인드"), tcp_row)
        grl.addRow("", self._hint(
            "로봇(FAIRINO)이 이 주소로 접속해 'C' 명령을 보냅니다."
        ))
        bv.addWidget(grp_run)

        # ── 버튼 ──────────────────────────────────────────────────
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
        root.addWidget(scroll, stretch=1)

    # ── 설정 get / set ────────────────────────────────────────────

    def get_config(self) -> dict:
        return {"detection": {
            "rtmdet_config":          self._config_edit.text(),
            "rtmdet_checkpoint":      self._ckpt_edit.text(),
            "device":                 self._device_combo.currentText(),
            "score_threshold":        self._score_th.value(),
            "mask_iou_threshold":     self._mask_iou_th.value(),
            "min_points_per_instance":self._min_pts.value(),
            "icp_fitness_threshold":  self._icp_fit_th.value(),
            "voxel_size_cad_mm":      self._voxel_cad.value(),
            "voxel_size_scene_mm":    self._voxel_scene.value(),
            "outlier_nb_neighbors":   self._outlier_nb.value(),
            "outlier_std_ratio":      self._outlier_std.value(),
            "xyz_max_mm":             self._xyz_max.value(),
            "max_icp_workers":        self._max_workers.value(),
            "save_pointcloud":        self._save_pcd_chk.isChecked(),
            "tcp_host":               self._tcp_host.text(),
            "tcp_port":               self._tcp_port.value(),
        }}

    def set_config(self, cfg: dict) -> None:
        d = cfg.get("detection", {})
        _s = lambda k, fn: fn(d[k]) if k in d else None
        _s("rtmdet_config",          self._config_edit.setText)
        _s("rtmdet_checkpoint",      self._ckpt_edit.setText)
        _s("device",                 self._device_combo.setCurrentText)
        _s("score_threshold",        self._score_th.setValue)
        _s("mask_iou_threshold",     self._mask_iou_th.setValue)
        _s("min_points_per_instance",self._min_pts.setValue)
        _s("icp_fitness_threshold",  self._icp_fit_th.setValue)
        _s("voxel_size_cad_mm",      self._voxel_cad.setValue)
        _s("voxel_size_scene_mm",    self._voxel_scene.setValue)
        _s("outlier_nb_neighbors",   self._outlier_nb.setValue)
        _s("outlier_std_ratio",      self._outlier_std.setValue)
        _s("xyz_max_mm",             self._xyz_max.setValue)
        _s("max_icp_workers",        self._max_workers.setValue)
        _s("save_pointcloud",        self._save_pcd_chk.setChecked)
        _s("tcp_host",               self._tcp_host.setText)
        _s("tcp_port",               self._tcp_port.setValue)

    # ── 슬롯 ─────────────────────────────────────────────────────

    def _browse_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "RTMDet config 선택", "", "Python (*.py)"
        )
        if path:
            self._config_edit.setText(path)

    def _browse_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "RTMDet checkpoint 선택", "",
            "PyTorch checkpoint (*.pth)"
        )
        if path:
            self._ckpt_edit.setText(path)

    def _on_reset(self) -> None:
        self._config_edit.clear()
        self._ckpt_edit.clear()
        self._device_combo.setCurrentIndex(0)
        self._score_th.setValue(0.30)
        self._mask_iou_th.setValue(0.60)
        self._min_pts.setValue(100)
        self._icp_fit_th.setValue(0.50)
        self._voxel_cad.setValue(2.0)
        self._voxel_scene.setValue(3.0)
        self._outlier_nb.setValue(20)
        self._outlier_std.setValue(1.5)
        self._xyz_max.setValue(2000)
        self._max_workers.setValue(4)
        self._save_pcd_chk.setChecked(True)
        self._tcp_host.setText("0.0.0.0")
        self._tcp_port.setValue(29999)

    def _on_apply(self) -> None:
        self.config_applied.emit(self.get_config())

    # ── 위젯 팩토리 헬퍼 ─────────────────────────────────────────

    @staticmethod
    def _dspin(lo, hi, val, step=0.1, dec=2, suffix="", fs="") -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(dec)
        w.setValue(val)
        w.setFixedWidth(120)
        if suffix:
            w.setSuffix(suffix)
        if fs:
            w.setStyleSheet(fs)
        return w

    @staticmethod
    def _spin(lo, hi, val, suffix="", fs="") -> QSpinBox:
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(val)
        w.setFixedWidth(120)
        if suffix:
            w.setSuffix(suffix)
        if fs:
            w.setStyleSheet(fs)
        return w

    @staticmethod
    def _hrow(widgets, stretch_first=False) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        for i, wg in enumerate(widgets):
            h.addWidget(wg, stretch=1 if (stretch_first and i == 0) else 0)
        h.addStretch()
        return w

    @staticmethod
    def _row_lbl(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color:{TEXT_PRI}; font-size:11px; font-weight:600;")
        l.setFixedWidth(110)
        return l

    @staticmethod
    def _hint(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        l.setWordWrap(True)
        return l