"""
vision_ui.py — BENIROBO Entry Point.

MainWindow 조립 + main() 만 담당합니다.
비즈니스 로직, 스타일, 페이지 위젯은 각 모듈에 위임합니다.

실행:
    conda activate femto
    python vision_ui.py

환경 변수:
    BENIROBO_BACKEND_ROOT  FINE_RTMDet_v2 프로젝트 루트 경로
                           (미설정 시 /home/silver/binpicking_vision/FINE_RTMDet_v2)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# ── FINE_RTMDet_v2 백엔드 경로 sys.path 등록 ─────────────────────
BACKEND_ROOT = os.environ.get(
    "BENIROBO_BACKEND_ROOT",
    "/home/silver/binpicking_vision/FINE_RTMDet_v2",
)
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from PyQt6.QtCore    import Qt, QUrl
from PyQt6.QtGui     import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QStackedWidget, QStatusBar,
    QTextEdit, QVBoxLayout, QWidget,
)

# ── 내부 모듈 ────────────────────────────────────────────────────
from styles          import (
    BG_APP, BG_BTN, BG_HEADER, BG_HOVER, BG_LOG, BG_TAB, BG_WHITE,
    BRAND, BORDER, BORDER_LT, DANGER, SUCCESS, TEXT_DIM, TEXT_LOG,
    TEXT_PRI, TEXT_SEC, WARN,
    apply_btn, hline, tab_btn_style, vline,
)
from pages           import RunPage, CameraPage, DetectionPage, PickPointPage, SettingPage
from app_state       import AppState
from ui_bridge       import UIBridge
from camera_session  import CameraSession
from config_mapper   import map_ui_camera_config_to_backend
from pipeline_config import PipelineConfig
from pipeline_runner import PipelineRunner

# CameraWorker — Camera 탭 전용 캡쳐 테스트용
# (PipelineRunner 와 같은 CameraSession 을 공유하므로 자원 충돌 없음)
from PyQt6.QtCore import QThread, pyqtSignal
import queue as _queue


class _CameraWorker(QThread):
    """Camera 탭 캡쳐 테스트 전용 워커 (CameraSession 주입)."""

    connected    = pyqtSignal(bool, str)
    disconnected = pyqtSignal()
    frame_ready  = pyqtSignal(dict)
    error        = pyqtSignal(str)
    log_message  = pyqtSignal(str, str)

    def __init__(self, session: CameraSession) -> None:
        super().__init__()
        self._session = session
        self._q       = _queue.Queue()
        self._alive   = True

    def request_connect(self, backend_cfg: dict) -> None:
        self._q.put(("connect", backend_cfg))

    def request_capture(self, out_dir: str) -> None:
        self._q.put(("capture", out_dir))

    def request_disconnect(self) -> None:
        self._q.put(("disconnect", None))

    def stop(self) -> None:
        self._alive = False
        self._q.put(("quit", None))

    @property
    def is_connected(self) -> bool:
        return self._session.is_connected

    def run(self) -> None:
        while self._alive:
            try:
                cmd, payload = self._q.get(timeout=0.2)
            except _queue.Empty:
                continue
            if cmd == "quit":
                break
            elif cmd == "connect":
                self._do_connect(payload)
            elif cmd == "capture":
                self._do_capture(payload)
            elif cmd == "disconnect":
                self._do_disconnect()
        self._do_disconnect()

    def _do_connect(self, backend_cfg: dict) -> None:
        try:
            self._session.connect(backend_cfg)
            self.connected.emit(True, f"{backend_cfg.get('type')} 연결 완료")
        except RuntimeError as e:
            # 이미 연결된 경우 (파이프라인이 먼저 열었을 때)
            self.connected.emit(True, str(e))
        except Exception as e:
            self.connected.emit(False, f"{type(e).__name__}: {e}")

    def _do_capture(self, out_dir: str) -> None:
        try:
            import open3d as o3d, cv2, numpy as np
            frame = self._session.capture()
            valid = int(frame.valid_mask.sum())
            total = frame.height * frame.width
            pts   = frame.points
            if pts.size > 0:
                z_min = float(pts[:, 2].min())
                z_max = float(pts[:, 2].max())
                z_med = float(np.median(pts[:, 2]))
            else:
                z_min = z_max = z_med = float("nan")

            os.makedirs(out_dir, exist_ok=True)
            png_path = os.path.join(out_dir, "camera_test_intensity.png")
            ply_path = os.path.join(out_dir, "camera_test_pointcloud.ply")
            cv2.imwrite(png_path, frame.intensity)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(frame.points / 1000.0)
            o3d.io.write_point_cloud(ply_path, pcd, write_ascii=False)

            preview = pts
            if len(preview) > 4000:
                import numpy as np2
                idx     = np2.random.choice(len(preview), 4000, replace=False)
                preview = preview[idx]

            self.frame_ready.emit({
                "width": frame.width, "height": frame.height,
                "valid": valid, "total": total,
                "z_min": z_min, "z_max": z_max, "z_med": z_med,
                "png": png_path, "ply": ply_path,
                "points_mm": preview,
            })
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")

    def _do_disconnect(self) -> None:
        if self._session.is_connected:
            self._session.disconnect()
            self.disconnected.emit()


# ══════════════════════════════════════════════════════════════════
# 탭 메타데이터
# ══════════════════════════════════════════════════════════════════
TAB_NAMES  = ["Run", "Detection", "Camera", "Calibration",
               "Pick Point", "I/O", "Setting"]
SIDE_MENUS = [
    [("파이프라인 시작",), ("일시정지",), ("중지",)],
    [("RTMDet 설정",), ("신뢰도 임계값",), ("클래스 선택",)],
    [("카메라 연결",), ("카메라 연결 해제",), ("캡쳐 테스트",)],
    [("Hand-Eye 방식",), ("내부 파라미터",), ("외부 파라미터",), ("결과 저장/로드",)],
    [("그립 포인트 지정",), ("오프셋 설정",), ("후보 랭킹",), ("JSON 저장/로드",)],
    [("포트 설정",), ("TCP 주소",), ("메세지 포맷",)],
    [("언어",), ("저장 경로",), ("로그 레벨",)],
]


# ══════════════════════════════════════════════════════════════════
# TitleBar
# ══════════════════════════════════════════════════════════════════

class TitleBar(QWidget):
    open_results_requested = pyqtSignal()
    open_log_requested     = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(48)
        # self.setStyleSheet(f"background:{BG_WHITE};")
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 0, 16, 0)
        h.setSpacing(0)

        logo = QLabel("BENIROBO")
        logo.setStyleSheet(
            f"color:{BRAND}; font-size:22px; font-weight:800; letter-spacing:1px;"
        )
        h.addWidget(logo)
        h.addStretch()

        status_w = QWidget()
        # status_w.setStyleSheet(f"background:{BG_WHITE};")
        sv = QVBoxLayout(status_w)
        sv.setContentsMargins(10, 0, 10, 0)
        sv.setSpacing(4)

        btn_row = QWidget()
        # btn_row.setStyleSheet(f"background:{BG_WHITE};")
        brh = QHBoxLayout(btn_row)
        brh.setContentsMargins(0, 0, 0, 0)
        brh.setSpacing(3)
        btn_res = apply_btn("결과 폴더", TEXT_SEC)
        btn_res.setFixedHeight(20)
        btn_log = apply_btn("로그 파일", TEXT_SEC)
        btn_log.setFixedHeight(20)
        btn_res.clicked.connect(self.open_results_requested.emit)
        btn_log.clicked.connect(self.open_log_requested.emit)
        brh.addStretch()
        brh.addWidget(btn_res)
        brh.addWidget(btn_log)
        sv.addWidget(btn_row)

        # ind_h = QHBoxLayout()
        # ind_h.setContentsMargins(0, 0, 0, 0)
        # ind_h.setSpacing(1)
        # self._ind: dict[str, QLabel] = {}
        # for key, color in [("CAM", BRAND), ("IP", SUCCESS),
        #                     ("RUNNING", TEXT_DIM), ("⚠", WARN)]:
        #     lbl = QLabel(f"● {key}")
        #     lbl.setStyleSheet(f"color:{color}; font-size:10px; font-weight:600;")
        #     self._ind[key] = lbl
        #     ind_h.addWidget(lbl)

        ind_h = QHBoxLayout()
        ind_h.setContentsMargins(0, 0, 0, 0)
        ind_h.setSpacing(6) 
        ind_h.addStretch()
        self._ind: dict[str, QLabel] = {}

        for key, color in [("CAM", BRAND), ("IP", SUCCESS),
                            ("RUNNING", TEXT_DIM), ("⚠", WARN)]:
            lbl = QLabel(f"● {key}") # 기호와 글자 사이 공백을 두고 싶다면 "● " 유지
            lbl.setStyleSheet(f"color:{color}; font-size:10px; font-weight:600;")
            self._ind[key] = lbl
            ind_h.addWidget(lbl)
        
        inner = QWidget()
        # inner.setStyleSheet(f"background:{BG_WHITE};")
        inner.setLayout(ind_h)
        sv.addWidget(inner)
        h.addWidget(status_w)

    def set_indicator(self, key: str, active: bool) -> None:
        colors = {
            "CAM":     (BRAND,   TEXT_DIM),
            "IP":      (SUCCESS, TEXT_DIM),
            "RUNNING": (DANGER,  TEXT_DIM),
            "⚠":       (WARN,    TEXT_DIM),
        }
        on_col, off_col = colors.get(key, (SUCCESS, TEXT_DIM))
        if key in self._ind:
            col = on_col if active else off_col
            self._ind[key].setStyleSheet(
                f"color:{col}; font-size:10px; font-weight:600;"
            )


# ══════════════════════════════════════════════════════════════════
# SubToolBar
# ══════════════════════════════════════════════════════════════════

class SubToolBar(QWidget):
    tab_changed = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(38)
        self.setStyleSheet(f"background:{BG_HEADER};")
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        left_w = QWidget()
        left_w.setFixedWidth(168)
        left_w.setStyleSheet(
            f"background:{BG_HEADER}; border-right:1px solid {BORDER};"
        )
        lh = QHBoxLayout(left_w)
        lh.setContentsMargins(6, 4, 6, 4)
        lh.setSpacing(4)
        for icon, tip in [("💾", "저장"), ("📂", "불러오기"),
                           ("◀", "뒤로"), ("▶", "앞으로")]:
            lh.addWidget(self._icon_btn(icon, tip))
        h.addWidget(left_w)

        right_w = QWidget()
        right_w.setStyleSheet(f"background:{BG_HEADER};")
        rh = QHBoxLayout(right_w)
        rh.setContentsMargins(8, 4, 8, 0)
        rh.setSpacing(2)
        self.tab_btns: list[QPushButton] = []
        for i, name in enumerate(TAB_NAMES):
            b = QPushButton(name)
            b.setFixedHeight(30)
            b.setMinimumWidth(80)
            b.setStyleSheet(tab_btn_style(i == 0))
            b.clicked.connect(lambda _, idx=i: self._select(idx))
            self.tab_btns.append(b)
            rh.addWidget(b)
        rh.addStretch()
        h.addWidget(right_w, stretch=1)

    @staticmethod
    def _icon_btn(icon: str, tip: str) -> QPushButton:
        b = QPushButton(icon)
        b.setFixedSize(28, 28)
        b.setToolTip(tip)
        b.setStyleSheet(f"""
            QPushButton {{
                background:{BG_BTN}; color:{TEXT_PRI};
                border:1px solid {BORDER_LT}; border-radius:4px; font-size:12px;
            }}
            QPushButton:hover {{ background:{BG_HOVER}; border-color:{BRAND}; }}
            QPushButton:pressed {{ background:{BRAND}20; }}
        """)
        return b

    def _select(self, idx: int) -> None:
        for i, b in enumerate(self.tab_btns):
            b.setStyleSheet(tab_btn_style(i == idx))
        self.tab_changed.emit(idx)


# ══════════════════════════════════════════════════════════════════
# SidePanel
# ══════════════════════════════════════════════════════════════════

class SidePanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(168)
        self.setStyleSheet(f"background:{BG_APP};")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        self._title = QLabel("Run")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setFixedHeight(36)
        self._title.setStyleSheet(
            f"color:{BRAND}; font-size:12px; font-weight:700;"
            f" background:{BG_HEADER}; border-bottom:1px solid {BORDER};"
        )
        v.addWidget(self._title)

        self._stack = QStackedWidget()
        self._stack.setStyleSheet("background:transparent;")

        # 카메라 관련 버튼 레퍼런스 (MainWindow 에서 연결)
        self.cam_connect_btn:    QPushButton | None = None
        self.cam_disconnect_btn: QPushButton | None = None
        self.capture_test_btn:   QPushButton | None = None

        for items in SIDE_MENUS:
            page = QWidget()
            page.setStyleSheet("background:transparent;")
            pv = QVBoxLayout(page)
            pv.setContentsMargins(0, 4, 0, 4)
            pv.setSpacing(0)
            for (item,) in items:
                btn = self._make_side_btn(item)
                pv.addWidget(btn)
                if item == "카메라 연결":
                    self.cam_connect_btn = btn
                elif item == "카메라 연결 해제":
                    self.cam_disconnect_btn = btn
                    btn.setEnabled(False)
                elif item == "캡쳐 테스트":
                    self.capture_test_btn = btn
            pv.addStretch()
            self._stack.addWidget(page)
        v.addWidget(self._stack)

    @staticmethod
    def _make_side_btn(item: str) -> QPushButton:
        btn = QPushButton(item)
        btn.setFixedHeight(30)
        accent = (SUCCESS if item == "카메라 연결"
                  else DANGER if item == "카메라 연결 해제"
                  else None)
        if accent:
            btn.setStyleSheet(f"""
                QPushButton {{
                    text-align:left; padding-left:14px;
                    background:transparent; color:{accent}; font-weight:600;
                    border:none; border-bottom:1px solid {BORDER_LT}; font-size:10px;
                }}
                QPushButton:hover {{ background:{accent}18; }}
                QPushButton:disabled {{ color:{TEXT_DIM}; font-weight:400; }}
            """)
        else:
            btn.setStyleSheet(f"""
                QPushButton {{
                    text-align:left; padding-left:14px;
                    background:transparent; color:{TEXT_SEC};
                    border:none; border-bottom:1px solid {BORDER_LT}; font-size:10px;
                }}
                QPushButton:hover {{ background:{BG_HOVER}; color:{BRAND}; }}
            """)
        return btn

    def switch_tab(self, idx: int) -> None:
        self._title.setText(TAB_NAMES[idx])
        self._stack.setCurrentIndex(idx)


# ══════════════════════════════════════════════════════════════════
# CenterStack
# ══════════════════════════════════════════════════════════════════

class CenterStack(QStackedWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.run_page       = RunPage()
        self.detection_page = DetectionPage()
        self.cam_page       = CameraPage()
        self.pick_page      = PickPointPage()
        self.setting_page   = SettingPage()

        self.addWidget(self.run_page)        # 0: Run
        self.addWidget(self.detection_page)  # 1: Detection
        self.addWidget(self.cam_page)        # 2: Camera
        self.addWidget(self._placeholder("Calibration  설정 화면"))   # 3
        self.addWidget(self.pick_page)       # 4: Pick Point
        self.addWidget(self._placeholder("I/O  설정 화면"))           # 5
        self.addWidget(self.setting_page)    # 6: Setting

    def switch_tab(self, idx: int) -> None:
        self.setCurrentIndex(idx)

    @staticmethod
    def _placeholder(label: str) -> QWidget:
        page = QWidget()
        page.setStyleSheet(f"background:{BG_WHITE};")
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        body = QLabel(label)
        body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body.setStyleSheet(f"color:{TEXT_DIM}; font-size:16px; background:{BG_WHITE};")
        v.addWidget(body, stretch=1)
        return page


# ══════════════════════════════════════════════════════════════════
# LogPanel
# ══════════════════════════════════════════════════════════════════

class LogPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(150)
        self.setStyleSheet(f"background:{BG_LOG};")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        hdr = QWidget()
        hdr.setFixedHeight(26)
        hdr.setStyleSheet(
            f"background:{BG_HEADER}; border-bottom:1px solid {BORDER_LT};"
        )
        hh = QHBoxLayout(hdr)
        hh.setContentsMargins(10, 0, 10, 0)
        lbl = QLabel("로그 출력화면")
        lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:700;")
        hh.addWidget(lbl)
        hh.addStretch()
        clr = QPushButton("초기화")
        clr.setFixedSize(48, 18)
        clr.setStyleSheet(f"""
            QPushButton {{
                background:{BG_BTN}; color:{TEXT_DIM};
                border:1px solid {BORDER_LT}; border-radius:3px; font-size:9px;
            }}
            QPushButton:hover {{ color:{DANGER}; border-color:{DANGER}; }}
        """)
        hh.addWidget(clr)
        v.addWidget(hdr)

        self._box = QTextEdit()
        self._box.setReadOnly(True)
        self._box.setStyleSheet(f"""
            QTextEdit {{
                background:{BG_LOG}; color:{TEXT_LOG};
                font-family:'Monospace','Courier New','D2Coding';
                font-size:11px; border:none; padding:6px 10px;
            }}
            QScrollBar:vertical {{ background:{BG_APP}; width:6px; border:none; }}
            QScrollBar::handle:vertical {{
                background:{BORDER_LT}; border-radius:3px;
            }}
        """)
        clr.clicked.connect(self._box.clear)
        v.addWidget(self._box)
        self.push("시스템 초기화 완료.", "INFO")

    def push(self, msg: str, level: str = "INFO") -> None:
        col = {"INFO": TEXT_SEC, "OK": SUCCESS,
               "WARN": WARN, "ERR": DANGER}.get(level, TEXT_SEC)
        ts  = time.strftime("%H:%M:%S")
        self._box.append(
            f'<span style="color:{TEXT_DIM}">[{ts}]</span> '
            f'<span style="color:{col}">[{level}]</span> '
            f'<span style="color:{TEXT_LOG}">{msg}</span>'
        )
        self._box.verticalScrollBar().setValue(
            self._box.verticalScrollBar().maximum()
        )


# ══════════════════════════════════════════════════════════════════
# MainWindow
# ══════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BENIROBO — 3D Vision Robot")
        self.setMinimumSize(960, 640)
        self.resize(1200, 740)

        # 상태
        self._running       = False
        self._state         = AppState(backend_root=BACKEND_ROOT)
        self._cam_session   = CameraSession()   # 앱 전체 단일 보유
        self._pipeline:     PipelineRunner | None = None

        self._build_ui()

        self._bridge = UIBridge(self)
        self._load_persisted_config()

        # 카메라 워커 (Camera 탭 캡쳐 테스트 전용)
        self._cam_worker = _CameraWorker(self._cam_session)
        self._cam_worker.connected.connect(self._on_camera_connected)
        self._cam_worker.disconnected.connect(self._on_camera_disconnected)
        self._cam_worker.frame_ready.connect(self._on_camera_frame)
        self._cam_worker.error.connect(self._on_camera_error)
        self._cam_worker.log_message.connect(self.log.push)
        self._cam_worker.start()

    # ── UI 조립 ──────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.setStyleSheet(f"""
            * {{ font-family:'Noto Sans KR','Malgun Gothic',
                             'Apple SD Gothic Neo',sans-serif; }}
            QMainWindow, QWidget {{ background:{BG_APP}; color:{TEXT_PRI}; }}
            QSplitter::handle {{ background:{BORDER}; }}
        """)
        root_w = QWidget()
        self.setCentralWidget(root_w)
        root_v = QVBoxLayout(root_w)
        root_v.setContentsMargins(0, 0, 0, 0)
        root_v.setSpacing(0)

        # 타이틀바
        self.title_bar = TitleBar()
        root_v.addWidget(self.title_bar)
        root_v.addWidget(hline())
        self.title_bar.open_results_requested.connect(self._on_open_results_folder)
        self.title_bar.open_log_requested.connect(self._on_open_log_file)

        # 서브 툴바
        self.sub_bar = SubToolBar()
        root_v.addWidget(self.sub_bar)
        root_v.addWidget(hline())

        # 본문 (사이드패널 + 우측)
        body_h = QHBoxLayout()
        body_h.setContentsMargins(0, 0, 0, 0)
        body_h.setSpacing(0)

        self.side = SidePanel()
        body_h.addWidget(self.side)
        body_h.addWidget(vline())

        right_v = QVBoxLayout()
        right_v.setContentsMargins(0, 0, 0, 0)
        right_v.setSpacing(0)
        self.center = CenterStack()
        right_v.addWidget(self.center, stretch=1)
        right_v.addWidget(hline())
        self.log = LogPanel()
        right_v.addWidget(self.log)

        right_w = QWidget()
        right_w.setLayout(right_v)
        body_h.addWidget(right_w, stretch=1)

        body_w = QWidget()
        body_w.setLayout(body_h)
        root_v.addWidget(body_w, stretch=1)

        # 상태 표시줄
        sb = QStatusBar()
        sb.setFixedHeight(22)
        sb.setStyleSheet(
            f"background:{BG_HEADER}; color:{TEXT_DIM};"
            f" font-size:10px; border-top:1px solid {BORDER};"
        )
        self.setStatusBar(sb)
        self._st_lbl = QLabel("준비")
        sb.addWidget(self._st_lbl)
        sb.addPermanentWidget(QLabel(
            "BENIROBO Vision System  |  Ubuntu 22.04  |  Open3D 0.18  |  PyQt6"
        ))

        # ── 시그널 연결 ──────────────────────────────────────────
        self.sub_bar.tab_changed.connect(self.side.switch_tab)
        self.sub_bar.tab_changed.connect(self.center.switch_tab)
        self.sub_bar.tab_changed.connect(self._on_tab_changed)

        # Camera 탭
        self.center.cam_page.config_applied.connect(self._on_camera_config_applied)
        self.center.cam_page.capture_panel.capture_requested.connect(
            self._on_camera_capture
        )
        self.side.capture_test_btn.clicked.connect(self._on_open_capture_test)
        self.side.cam_connect_btn.clicked.connect(self._on_camera_connect)
        self.side.cam_disconnect_btn.clicked.connect(self._on_camera_disconnect)

        # Detection 탭
        self.center.detection_page.config_applied.connect(
            self._on_detection_config_applied
        )

        # Setting 탭
        self.center.setting_page.config_applied.connect(
            self._on_setting_config_applied
        )

        # Run 탭 사이드 버튼
        run_page = self.side._stack.widget(0)
        action_map = {
            "파이프라인 시작": self._on_run,
            "일시정지":       self._on_pause,
            "중지":           self._on_stop,
        }
        for btn in run_page.findChildren(QPushButton):
            act = action_map.get(btn.text())
            if act:
                btn.clicked.connect(act)

    # ── Run 탭 ───────────────────────────────────────────────────

    def _on_run(self) -> None:
        if self._running:
            self.log.push("이미 파이프라인이 실행 중입니다.", "WARN")
            return

        # Camera 설정
        ui_cam_cfg = (self._state.applied_camera_config
                      or self.center.cam_page.get_config())
        try:
            camera_cfg = map_ui_camera_config_to_backend(ui_cam_cfg)
        except ValueError as e:
            self.log.push(str(e), "ERR")
            return

        # Detection / ICP 설정
        det = (
            self._state.applied_detection_config
            or self.center.detection_page.get_config()
        )["detection"]
        if not det.get("rtmdet_config") or not det.get("rtmdet_checkpoint"):
            self.log.push(
                "Detection 탭에서 RTMDet config/checkpoint 파일을 먼저 선택해주세요.",
                "ERR",
            )
            return

        # Pick Point 설정
        pick_cfg = self.center.pick_page.get_config()
        if not pick_cfg.get("cad_path"):
            self.log.push(
                "Pick Point 탭에서 CAD 파일을 먼저 불러와주세요.", "ERR"
            )
            return

        # 카메라가 아직 열려 있지 않으면 파이프라인이 열도록 세션 제공
        if not self._cam_session.is_connected:
            try:
                self._cam_session.connect(camera_cfg)
            except Exception as e:
                self.log.push(f"카메라 연결 실패: {e}", "ERR")
                return

        self._persist_config()

        cfg = PipelineConfig(
            camera_cfg              = camera_cfg,
            rtmdet_config           = det["rtmdet_config"],
            rtmdet_checkpoint       = det["rtmdet_checkpoint"],
            device                  = det["device"],
            score_threshold         = det["score_threshold"],
            mask_iou_threshold      = det["mask_iou_threshold"],
            min_points_per_instance = det["min_points_per_instance"],
            cad_path                = pick_cfg["cad_path"],
            voxel_size_cad          = det["voxel_size_cad_mm"] / 1000.0,
            voxel_size_scene        = det["voxel_size_scene_mm"] / 1000.0,
            outlier_nb_neighbors    = det["outlier_nb_neighbors"],
            outlier_std_ratio       = det["outlier_std_ratio"],
            icp_fitness_threshold   = det["icp_fitness_threshold"],
            xyz_max_m               = det["xyz_max_mm"] / 1000.0,
            max_icp_workers         = det.get("max_icp_workers", 4),
            save_pointcloud         = det.get("save_pointcloud", True),
            cad_pick_local          = tuple(pick_cfg["CAD_PICK_LOCAL"]),
            pick_offset_mm          = (
                pick_cfg["PICK_OFFSET_X_MM"],
                pick_cfg["PICK_OFFSET_Y_MM"],
                pick_cfg["PICK_OFFSET_Z_MM"],
            ),
            tcp_host = det["tcp_host"],
            tcp_port = det["tcp_port"],
            out_dir  = Path(
                self._state.applied_paths.get("out_dir")
                or str(Path(BACKEND_ROOT) / "data" / "captures" / "live")
            ),
        )

        self._running = True
        self._st_lbl.setText("● 실행 중")
        self._st_lbl.setStyleSheet(f"color:{DANGER}; font-size:10px;")
        self.title_bar.set_indicator("RUNNING", True)
        self.log.push(f"파이프라인 시작 (TCP {cfg.tcp_host}:{cfg.tcp_port})", "INFO")
        self.center.run_page.show_monitor_view()

        self._pipeline = PipelineRunner(cfg, self._cam_session)
        self._pipeline.log_message.connect(self.log.push)
        self._pipeline.image_ready.connect(self.center.run_page.show_image)
        self._pipeline.frame_started.connect(self.center.run_page.set_processing)
        self._pipeline.result_ready.connect(self._on_pipeline_result)
        self._pipeline.client_status.connect(self._on_pipeline_client_status)
        self._pipeline.error.connect(self._on_pipeline_error)
        self._pipeline.finished_ok.connect(self._on_pipeline_finished)
        self._pipeline.start()

    def _on_pause(self) -> None:
        self.log.push("일시정지 요청 (미구현)", "INFO")

    def _on_stop(self) -> None:
        if not self._running or self._pipeline is None:
            return
        self.log.push("파이프라인 중지 요청...", "INFO")
        self._pipeline.stop()

    def _set_idle(self) -> None:
        self._running = False
        self._st_lbl.setText("● 대기 중")
        self._st_lbl.setStyleSheet(f"color:{SUCCESS}; font-size:10px;")
        self.title_bar.set_indicator("RUNNING", False)
        self.title_bar.set_indicator("IP", False)
        self.center.run_page.show_blank_view()

    # ── 파이프라인 시그널 슬롯 ───────────────────────────────────

    def _on_pipeline_result(self, info: dict) -> None:
        self.center.run_page.show_result(info)
        status = info.get("status", "—")
        n_ok   = info.get("num_icp_ok", "—")
        self._st_lbl.setText(f"상태: {status}  |  ICP 성공: {n_ok}개")
        self._st_lbl.setStyleSheet(f"color:{TEXT_PRI}; font-size:10px;")

    def _on_pipeline_client_status(self, connected: bool, addr: str) -> None:
        self.title_bar.set_indicator("IP", connected)
        if connected:
            self.log.push(f"클라이언트 연결됨: {addr}", "OK")
        else:
            self.log.push("클라이언트 연결 해제", "INFO")

    def _on_pipeline_error(self, msg: str) -> None:
        self.log.push(f"파이프라인 오류: {msg}", "ERR")

    def _on_pipeline_finished(self) -> None:
        self.log.push("파이프라인 종료됨.", "OK")
        self._pipeline = None
        self._set_idle()

    # ── Camera 탭 슬롯 ───────────────────────────────────────────

    def _on_camera_config_applied(self, cfg: dict) -> None:
        self._state.update_camera(cfg)
        cam = cfg.get("camera", {})
        self.log.push(
            f"카메라 설정 적용: {cam.get('model')}  {cam.get('resolution')}  "
            f"깊이 {cam.get('depth_min_mm')}~{cam.get('depth_max_mm')}mm  "
            f"노출 {cam.get('exposure_us')}μs",
            "OK",
        )
        self._persist_config()

    def _on_detection_config_applied(self, cfg: dict) -> None:
        self._state.update_detection(cfg)
        d = cfg.get("detection", {})
        self.log.push(
            f"Detection 설정 적용: score≥{d.get('score_threshold')}  "
            f"ICP fitness≥{d.get('icp_fitness_threshold')}  "
            f"device={d.get('device')}",
            "OK",
        )
        self._persist_config()

    def _on_setting_config_applied(self, cfg: dict) -> None:
        self._state.update_paths(cfg)
        paths = cfg.get("paths", {})
        self.log.push(
            f"경로 설정 적용 — 결과: {paths.get('out_dir')}  "
            f"로그: {paths.get('log_dir')}",
            "OK",
        )
        self._persist_config()

    def _on_open_capture_test(self) -> None:
        self.center.cam_page.show_capture_view()

    def _on_camera_connect(self) -> None:
        if self._cam_session.is_connected:
            self.log.push("이미 카메라가 연결되어 있습니다.", "WARN")
            return
        ui_cfg = self._state.applied_camera_config or self.center.cam_page.get_config()
        try:
            backend_cfg = map_ui_camera_config_to_backend(ui_cfg)
        except ValueError as e:
            self.log.push(str(e), "ERR")
            return
        self.side.cam_connect_btn.setEnabled(False)
        self.side.cam_connect_btn.setText("연결 중...")
        self.log.push(f"카메라 연결 요청 ({backend_cfg['type']})", "INFO")
        self._cam_worker.request_connect(backend_cfg)

    def _on_camera_connected(self, success: bool, msg: str) -> None:
        self.side.cam_connect_btn.setText("카메라 연결")
        if success:
            self.log.push(msg, "OK")
            self.side.cam_connect_btn.setEnabled(False)
            self.side.cam_disconnect_btn.setEnabled(True)
            self.center.cam_page.capture_panel.set_connection_state(True)
            self.center.cam_page.show_capture_view()
            self.title_bar.set_indicator("CAM", True)
        else:
            self.log.push(f"카메라 연결 실패: {msg}", "ERR")
            self.side.cam_connect_btn.setEnabled(True)
            self.side.cam_disconnect_btn.setEnabled(False)
            self.center.cam_page.capture_panel.set_connection_state(False)
            self.title_bar.set_indicator("CAM", False)

    def _on_camera_disconnect(self) -> None:
        if not self._cam_session.is_connected:
            return
        self.side.cam_disconnect_btn.setEnabled(False)
        self.log.push("카메라 연결 해제 요청", "INFO")
        self._cam_worker.request_disconnect()

    def _on_camera_disconnected(self) -> None:
        self.log.push("카메라 연결 해제됨.", "INFO")
        self.side.cam_connect_btn.setEnabled(True)
        self.side.cam_disconnect_btn.setEnabled(False)
        self.center.cam_page.capture_panel.set_connection_state(False)
        self.title_bar.set_indicator("CAM", False)

    def _on_camera_capture(self) -> None:
        if not self._cam_session.is_connected:
            self.log.push("카메라가 연결되어 있지 않습니다.", "WARN")
            return
        panel = self.center.cam_page.capture_panel
        panel.btn_capture.setEnabled(False)
        panel.btn_capture.setText("캡쳐 중...")
        out_dir = os.path.join(BACKEND_ROOT, "data", "captures", "ui_test")
        self._cam_worker.request_capture(out_dir)

    def _on_camera_frame(self, data: dict) -> None:
        self.log.push(
            f"캡쳐 성공: {data['width']}x{data['height']}  "
            f"유효 {data['valid']}/{data['total']}  "
            f"Z {data['z_min']:.0f}~{data['z_max']:.0f}mm",
            "OK",
        )
        panel = self.center.cam_page.capture_panel
        panel.show_ir_image(data["png"])
        panel.show_pointcloud(data["points_mm"])
        panel.show_capture_stats(data)
        panel.btn_capture.setEnabled(True)
        panel.btn_capture.setText("캡쳐 (IR + PCD)")

    def _on_camera_error(self, msg: str) -> None:
        self.log.push(f"카메라 오류: {msg}", "ERR")
        panel = self.center.cam_page.capture_panel
        panel.btn_capture.setEnabled(self._cam_session.is_connected)
        panel.btn_capture.setText("캡쳐 (IR + PCD)")

    # ── 기타 슬롯 ────────────────────────────────────────────────

    def _on_tab_changed(self, idx: int) -> None:
        self._st_lbl.setText(TAB_NAMES[idx])
        self._st_lbl.setStyleSheet(f"color:{TEXT_PRI}; font-size:10px;")

    def _on_open_results_folder(self) -> None:
        base = (
            self._state.applied_paths.get("out_dir")
            or str(Path(BACKEND_ROOT) / "data" / "captures" / "live")
        )
        path = os.path.join(base, "results")
        os.makedirs(path, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        self.log.push(f"결과 폴더 열기: {path}", "INFO")

    def _on_open_log_file(self) -> None:
        log_dir = (
            self._state.applied_paths.get("log_dir")
            or self._state.applied_paths.get("out_dir")
            or str(Path(BACKEND_ROOT) / "data" / "captures" / "live")
        )
        path = os.path.join(log_dir, "binpicking.log")
        if not os.path.exists(path):
            self.log.push(f"로그 파일이 아직 없습니다: {path}", "WARN")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        self.log.push(f"로그 파일 열기: {path}", "INFO")

    # ── 설정 영속화 ──────────────────────────────────────────────

    def _persist_config(self) -> None:
        self._bridge.save_config({
            "camera":    self.center.cam_page.get_config().get("camera", {}),
            "detection": self.center.detection_page.get_config().get("detection", {}),
            "pick_point": self.center.pick_page.get_config(),
            "paths":     self._state.applied_paths,
        })

    def _load_persisted_config(self) -> None:
        cfg = self._bridge.load_config()
        if not cfg:
            return
        if "camera" in cfg:
            self.center.cam_page.set_config(cfg)
            self._state.update_camera({"camera": cfg["camera"]})
        if "detection" in cfg:
            self.center.detection_page.set_config(cfg)
            self._state.update_detection({"detection": cfg["detection"]})
        if "pick_point" in cfg:
            self.center.pick_page.set_config(cfg["pick_point"])
        if "paths" in cfg:
            self._state.update_paths({"paths": cfg["paths"]})
            self.center.setting_page.set_config({"paths": cfg["paths"]})
        self.log.push("마지막 적용 상태를 복원했습니다.", "INFO")

    # ── 종료 처리 ────────────────────────────────────────────────

    def closeEvent(self, event) -> None:
        if self._pipeline:
            self._pipeline.stop()
            self._pipeline.wait(3000)
        if self._cam_session.is_connected:
            self._cam_session.disconnect()
        self._cam_worker.stop()
        self._cam_worker.wait(2000)
        event.accept()


# ══════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())