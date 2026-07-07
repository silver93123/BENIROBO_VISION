"""
pages/run_page.py — Run 탭 페이지.

포함:
    PipelineMonitorPanel  파이프라인 실시간 결과 모니터 (우측 패널)
    RunPage               오버레이 이미지 + 모니터 레이아웃
"""

from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtGui  import QFont, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from styles import (
    BORDER_LT, BG_CANVAS, BG_HEADER, BG_WHITE,
    BRAND, DANGER, SUCCESS, TEXT_DIM, TEXT_PRI, TEXT_SEC, WARN,
    vline,
)


# ══════════════════════════════════════════════════════════════════
# PipelineMonitorPanel
# ══════════════════════════════════════════════════════════════════

class PipelineMonitorPanel(QWidget):
    """ICP 결과, 타이밍, 픽포인트 좌표를 실시간으로 표시하는 HTML 라벨."""

    _STATUS_COLOR = {
        "Waiting":      TEXT_PRI,
        "Processing":   "#0077CC",
        "Done":         SUCCESS,
        "No detection": "#0B5AA8",
        "Error":        DANGER,
    }

    def __init__(self) -> None:
        super().__init__()
        # self.setStyleSheet(f"background:{BG_WHITE}; border-left:1px solid {BORDER_LT};")
        self.setFixedWidth(300)

        v = QVBoxLayout(self)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(0)

        self._lbl = QLabel()
        self._lbl.setTextFormat(Qt.TextFormat.RichText)
        self._lbl.setWordWrap(True)
        self._lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._lbl.setStyleSheet(
            f"background:transparent; color:{TEXT_PRI};"
            " font-family:'D2Coding','Consolas','Monospace'; font-size:13px;"
        )
        v.addWidget(self._lbl)
        v.addStretch()
        self.reset()

    def reset(self) -> None:
        self.set_status_only("Waiting")

    def set_status_only(self, status: str) -> None:
        self._render({
            "status": status, "frame_idx": "-", "timestamp": "-",
            "capture_ms": 0, "valid_ratio": 0, "z_min": 0, "z_max": 0,
            "det_ms": 0, "icp_ms": 0,
            "num_detected": "-", "num_icp_ok": "-", "picks": [],
        })

    def update_info(self, info: dict) -> None:
        self._render(info)

    def _render(self, info: dict) -> None:
        status  = info.get("status", "Waiting")
        s_color = self._STATUS_COLOR.get(status, TEXT_PRI)
        picks   = info.get("picks", [])
        num_det = info.get("num_detected", "-")
        num_ok  = info.get("num_icp_ok",  "-")
        hdr     = "#0B5AA8"

        rows = [
            f"<span style='color:{BRAND}; font-weight:600;'>BinPicking Monitor</span>",
            f"<hr style='border:0.5px solid {BORDER_LT};'>",
            f"<span style='color:{hdr}; font-weight:600;'>[ Server Status ]</span>",
            f"&nbsp;&nbsp;Status&nbsp;: <span style='color:{s_color}; font-weight:600;'>{status}</span>",
            f"&nbsp;&nbsp;Frame #&nbsp;: {info.get('frame_idx', '-')}",
            f"&nbsp;&nbsp;Time&nbsp;: {info.get('timestamp', '-')}",
            f"<hr style='border:0.5px solid {BORDER_LT};'>",
            f"<span style='color:{hdr}; font-weight:600;'>[ Capture Info ]</span>",
            f"&nbsp;&nbsp;Capture&nbsp;: {info.get('capture_ms', 0):.0f} ms",
            f"&nbsp;&nbsp;Valid&nbsp;: {info.get('valid_ratio', 0):.1f} %",
            f"&nbsp;&nbsp;Z range&nbsp;: {info.get('z_min', 0):.0f} ~ {info.get('z_max', 0):.0f} mm",
            f"<hr style='border:0.5px solid {BORDER_LT};'>",
            f"<span style='color:{hdr}; font-weight:600;'>[ Timing ]</span>",
            f"&nbsp;&nbsp;Detection&nbsp;: {info.get('det_ms', 0):.0f} ms",
            f"&nbsp;&nbsp;ICP&nbsp;: {info.get('icp_ms', 0):.0f} ms",
        ]
        total = (info.get("capture_ms", 0)
                 + info.get("det_ms", 0)
                 + info.get("icp_ms", 0))
        rows.append(
            f"&nbsp;&nbsp;<span style='color:{TEXT_PRI}; font-weight:700;'>"
            f"Total&nbsp;: {total:.0f} ms</span>"
        )
        rows.append(f"<hr style='border:0.5px solid {BORDER_LT};'>")
        rows.append(
            f"<span style='color:{hdr}; font-weight:600;'>"
            f"[ Results : ICP {num_ok} obj(s) ]</span>"
        )
        det_color = SUCCESS if isinstance(num_det, int) and num_det > 0 else TEXT_PRI
        ok_color  = SUCCESS if isinstance(num_ok,  int) and num_ok  > 0 else DANGER
        rows.append(
            f"&nbsp;&nbsp;<span style='color:{det_color}; font-weight:600;'>"
            f"RTMDet&nbsp;: {num_det} detected</span>"
        )
        rows.append(
            f"&nbsp;&nbsp;<span style='color:{ok_color}; font-weight:600;'>"
            f"ICP OK&nbsp;: {num_ok} / {num_det}</span>"
        )
        rows.append(f"<hr style='border:0.5px solid {BORDER_LT};'>")

        # 높이포인트 Z 표시용 노란색 (밝은 배경에서 잘 보이는 금색 계열)
        HEIGHT_Z_COLOR = "#B8860B"   # DarkGoldenrod — 흰 배경에서 노란색 가독성 확보

        if not picks:
            rows.append(f"&nbsp;&nbsp;<span style='color:{TEXT_PRI};'>No objects detected</span>")
        else: 
            palette = ["#B3261E", "#1E7A34", "#1A4FCC",
                       "#0E7C9E", "#8E1A6E", "#7A6A00"]
            for i, pk in enumerate(picks):
                pp  = pk["position_mm"]
                deg = pk["approach_deg"]
                fit = pk["icp_fitness"]
                ci  = palette[i % len(palette)]
                fc  = SUCCESS if fit >= 0.7 else "#B36B00" if fit >= 0.5 else DANGER

                # ── 높이포인트 Z 값 추출 ────────────────────────────────────────
                hp_dict  = pk.get("height_point")
                if hp_dict is not None:
                    hz          = hp_dict["position_mm"][2]
                    is_fallback = hp_dict.get("z_is_fallback", False)
                    fb_mark     = "<sup style='color:#999;'>?</sup>" if is_fallback else ""
                    h_tag = (
                        f"&nbsp;<span style='color:{HEIGHT_Z_COLOR}; font-weight:700;'>"
                        f"({hz:+.2f}){fb_mark}</span>"
                    )
                else:
                    h_tag = ""

                rows += [
                    f"<hr style='border:0.5px solid {BORDER_LT};'>",
                    f"&nbsp;<span style='color:{ci}; font-weight:700;'>Obj #{i}</span>",
                    f"&nbsp;&nbsp;<span style='color:{TEXT_PRI};'>X= {pp[0]:+8.2f}  Y= {pp[1]:+8.2f}</span>",
                    # Z 픽포인트 값 + 노란색 높이포인트 Z 괄호 표시
                    f"&nbsp;&nbsp;<span style='color:{TEXT_PRI};'>Z= {pp[2]:+8.2f} mm</span>{h_tag}",
                    f"&nbsp;&nbsp;<span style='color:{TEXT_PRI};'>R= {deg['roll_deg']:+7.2f}  P= {deg['pitch_deg']:+7.2f}</span>",
                    f"&nbsp;&nbsp;<span style='color:{TEXT_PRI};'>Yaw= {deg['yaw_deg']:+7.2f} deg</span>",
                    f"&nbsp;&nbsp;<span style='color:{fc}; font-weight:600;'>ICP fit&nbsp;: {fit:.3f}</span>",
                ]

        # self._lbl.setText("<br>".join(rows))
        self._lbl.setStyleSheet("""
            padding-left: 15px; 
            line-height: 1.3;
        """)
        
        # 2. 💡 [핵심] 그냥 합치지 않고, 각 rows의 항목들을 블록 단위(div)로 감싸서 합쳐줍니다.
        # 이렇게 하면 <br>처럼 무식하게 넓은 공백을 만들지 않으면서도, 정석대로 줄바꿈이 딱딱 일어납니다.
        formatted_html = "".join(f"<div>{row}</div>" for row in rows)
        
        self._lbl.setText(formatted_html)

# ══════════════════════════════════════════════════════════════════
# RunPage
# ══════════════════════════════════════════════════════════════════

class RunPage(QWidget):
    """Run 탭 — 오버레이 이미지(좌) + PipelineMonitorPanel(우)."""

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet(f"background:{BG_CANVAS};")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # 상태 바
        bar = QWidget()
        bar.setFixedHeight(32)
        bar.setStyleSheet(f"background:{BG_HEADER}; border-bottom:1px solid {BORDER_LT};")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(8, 0, 8, 0)
        bh.setSpacing(6)
        bh.addStretch()
        self._status_lbl = QLabel("대기 중 — 파이프라인이 시작되면 모니터가 표시됩니다.")
        self._status_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        bh.addWidget(self._status_lbl)
        v.addWidget(bar)

        # 콘텐츠 스택: 0=빈 화면, 1=모니터
        self._stack = QStackedWidget()

        blank = QLabel("파이프라인이 시작되면\n실시간 모니터가 여기에 표시됩니다.")
        blank.setAlignment(Qt.AlignmentFlag.AlignCenter)
        blank.setStyleSheet(f"background:{BG_CANVAS}; color:{TEXT_DIM}; font-size:14px;")
        self._stack.addWidget(blank)

        monitor_page = QWidget()
        monitor_page.setStyleSheet(f"background:{BG_CANVAS};")
        mh = QHBoxLayout(monitor_page)
        mh.setContentsMargins(0, 0, 0, 0)
        mh.setSpacing(0)

        self._overlay_lbl = QLabel("오버레이 이미지 없음")
        self._overlay_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._overlay_lbl.setStyleSheet(
            f"background:{BG_CANVAS}; color:{TEXT_DIM}; font-size:13px;"
        )
        self._overlay_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.monitor_panel = PipelineMonitorPanel()
        mh.addWidget(self._overlay_lbl, stretch=1)
        mh.addWidget(vline())
        mh.addWidget(self.monitor_panel)
        self._stack.addWidget(monitor_page)

        v.addWidget(self._stack, stretch=1)

    # ── 공개 인터페이스 ──────────────────────────────────────────

    def show_blank_view(self) -> None:
        self._stack.setCurrentIndex(0)
        self._status_lbl.setText("대기 중 — 파이프라인이 시작되면 모니터가 표시됩니다.")
        self._status_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        self._overlay_lbl.setText("오버레이 이미지 없음")
        self._overlay_lbl.setPixmap(QPixmap())
        self.monitor_panel.reset()

    def show_monitor_view(self) -> None:
        self._stack.setCurrentIndex(1)
        self._status_lbl.setText("● 파이프라인 실행 중")
        self._status_lbl.setStyleSheet(f"color:{DANGER}; font-size:10px; font-weight:600;")

    def set_processing(self, frame_idx: int) -> None:
        self.monitor_panel.set_status_only("Processing")

    def show_image(self, path: str) -> None:
        if not path or not os.path.exists(path):
            return
        pix = QPixmap(path)
        if pix.isNull():
            return
        self._overlay_lbl.setPixmap(
            pix.scaled(
                self._overlay_lbl.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def show_result(self, info: dict) -> None:
        self.monitor_panel.update_info(info)