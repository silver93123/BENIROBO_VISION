"""
signal_bridge.py — VisionEngine 결과를 UI / TCP 로 분배.

[3순위 개선] TcpServer ↔ VisionEngine 직접 결합 제거.

역할:
    VisionEngine.result_ready → on_result() 수신
        ├─ tcp_response  시그널 → TcpServer.send()   (로봇 응답)
        ├─ ui_update     시그널 → RunPage.show_result()
        ├─ image_ready   시그널 → RunPage.show_image()
        └─ log_ready     시그널 → LogPanel.push()

TcpServer 와 VisionEngine 은 서로를 직접 참조하지 않습니다.
SignalBridge 가 둘 사이의 결합을 담당합니다.
"""

from __future__ import annotations

from PyQt6.QtCore import QObject, pyqtSignal


class SignalBridge(QObject):
    """비전 결과 → Qt 시그널 분배기.

    Signals:
        tcp_response (str):   로봇에 보낼 응답 문자열
        ui_update (dict):     RunPage 모니터 업데이트용 정보 dict
        image_ready (str):    overlay PNG 경로
        log_ready (str, str): (메시지, 레벨)
    """

    tcp_response = pyqtSignal(str)
    ui_update    = pyqtSignal(dict)
    image_ready  = pyqtSignal(str)
    log_ready    = pyqtSignal(str, str)

    def on_result(self, result: dict) -> None:
        """VisionEngine.result_ready 에 연결.

        Args:
            result: VisionEngine._process_one_frame() 반환 dict.
        """
        # ── TCP 응답 조립 ──────────────────────────────────────
        tcp_payload = result.get("tcp_payload", {"status": "No"})
        self.tcp_response.emit(self._format_response(tcp_payload))

        # ── UI 업데이트 ────────────────────────────────────────
        self.ui_update.emit(result)

        # ── 오버레이 이미지 ────────────────────────────────────
        overlay_path = result.get("overlay_path", "")
        if overlay_path:
            self.image_ready.emit(overlay_path)

        # ── 로그 ───────────────────────────────────────────────
        status  = result.get("status", "—")
        n_ok    = result.get("num_icp_ok", 0)
        det_ms  = result.get("det_ms", 0.0)
        icp_ms  = result.get("icp_ms", 0.0)
        cap_ms  = result.get("capture_ms", 0.0)
        self.log_ready.emit(
            f"[결과] {status}  검출:{result.get('num_detected', 0)}  "
            f"ICP:{n_ok}  "
            f"캡쳐:{cap_ms:.0f}ms  Det:{det_ms:.0f}ms  ICP:{icp_ms:.0f}ms",
            "OK" if n_ok > 0 else "INFO",
        )

    # ── TCP 응답 포맷 ─────────────────────────────────────────────

    @staticmethod
    def _format_response(payload: dict) -> str:
        """FAIRINO 로봇이 파싱하는 포맷으로 변환.

        Examples:
            ok:    "{'ok', 2, (x1,y1,z1,r1,p1,w1,fit1), ...}"
            No:    "{'No'}"
            error: "{'error', '메시지'}"
        """
        status = payload.get("status")
        if status == "ok":
            parts = ["'ok'", str(len(payload["picks"]))]
            for pk in payload["picks"]:
                pp  = pk["position_mm"]
                deg = pk["approach_deg"]
                fit = round(pk["icp_fitness"], 2)
                tup = (
                    round(pp[0],  3), round(pp[1],  3), round(pp[2],  3),
                    round(deg["roll_deg"],  3),
                    round(deg["pitch_deg"], 3),
                    round(deg["yaw_deg"],   3),
                    fit,
                )
                parts.append(str(tup))
            return "{" + ", ".join(parts) + "}"

        if status in ("no_object", "No", "No detection"):
            return "{'No'}"

        msg = payload.get("message", "unknown error")
        return "{" + f"'error', '{msg}'" + "}"
