"""
tcp_server.py — TCP 소켓 I/O 전담 QThread.

[3순위 개선] TCP 서버와 비전 파이프라인 분리.

책임:
    - 로봇(FAIRINO) 의 TCP 접속 수락
    - 'C' 명령 수신 → request_received 시그널 발행
    - SignalBridge 로부터 응답 문자열을 받아 로봇에 전송

책임 없음:
    비전 추론, ICP, 픽포인트 계산, UI 업데이트

프로토콜:
    로봇 → 서버: "C\n"
    서버 → 로봇: "{'ok', N, (x,y,z,r,p,w,fit), ...}\n"
               또는 "{'No'}\n"
"""

from __future__ import annotations

import socket
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal


class TcpServer(QThread):
    """TCP 소켓 I/O 전담 스레드.

    Signals:
        request_received ():        'C' 명령 수신 — VisionEngine.request() 에 연결
        client_status (bool, str):  (연결됨?, 클라이언트 주소)
        log_message (str, str):     (메시지, 레벨)
    """

    request_received = pyqtSignal()
    client_status    = pyqtSignal(bool, str)
    log_message      = pyqtSignal(str, str)

    def __init__(self, host: str = "0.0.0.0", port: int = 29999) -> None:
        super().__init__()
        self._host = host
        self._port = port
        self._stop = False
        self._server_sock: Optional[socket.socket] = None
        self._conn:        Optional[socket.socket] = None

    # ── 외부 인터페이스 ──────────────────────────────────────────

    def stop(self) -> None:
        """스레드 종료 요청 — accept() 블로킹 즉시 해제."""
        self._stop = True
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass

    def send(self, msg: str) -> None:
        """SignalBridge.tcp_response 에 연결 — 응답 문자열 전송.

        Args:
            msg: 로봇에 보낼 응답 (개행 자동 추가).
        """
        if self._conn is None:
            return
        try:
            self._conn.sendall((msg + "\n").encode("utf-8"))
            self._log(f"응답 전송: {msg}", "OK")
        except OSError:
            pass

    # ── QThread.run() ─────────────────────────────────────────────

    def run(self) -> None:
        self._server_sock = socket.socket(
            socket.AF_INET, socket.SOCK_STREAM
        )
        self._server_sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_REUSEADDR, 1
        )
        self._server_sock.bind((self._host, self._port))
        self._server_sock.listen(1)
        self._server_sock.settimeout(0.5)   # stop() 폴링 주기
        self._log(f"TCP 대기 중: {self._host}:{self._port}", "OK")

        while not self._stop:
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break   # stop() 에서 소켓을 닫은 경우

            self._conn = conn
            self.client_status.emit(True, str(addr))
            self._log(f"클라이언트 연결: {addr}", "OK")
            conn.settimeout(0.5)

            try:
                self._command_loop(conn)
            finally:
                conn.close()
                self._conn = None
                self.client_status.emit(False, "")
                self._log("클라이언트 연결 해제")

    # ── 명령 루프 ─────────────────────────────────────────────────

    def _command_loop(self, conn: socket.socket) -> None:
        while not self._stop:
            try:
                cmd = self._recv_command(conn)
            except socket.timeout:
                continue
            if not cmd:
                return

            self._log(f"수신: '{cmd}'")

            if cmd == "QUIT":
                conn.sendall(b"{'ok', 'bye'}\n")
                return

            if cmd == "C":
                # 비전 처리는 VisionEngine 이 담당
                # → 응답은 SignalBridge 로부터 send() 를 통해 도착
                self.request_received.emit()
            else:
                conn.sendall(b"{'error', 'unknown command'}\n")

    @staticmethod
    def _recv_command(conn: socket.socket) -> str:
        buf = b""
        while b"\n" not in buf:
            chunk = conn.recv(1024)
            if not chunk:
                return ""
            buf += chunk
        return buf.decode("utf-8").strip()

    def _log(self, msg: str, level: str = "INFO") -> None:
        self.log_message.emit(msg, level)
