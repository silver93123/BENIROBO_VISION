"""
styles.py — BENIROBO 공통 색상 상수 + 위젯 헬퍼 함수.

모든 페이지/위젯이 이 파일에서 색상과 스타일을 임포트합니다.
UI 테마를 바꾸고 싶을 때 이 파일만 수정하면 됩니다.
"""

from PyQt6.QtWidgets import QFrame, QPushButton

# ── 브랜드 / 배경 ──────────────────────────────────────────────────
BRAND     = "#00AAFF"
BG_APP    = "#F2F2F2"
BG_WHITE  = "#FFFFFF"
BG_HEADER = "#EBEBEB"
BG_SIDE   = "#F5F5F5"
BG_CANVAS = "#FAFAFA"
BG_LOG    = "#F7F7F7"
BG_TAB    = "#EEEEEE"
BG_HOVER  = "#E8F5FF"
BG_BTN    = "#F0F0F0"

# ── 텍스트 ────────────────────────────────────────────────────────
TEXT_PRI  = "#1A1A1A"
TEXT_SEC  = "#555555"
TEXT_DIM  = "#999999"
TEXT_LOG  = "#333333"

# ── 테두리 ────────────────────────────────────────────────────────
BORDER    = "#888888"
BORDER_LT = "#CCCCCC"

# ── 상태 색상 ─────────────────────────────────────────────────────
SUCCESS   = "#28A745"
DANGER    = "#DC3545"
WARN      = "#FFC107"


# ── 구분선 ────────────────────────────────────────────────────────

def hline() -> QFrame:
    """수평 구분선 1px."""
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setFixedHeight(1)
    f.setStyleSheet(f"background:{BORDER}; border:none;")
    return f


def vline() -> QFrame:
    """수직 구분선 1px."""
    f = QFrame()
    f.setFrameShape(QFrame.Shape.VLine)
    f.setFixedWidth(1)
    f.setStyleSheet(f"background:{BORDER}; border:none;")
    return f


# ── 공통 버튼 팩토리 ──────────────────────────────────────────────

def apply_btn(text: str, color: str = BRAND) -> QPushButton:
    """브랜드 컬러 강조 버튼."""
    b = QPushButton(text)
    b.setFixedHeight(28)
    b.setStyleSheet(f"""
        QPushButton {{
            background:{color}18; color:{color};
            border:1px solid {color}80; border-radius:5px;
            font-size:11px; font-weight:600; padding:0 14px;
        }}
        QPushButton:hover {{ background:{color}33; }}
        QPushButton:pressed {{ background:{color}; color:#fff; }}
    """)
    return b


# ── QSS 스니펫 ────────────────────────────────────────────────────

def field_style() -> str:
    """SpinBox / ComboBox 공통 스타일."""
    return f"""
        QSpinBox, QDoubleSpinBox, QComboBox {{
            background:{BG_WHITE}; color:{TEXT_PRI};
            border:1px solid {BORDER_LT}; border-radius:4px;
            padding:3px 6px; font-size:11px; min-height:24px;
        }}
        QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
            border-color:{BRAND};
        }}
        QSpinBox::up-button, QSpinBox::down-button,
        QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
            width:18px; border:none; background:{BG_BTN};
        }}
        QComboBox::drop-down {{ border:none; width:20px; }}
        QComboBox QAbstractItemView {{
            background:{BG_WHITE}; color:{TEXT_PRI};
            selection-background-color:{BG_HOVER};
        }}
    """


def group_style() -> str:
    """QGroupBox 공통 스타일."""
    return f"""
        QGroupBox {{
            color:{TEXT_SEC}; font-size:11px; font-weight:700;
            border:1px solid {BORDER_LT}; border-radius:6px;
            margin-top:10px; padding-top:6px;
        }}
        QGroupBox::title {{
            subcontrol-origin:margin; subcontrol-position:top left;
            left:10px; padding:0 4px;
            color:{BRAND}; font-size:11px;
        }}
    """


def tab_btn_style(active: bool) -> str:
    """서브 툴바 탭 버튼 스타일."""
    if active:
        return f"""QPushButton {{
            background:{BG_WHITE}; color:{BRAND};
            border:1px solid {BORDER}; border-bottom:none;
            border-radius:4px 4px 0 0;
            font-size:11px; font-weight:700; padding:0 12px;
        }}"""
    return f"""QPushButton {{
        background:{BG_TAB}; color:{TEXT_SEC};
        border:1px solid {BORDER_LT}; border-bottom:none;
        border-radius:4px 4px 0 0; font-size:11px; padding:0 12px;
    }}
    QPushButton:hover {{ background:{BG_HOVER}; color:{BRAND}; }}"""
