"""
pages/pick_point_page.py — Pick Point 탭 페이지.

포함:
    ModelViewer     소프트웨어 렌더링 3D CAD 뷰어 (Lambert + Painter's Algorithm)
    PickPointPage   CAD 파일 로드 / 픽포인트 지정 / JSON 저장 폼
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
from PyQt6.QtCore    import Qt, pyqtSignal
from PyQt6.QtGui     import (
    QColor, QFont, QPainter, QPainterPath, QPen,
)
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QScrollArea, QSizePolicy, QSlider, QSpinBox,
    QSplitter, QVBoxLayout, QWidget,
)

from styles import (
    BG_APP, BG_BTN, BG_CANVAS, BG_HEADER, BG_HOVER, BG_SIDE, BG_WHITE,
    BRAND, BORDER, BORDER_LT, DANGER, TEXT_DIM, TEXT_PRI, TEXT_SEC,
    apply_btn, field_style, group_style,
)

# ── 내장 더미 형상 ────────────────────────────────────────────────
_BOX_VERTS = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
              (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
_BOX_EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
              (0,4),(1,5),(2,6),(3,7)]
_BOX_TRIS  = [
    (0,2,1),(0,3,2),(4,5,6),(4,6,7),
    (0,1,5),(0,5,4),(2,3,7),(2,7,6),
    (1,2,6),(1,6,5),(0,4,7),(0,7,3),
]

_BRACKET_VERTS = [
    (-1.5,-0.2,-0.5),(1.5,-0.2,-0.5),(1.5,0.2,-0.5),(-1.5,0.2,-0.5),
    (-1.5,-0.2,0.5),(1.5,-0.2,0.5),(1.5,0.2,0.5),(-1.5,0.2,0.5),
    (-1.5,-0.2,-0.5),(-1.5,1.0,-0.5),(-1.5,1.0,0.5),(-1.5,-0.2,0.5),
    (1.5,-0.2,-0.5),(1.5,1.0,-0.5),(1.5,1.0,0.5),(1.5,-0.2,0.5),
]
_BRACKET_EDGES = [
    (0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7),(8,9),(9,10),(10,11),(12,13),(13,14),(14,15),
]
_BRACKET_TRIS = [
    (0,1,5),(0,5,4),(2,3,7),(2,7,6),(1,2,6),(1,6,5),
    (0,4,7),(0,7,3),(0,2,1),(0,3,2),(4,5,6),(4,6,7),
    (8,9,10),(8,10,11),(12,14,13),(12,15,14),
]

_N_CYL = 12

# ── CAD 격자 포인트클라우드 재구성 설정 ──────────────────────────
# vision_engine._load_cad_as_pcd() 와 동일한 방식(Poisson-disk → voxel
# 다운샘플)을 사용해, Pick Point 미리보기가 실제 ICP 파이프라인이 보는
# 포인트클라우드와 동일한 분포 형태(격자형)를 갖도록 맞춘다.
# 목표 점 개수를 표면적 기반으로 역산해 voxel 크기를 정하므로, 물체
# 크기와 무관하게 렌더링 성능이 일정하게 유지된다.
_GRID_TARGET_POINTS = 3500   # 미리보기에 그릴 목표 점 개수 (기존 삼각형 상한 3000과 유사한 수준)
_GRID_SAMPLE_MULT   = 8      # 목표 점 개수 대비 Poisson-disk 밀집 샘플 배수
_GRID_MIN_SAMPLE    = 20_000


def _grid_voxel_size(surface_area: float, target_points: int) -> float:
    """표면적을 목표 점 개수로 나눠 격자 한 칸의 크기를 역산."""
    area = surface_area if surface_area > 1e-9 else 1.0
    return float((area / max(target_points, 1)) ** 0.5)


def _mesh_to_grid_points(mesh, target_points: int = _GRID_TARGET_POINTS) -> np.ndarray:
    """메시 표면을 균일 간격 격자 포인트클라우드로 재구성.

    1) Poisson-disk 샘플링으로 표면 전역에 촘촘하고 고르게 점을 뿌린다.
    2) voxel_down_sample 로 정육면체 격자에 스냅 → 격자형 분포 완성.
       voxel 크기는 표면적 기준으로 계산해 목표 점 개수에 맞춘다.

    decimation 정점을 그대로 찍던 기존 방식은 곡률이 큰 부분에 정점이
    몰리고 평면부는 듬성듬성해져 비정형으로 보였는데, 이 방식은 표면
    전체에 균일한 간격을 보장하면서 렌더링 부하도 목표치로 제어한다.
    """
    dense_n = max(target_points * _GRID_SAMPLE_MULT, _GRID_MIN_SAMPLE)
    dense_pcd = mesh.sample_points_poisson_disk(dense_n)

    try:
        area = mesh.get_surface_area()
    except Exception:
        ext  = np.asarray(dense_pcd.get_axis_aligned_bounding_box().get_extent())
        area = float(np.prod(ext[ext > 0])) if np.any(ext > 0) else 1.0
    voxel_size = _grid_voxel_size(area, target_points)

    grid_pcd = dense_pcd.voxel_down_sample(voxel_size)
    pts = np.asarray(grid_pcd.points)
    if len(pts) == 0:          # 극히 작은 메시 등 예외 상황 대비
        pts = np.asarray(dense_pcd.points)
    return pts


def _pcd_to_grid_points(pcd, target_points: int = _GRID_TARGET_POINTS) -> np.ndarray:
    """이미 포인트클라우드인 입력(.ply raw scan)을 동일한 방식으로 격자화."""
    ext  = np.asarray(pcd.get_axis_aligned_bounding_box().get_extent())
    # 표면적을 알 수 없으므로 바운딩박스 최대 두 변으로 근사
    ext_sorted = np.sort(ext)[::-1]
    area = float(ext_sorted[0] * ext_sorted[1]) if ext_sorted[1] > 0 else float(np.prod(ext[ext > 0]) or 1.0)
    voxel_size = _grid_voxel_size(area, target_points)

    grid_pcd = pcd.voxel_down_sample(voxel_size)
    pts = np.asarray(grid_pcd.points)
    if len(pts) == 0:
        pts = np.asarray(pcd.points)
    return pts


_WIRE_MAX_TRIS         = 20_000   # 다이헤드럴 각도 계산 성능 상한 (초과 시에만 단순화)
_WIRE_FEATURE_ANGLE_DEG = 15.0     # 이 각도 이상 꺾이는 엣지만 "모서리"로 인정


def _feature_edges(verts_np: np.ndarray, tris_np: np.ndarray,
                    angle_deg: float = _WIRE_FEATURE_ANGLE_DEG) -> list:
    """실제 모서리(실루엣 경계 + 접힘선)만 남기고 평면 내부의 삼각분할
    대각선은 걸러낸다.

    메시의 모든 변을 그대로 그리면, 평평한 사각면 하나가 삼각형 여러
    개로 쪼개져 있을 때 그 내부 대각선까지 전부 선으로 나와 지저분해
    보인다 (스샷의 지그재그 패턴이 이 경우). 인접한 두 삼각형의 법선
    사이 각도(다이헤드럴 각도)를 계산해서, 각도가 거의 0(같은 평면)인
    변은 버리고 실제로 꺾이는 변이나 이웃 삼각형이 없는 경계 변만
    남기면 CAD 뷰어처럼 깔끔한 윤곽선이 된다.
    """
    v0 = verts_np[tris_np[:, 0]]
    v1 = verts_np[tris_np[:, 1]]
    v2 = verts_np[tris_np[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    lens[lens < 1e-12] = 1.0
    normals = normals / lens

    edge_map: dict = {}
    for ti, tri in enumerate(tris_np):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_map.setdefault(key, []).append(ti)

    cos_thresh = math.cos(math.radians(angle_deg))
    edges = []
    for key, tlist in edge_map.items():
        if len(tlist) != 2:
            edges.append(key)      # 이웃 삼각형이 1개(경계) 또는 3개 이상(비정상) → 항상 유지
            continue
        dot = float(np.clip(np.dot(normals[tlist[0]], normals[tlist[1]]), -1.0, 1.0))
        if dot < cos_thresh:        # 두 면 사이 각도가 충분히 크면(실제 모서리) 유지
            edges.append(key)
    return edges


def _mesh_wire_edges(mesh, max_tris: int = _WIRE_MAX_TRIS,
                      angle_deg: float = _WIRE_FEATURE_ANGLE_DEG):
    """물체 실루엣 + 접힘선만 남긴 깔끔한 윤곽선용 정점/엣지를 만든다."""
    wire_mesh = mesh
    if len(np.asarray(mesh.triangles)) > max_tris:
        wire_mesh = mesh.simplify_quadric_decimation(max_tris)
    verts_np = np.asarray(wire_mesh.vertices)
    tris_np  = np.asarray(wire_mesh.triangles)
    return verts_np, _feature_edges(verts_np, tris_np, angle_deg)


def _pcd_wire_edges(pcd, max_tris: int = _WIRE_MAX_TRIS,
                     angle_deg: float = _WIRE_FEATURE_ANGLE_DEG):
    """포인트클라우드는 볼록껍질(convex hull)로 대략적인 외곽 윤곽선을 만든다."""
    hull, _ = pcd.compute_convex_hull()
    if len(np.asarray(hull.triangles)) > max_tris:
        hull = hull.simplify_quadric_decimation(max_tris)
    verts_np = np.asarray(hull.vertices)
    tris_np  = np.asarray(hull.triangles)
    return verts_np, _feature_edges(verts_np, tris_np, angle_deg)


def _cyl_geometry():
    verts = (
        [(math.cos(i * math.pi / 6), math.sin(i * math.pi / 6), -1)
         for i in range(_N_CYL)]
        + [(math.cos(i * math.pi / 6), math.sin(i * math.pi / 6), 1)
           for i in range(_N_CYL)]
    )
    edges = (
        [(i, (i + 1) % _N_CYL) for i in range(_N_CYL)]
        + [(i + _N_CYL, (i + 1) % _N_CYL + _N_CYL) for i in range(_N_CYL)]
        + [(i, i + _N_CYL) for i in range(_N_CYL)]
    )
    tris = []
    for i in range(_N_CYL):
        a, b = i, (i + 1) % _N_CYL
        tris += [(a, b + _N_CYL, b), (a, a + _N_CYL, b + _N_CYL)]
    for i in range(1, _N_CYL - 1):
        tris.append((0, i, i + 1))
        tris.append((_N_CYL, _N_CYL + i + 1, _N_CYL + i))
    return verts, edges, tris


_CYL_VERTS, _CYL_EDGES, _CYL_TRIS = _cyl_geometry()

SHAPE_PRESETS = {
    "박스 (Box)":       (_BOX_VERTS,     _BOX_EDGES,     _BOX_TRIS),
    "원통 (Cylinder)":  (_CYL_VERTS,     _CYL_EDGES,     _CYL_TRIS),
    "브라켓 (Bracket)": (_BRACKET_VERTS, _BRACKET_EDGES, _BRACKET_TRIS),
}


def _project(verts, rx, ry, rz, scale, cx, cy):
    """Roll(Z) → Yaw(Y) → Pitch(X) 순 회전 후 등각투영."""
    cxr, sxr = math.cos(rx), math.sin(rx)
    cyr, syr = math.cos(ry), math.sin(ry)
    czr, szr = math.cos(rz), math.sin(rz)
    pts = []
    for x, y, z in verts:
        x1 = x * czr - y * szr;  y1 = x * szr + y * czr
        x2 = x1 * cyr + z * syr; z2 = -x1 * syr + z * cyr
        y3 = y1 * cxr - z2 * sxr; z3 = y1 * sxr + z2 * cxr
        pts.append((cx + x2 * scale, cy - y3 * scale, z3))
    return pts


# ══════════════════════════════════════════════════════════════════
# ModelViewer
# ══════════════════════════════════════════════════════════════════

class ModelViewer(QWidget):
    """소프트웨어 렌더링 3D CAD 뷰어.

    렌더링 파이프라인:
        1. _project()          — 3D → 2D 등각투영
        2. Painter's Algorithm — 삼각형 Z 평균 정렬 후 뒤부터 페인팅
        3. Lambert shading     — dot(법선, 광원) 으로 밝기 계산
        4. 와이어프레임 오버레이
        5. 십자선 + 우측 하단 XYZ 축 (위치 고정, 방향은 물체와 함께 회전)

    Signals:
        vertex_picked (float, float, float): 클릭한 꼭짓점의 실제 좌표 (m)
    """

    vertex_picked = pyqtSignal(float, float, float)
    PICK_RADIUS   = 18

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(380, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:{BG_CANVAS}; border:1px solid {BORDER_LT};")
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._verts_norm: list  = list(_BOX_VERTS)
        self._edges: list       = list(_BOX_EDGES)
        self._tris: list        = []
        self._scale_norm: float = 1.0
        self._unit_to_m:  float = 1.0
        self._rx = math.radians(-23)
        self._ry = math.radians(29)
        self._rz = 0.0
        self._picked_idx:    int          = -1
        self._pick_pos_norm: tuple | None = None
        self._wire_vertex_count: int      = 0

    # ── 공개 인터페이스 ──────────────────────────────────────────

    def set_shape_real(
        self,
        verts_real: list,
        edges: list,
        tris: list,
        scale_norm: float,
        unit_to_m: float = 1.0,
        wire_vertex_count: int = 0,
    ) -> None:
        self._verts_norm = [
            (x / scale_norm, y / scale_norm, z / scale_norm)
            for x, y, z in verts_real
        ]
        self._edges      = list(edges)
        self._tris       = list(tris)
        self._scale_norm = scale_norm
        self._unit_to_m  = unit_to_m
        # verts_real 앞부분 wire_vertex_count개는 윤곽선 전용 정점(외곽선을
        # 그리기 위한 저해상도 메시 정점)이라, 점구름 점으로는 중복해서
        # 찍지 않는다. (0이면 기존 프리셋 도형처럼 전부 점으로 표시)
        self._wire_vertex_count = wire_vertex_count
        self._picked_idx    = -1
        self._pick_pos_norm = None
        self.update()

    def set_pick_pos_mm(self, x_mm: float, y_mm: float, z_mm: float) -> None:
        """스핀박스 수동 입력 시 십자선 이동."""
        denom = self._scale_norm * self._unit_to_m
        if denom == 0:
            return
        self._pick_pos_norm = (
            x_mm / 1000.0 / denom,
            y_mm / 1000.0 / denom,
            z_mm / 1000.0 / denom,
        )
        self._picked_idx = -1
        self.update()

    def set_rotation(self, rx_deg, ry_deg, rz_deg=0.0) -> None:
        self._rx = math.radians(rx_deg)
        self._ry = math.radians(ry_deg)
        self._rz = math.radians(rz_deg)
        self.update()

    def get_rotation_deg(self) -> tuple:
        return (
            math.degrees(self._rx),
            math.degrees(self._ry),
            math.degrees(self._rz),
        )

    def get_picked_real_m(self) -> tuple | None:
        if self._picked_idx < 0:
            return None
        nx, ny, nz = self._verts_norm[self._picked_idx]
        d = self._scale_norm * self._unit_to_m
        return (nx * d, ny * d, nz * d)

    # ── 이벤트 ───────────────────────────────────────────────────

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        mx, my = e.position().x(), e.position().y()
        W, H   = self.width(), self.height()
        scale  = min(W, H) * 0.28
        pts    = _project(self._verts_norm, self._rx, self._ry, self._rz,
                          scale, W / 2, H / 2)
        best_idx, best_d = -1, float("inf")
        for i, (sx, sy, _) in enumerate(pts):
            d = math.hypot(sx - mx, sy - my)
            if d < best_d:
                best_d, best_idx = d, i
        if best_d > self.PICK_RADIUS:
            return
        self._picked_idx    = best_idx
        self._pick_pos_norm = self._verts_norm[best_idx]
        self.update()
        rc = self.get_picked_real_m()
        if rc:
            self.vertex_picked.emit(*rc)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H   = self.width(), self.height()
        scale  = min(W, H) * 0.28
        cx, cy = W / 2, H / 2

        p.fillRect(self.rect(), QColor(BG_CANVAS))
        pts = _project(self._verts_norm, self._rx, self._ry, self._rz,
                       scale, cx, cy)

        # 광원 벡터 (카메라 시점 좌상단 기준)
        Lx, Ly, Lz = -0.4, -0.7, 1.0
        Llen = math.sqrt(Lx*Lx + Ly*Ly + Lz*Lz)
        Lx, Ly, Lz = Lx/Llen, Ly/Llen, Lz/Llen

        # ── 면 렌더링 (Flat Shading + Painter's Algorithm) ───────
        if self._tris:
            tri_depths = sorted(
                [(-(pts[i][2]+pts[j][2]+pts[k][2])/3, ti)
                 for ti, (i, j, k) in enumerate(self._tris)]
            )
            for _, ti in tri_depths:
                i, j, k = self._tris[ti]
                ax, ay = pts[i][0], pts[i][1]
                bx, by = pts[j][0], pts[j][1]
                ckx, cky = pts[k][0], pts[k][1]

                v0 = self._verts_norm[i]
                v1 = self._verts_norm[j]
                v2 = self._verts_norm[k]
                ux = v1[0]-v0[0]; uy = v1[1]-v0[1]; uz = v1[2]-v0[2]
                wx = v2[0]-v0[0]; wy = v2[1]-v0[1]; wz = v2[2]-v0[2]
                nx = uy*wz-uz*wy; ny = uz*wx-ux*wz; nz = ux*wy-uy*wx
                nlen = math.sqrt(nx*nx+ny*ny+nz*nz)
                if nlen < 1e-10:
                    continue
                nx, ny, nz = nx/nlen, ny/nlen, nz/nlen

                dot  = nx*Lx + ny*Ly + nz*Lz
                back = dot < 0
                br   = 0.18 + 0.62 * abs(dot)

                if back:
                    r = int(30*br+20); g = int(50*br+20); b = int(80*br+30)
                else:
                    r = int(100*br+60); g = int(140*br+70); b = int(200*br+30)

                path = QPainterPath()
                path.moveTo(ax, ay)
                path.lineTo(bx, by)
                path.lineTo(ckx, cky)
                path.closeSubpath()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(min(r,255), min(g,255), min(b,255), 210))
                p.drawPath(path)

            # 와이어프레임 오버레이
            pen = QPen(QColor(40, 80, 160, 80), 0.6)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for i, j in self._edges:
                p.drawLine(int(pts[i][0]), int(pts[i][1]),
                           int(pts[j][0]), int(pts[j][1]))

        if self._tris:
            # ── 꼭짓점 점 (프리셋 더미 도형 — 면이 이미 불투명하게 채워져 있음) ──
            p.setPen(Qt.PenStyle.NoPen)
            for i, (sx, sy, _) in enumerate(pts):
                if i == self._picked_idx:
                    continue
                p.setBrush(QColor(255, 220, 50, 200))
                p.drawEllipse(int(sx)-3, int(sy)-3, 6, 6)
        else:
            # ── 점 + 윤곽선을 깊이순으로 함께 그려 뒷면이 비치지 않게 함 ──
            # 점을 먼저 다 그리고 선을 나중에 그리면(혹은 그 반대로 하면)
            # 뒷면 형상이 항상 앞면 위로 겹쳐 보이는 "투시" 현상이 생긴다.
            # 점과 엣지를 하나의 목록으로 합쳐 깊이순(먼 것→가까운 것)으로
            # 정렬한 뒤, 완전 불투명 색으로 그리면 가까운 쪽이 먼 쪽을
            # 제대로 덮어써서 뒷면이 비치지 않는다.
            draw_items = []   # (-깊이, 종류, 데이터)
            for i, (sx, sy, sz) in enumerate(pts):
                if i == self._picked_idx or i < self._wire_vertex_count:
                    continue
                draw_items.append((-sz, 0, (sx, sy)))
            for i, j in self._edges:
                z = (pts[i][2] + pts[j][2]) / 2
                draw_items.append((-z, 1, (i, j)))
            draw_items.sort(key=lambda it: it[0])

            r = 4
            for _, kind, data in draw_items:
                if kind == 0:
                    sx, sy = data
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(255, 220, 50, 255))   # 완전 불투명
                    p.drawEllipse(int(sx)-r, int(sy)-r, r*2, r*2)
                else:
                    i, j = data
                    pen = QPen(QColor(20, 60, 140, 255), 2.4)  # 완전 불투명
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    p.setPen(pen)
                    p.drawLine(int(pts[i][0]), int(pts[i][1]),
                               int(pts[j][0]), int(pts[j][1]))

        # ── 십자선 ───────────────────────────────────────────────
        if self._picked_idx >= 0:
            sx, sy = int(pts[self._picked_idx][0]), int(pts[self._picked_idx][1])
            self._draw_crosshair(p, sx, sy)
        elif self._pick_pos_norm is not None:
            pp = _project([self._pick_pos_norm], self._rx, self._ry, self._rz,
                          scale, cx, cy)
            self._draw_crosshair(p, int(pp[0][0]), int(pp[0][1]))

        # ── 우측 하단 XYZ 축 (위치 고정 · 방향은 물체 회전에 따라감) ──
        self._draw_axes_fixed(p, W-62, H-62, 44)

        # ── 가이드 텍스트 ────────────────────────────────────────
        p.setPen(QColor(TEXT_DIM))
        p.setFont(QFont("sans-serif", 9))
        has_pick = self._picked_idx >= 0 or self._pick_pos_norm is not None
        if not has_pick:
            guide = "꼭짓점을 클릭하면 픽포인트로 설정됩니다"
        elif self._picked_idx >= 0:
            rc    = self.get_picked_real_m()
            guide = f"선택(꼭짓점):  X={rc[0]*1000:.2f}  Y={rc[1]*1000:.2f}  Z={rc[2]*1000:.2f}  mm"
        else:
            nx, ny, nz = self._pick_pos_norm
            d     = self._scale_norm * self._unit_to_m
            guide = (f"수동 지정:  X={nx*d*1000:.2f}  "
                     f"Y={ny*d*1000:.2f}  Z={nz*d*1000:.2f}  mm")
        p.drawText(8, 18, guide)
        p.end()

    def _draw_crosshair(self, p: QPainter, sx: int, sy: int) -> None:
        r = 10
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(DANGER), 2))
        p.drawEllipse(sx-r, sy-r, r*2, r*2)
        p.setPen(QPen(QColor(DANGER), 1.5))
        p.drawLine(sx-r-6, sy, sx+r+6, sy)
        p.drawLine(sx, sy-r-6, sx, sy+r+6)
        p.setPen(QColor(DANGER))
        p.setFont(QFont("sans-serif", 9, QFont.Weight.Bold))
        p.drawText(sx+r+4, sy-4, "Pick")

    def _draw_axes_fixed(self, p: QPainter, ox, oy, length) -> None:
        """위치는 화면 우측 하단에 고정하되, 방향은 물체와 같은 회전을
        적용해서 지금 보고 있는 물체의 X/Y/Z가 어느 쪽인지 알 수 있게 한다.
        """
        proj = _project(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
            self._rx, self._ry, self._rz, length, 0.0, 0.0,
        )
        o = proj[0]
        axes = {
            "X": (proj[1], QColor(220, 60, 60)),
            "Y": (proj[2], QColor(60, 180, 60)),
            "Z": (proj[3], QColor(60, 120, 220)),
        }
        for lbl, (pt, col) in axes.items():
            ex, ey = ox + (pt[0] - o[0]), oy + (pt[1] - o[1])
            pen = QPen(col, 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(int(ox), int(oy), int(ex), int(ey))
            p.setFont(QFont("sans-serif", 8, QFont.Weight.Bold))
            p.setPen(col)
            p.drawText(int(ex)+2, int(ey)+4, lbl)


# ══════════════════════════════════════════════════════════════════
# PickPointPage
# ══════════════════════════════════════════════════════════════════

class PickPointPage(QWidget):
    """Pick Point 탭 — CAD 파일 로드 / 픽포인트 지정 / JSON 저장."""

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
        bh.setSpacing(8)
        title_lbl = QLabel("Pick Point  설정")
        title_lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:600;")
        bh.addWidget(title_lbl)
        bh.addStretch()
        self._status_lbl = QLabel("CAD 파일을 불러오거나 더미 형상을 선택하세요.")
        self._status_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:10px;")
        bh.addWidget(self._status_lbl)
        root.addWidget(bar)

        # 분할: 뷰어(좌) + 설정 패널(우)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        splitter.setStyleSheet(f"QSplitter::handle {{ background:{BORDER_LT}; }}")

        self.viewer = ModelViewer()
        self.viewer.vertex_picked.connect(self._on_vertex_picked)
        splitter.addWidget(self.viewer)

        # 원본 캐시 (축 매핑 실시간 재적용용)
        self._raw_verts: list  = []
        self._raw_edges: list  = []
        self._raw_tris:  list  = []
        self._raw_scale: float = 1.0
        self._raw_unit:  float = 1.0
        self._raw_wire_count: int = 0
        self.cad_path: str | None = None

        panel  = QScrollArea()
        panel.setWidgetResizable(True)
        panel.setFixedWidth(320)
        panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel.setStyleSheet(
            f"QScrollArea {{ border:none; background:{BG_SIDE}; }}"
            f"QScrollBar:vertical {{ background:{BG_APP}; width:5px; border:none; }}"
            f"QScrollBar::handle:vertical {{ background:{BORDER_LT}; border-radius:2px; }}"
        )
        inner = QWidget()
        inner.setStyleSheet(f"background:{BG_SIDE};")
        pv = QVBoxLayout(inner)
        pv.setContentsMargins(14, 14, 14, 14)
        pv.setSpacing(14)
        fs = field_style()
        gs = group_style()

        # ── CAD 파일 ──────────────────────────────────────────────
        grp_cad = QGroupBox("CAD 파일")
        grp_cad.setStyleSheet(gs)
        cv = QVBoxLayout(grp_cad)
        cv.setContentsMargins(12, 14, 12, 12)
        cv.setSpacing(8)
        cv.addWidget(self._slbl("더미 형상 (테스트용)"))
        self._shape_combo = QComboBox()
        self._shape_combo.addItems(list(SHAPE_PRESETS.keys()))
        self._shape_combo.setStyleSheet(fs)
        self._shape_combo.currentTextChanged.connect(self._on_shape_changed)
        cv.addWidget(self._shape_combo)

        unit_row = QWidget()
        unit_row.setStyleSheet("background:transparent;")
        uh = QHBoxLayout(unit_row)
        uh.setContentsMargins(0, 0, 0, 0)
        uh.setSpacing(6)
        unit_lbl = QLabel("파일 단위:")
        unit_lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px;")
        self._unit_combo = QComboBox()
        self._unit_combo.addItems(["mm  (밀리미터)", "m  (미터)", "cm  (센티미터)"])
        self._unit_combo.setStyleSheet(fs)
        uh.addWidget(unit_lbl)
        uh.addWidget(self._unit_combo)
        uh.addStretch()
        cv.addWidget(unit_row)

        btn_cad = apply_btn("CAD 파일 불러오기  (.ply / .stl / .obj)", BRAND)
        btn_cad.clicked.connect(self._on_load_cad)
        cv.addWidget(btn_cad)

        self._cad_lbl = QLabel("불러온 파일: 없음")
        self._cad_lbl.setStyleSheet(f"color:{TEXT_DIM}; font-size:9px;")
        self._cad_lbl.setWordWrap(True)
        cv.addWidget(self._cad_lbl)
        pv.addWidget(grp_cad)

        # ── 좌표축 매핑 ───────────────────────────────────────────
        grp_axis = QGroupBox("좌표축 매핑  (CAD → 카메라)")
        grp_axis.setStyleSheet(gs)
        av = QVBoxLayout(grp_axis)
        av.setContentsMargins(12, 14, 12, 12)
        av.setSpacing(8)
        axis_hint = QLabel(
            "CAD 파일의 X/Y/Z 축이 카메라 좌표계와 다를 때 설정하세요."
        )
        axis_hint.setStyleSheet(f"color:{TEXT_DIM}; font-size:9px;")
        axis_hint.setWordWrap(True)
        av.addWidget(axis_hint)

        AXIS_OPTIONS = ["+X", "+Y", "+Z", "-X", "-Y", "-Z"]
        af = QFormLayout()
        af.setSpacing(8)
        af.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        def _axis_combo(default):
            c = QComboBox()
            c.addItems(AXIS_OPTIONS)
            c.setCurrentText(default)
            c.setStyleSheet(fs)
            c.setFixedWidth(70)
            return c

        self._ax_x = _axis_combo("+X")
        self._ax_y = _axis_combo("+Y")
        self._ax_z = _axis_combo("+Z")
        for combo in (self._ax_x, self._ax_y, self._ax_z):
            combo.currentTextChanged.connect(self._on_axis_changed)

        def _combo_row(combo, tip):
            w = QWidget()
            w.setStyleSheet("background:transparent;")
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            h.addWidget(combo)
            t = QLabel(tip)
            t.setStyleSheet(f"color:{TEXT_DIM}; font-size:9px;")
            h.addWidget(t)
            h.addStretch()
            return w

        af.addRow(self._plbl("Cam X ←"), _combo_row(self._ax_x, "카메라 X"))
        af.addRow(self._plbl("Cam Y ←"), _combo_row(self._ax_y, "카메라 Y"))
        af.addRow(self._plbl("Cam Z ←"), _combo_row(self._ax_z, "카메라 Z (깊이)"))
        av.addLayout(af)

        # 프리셋 버튼
        preset_row = QWidget()
        preset_row.setStyleSheet("background:transparent;")
        prh = QHBoxLayout(preset_row)
        prh.setContentsMargins(0, 4, 0, 0)
        prh.setSpacing(4)
        prh.addWidget(QLabel("프리셋:"))
        for name, px, py, pz in [
            ("기본",  "+X", "+Y", "+Z"),
            ("Y↑Z↓", "+X", "-Z", "+Y"),
            ("X↔Y",  "+Y", "+X", "+Z"),
            ("Z↑",   "+X", "+Z", "-Y"),
        ]:
            b = self._preset_btn(name, px, py, pz)
            prh.addWidget(b)
        prh.addStretch()
        av.addWidget(preset_row)
        pv.addWidget(grp_axis)

        # ── 회전 슬라이더 ─────────────────────────────────────────
        grp_rot = QGroupBox("물체 방향 설정")
        grp_rot.setStyleSheet(gs)
        rl = QFormLayout(grp_rot)
        rl.setContentsMargins(12, 14, 12, 12)
        rl.setSpacing(10)
        rl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._sl_rx, self._lbl_rx = self._make_slider(-180, 180, -23)
        self._sl_ry, self._lbl_ry = self._make_slider(-180, 180, 29)
        self._sl_rz, self._lbl_rz = self._make_slider(-180, 180, 0)
        for sl in (self._sl_rx, self._sl_ry, self._sl_rz):
            sl.valueChanged.connect(self._on_rotation_changed)
        for sp in (self._lbl_rx, self._lbl_ry, self._lbl_rz):
            sp.valueChanged.connect(self._on_rotation_changed)

        rl.addRow(self._plbl("Pitch (X)"), self._slider_row(self._sl_rx, self._lbl_rx))
        rl.addRow(self._plbl("Yaw   (Y)"), self._slider_row(self._sl_ry, self._lbl_ry))
        rl.addRow(self._plbl("Roll  (Z)"), self._slider_row(self._sl_rz, self._lbl_rz))
        btn_reset_view = apply_btn("뷰 초기화", TEXT_SEC)
        btn_reset_view.clicked.connect(self._on_reset_view)
        rl.addRow("", btn_reset_view)
        pv.addWidget(grp_rot)

        # ── CAD_PICK_LOCAL ─────────────────────────────────────────
        grp_local = QGroupBox("CAD_PICK_LOCAL  (클릭 또는 직접 입력)")
        grp_local.setStyleSheet(gs)
        lv = QVBoxLayout(grp_local)
        lv.setContentsMargins(12, 14, 12, 12)
        lv.setSpacing(6)
        hint = QLabel("뷰어에서 꼭짓점 클릭 또는 직접 입력 (단위: mm, 저장 시 m 변환)")
        hint.setStyleSheet(f"color:{TEXT_DIM}; font-size:9px;")
        hint.setWordWrap(True)
        lv.addWidget(hint)

        def _mspin(val=0.0):
            w = QDoubleSpinBox()
            w.setRange(-100_000.0, 100_000.0)
            w.setValue(val)
            w.setSuffix("  mm")
            w.setDecimals(2)
            w.setStyleSheet(fs)
            w.setMinimumWidth(130)
            return w

        fl = QFormLayout()
        fl.setSpacing(10)
        fl.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._sp_lx = _mspin()
        self._sp_ly = _mspin()
        self._sp_lz = _mspin()
        fl.addRow(self._plbl("X"), self._sp_lx)
        fl.addRow(self._plbl("Y"), self._sp_ly)
        fl.addRow(self._plbl("Z"), self._sp_lz)
        lv.addLayout(fl)

        self._local_disp = QLabel("CAD_PICK_LOCAL = [0.0000, 0.0000, 0.0000, 1.0]  m")
        self._local_disp.setStyleSheet(
            f"color:{BRAND}; font-size:9px; font-weight:600;"
            " font-family:monospace; padding-top:4px;"
        )
        self._local_disp.setWordWrap(True)
        lv.addWidget(self._local_disp)

        for sp in (self._sp_lx, self._sp_ly, self._sp_lz):
            sp.valueChanged.connect(self._on_local_changed)
        pv.addWidget(grp_local)

        # ── PICK_OFFSET ────────────────────────────────────────────
        grp_off = QGroupBox("PICK_OFFSET  (추가 미세 조정)")
        grp_off.setStyleSheet(gs)
        of = QFormLayout(grp_off)
        of.setContentsMargins(12, 14, 12, 12)
        of.setSpacing(10)
        of.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        def _ospin(val=0.0):
            w = QDoubleSpinBox()
            w.setRange(-500.0, 500.0)
            w.setValue(val)
            w.setSuffix("  mm")
            w.setDecimals(1)
            w.setStyleSheet(fs)
            w.setMinimumWidth(130)
            return w

        self._sp_ox = _ospin(0.0)
        self._sp_oy = _ospin(0.0)
        self._sp_oz = _ospin(30.0)
        of.addRow(self._plbl("X offset"), self._sp_ox)
        of.addRow(self._plbl("Y offset"), self._sp_oy)
        of.addRow(self._plbl("Z offset"), self._sp_oz)
        off_hint = QLabel("PICK_OFFSET_X/Y/Z_MM — 그리퍼 TCP 보정용")
        off_hint.setStyleSheet(f"color:{TEXT_DIM}; font-size:9px;")
        off_hint.setWordWrap(True)
        of.addRow("", off_hint)
        pv.addWidget(grp_off)

        btn_save = apply_btn("픽포인트 저장  (JSON)", BRAND)
        btn_save.clicked.connect(self._on_save)
        pv.addWidget(btn_save)
        pv.addStretch()

        panel.setWidget(inner)
        splitter.addWidget(panel)
        splitter.setSizes([640, 320])
        root.addWidget(splitter, stretch=1)

        self._on_shape_changed(self._shape_combo.currentText())
        self._on_rotation_changed()

    # ── 설정 get / set ────────────────────────────────────────────

    def get_config(self) -> dict:
        rx_d, ry_d, rz_d = self.viewer.get_rotation_deg()
        x_m = self._sp_lx.value() / 1000
        y_m = self._sp_ly.value() / 1000
        z_m = self._sp_lz.value() / 1000
        return {
            "CAD_PICK_LOCAL":  [round(x_m, 6), round(y_m, 6), round(z_m, 6), 1.0],
            "PICK_OFFSET_X_MM": round(self._sp_ox.value(), 2),
            "PICK_OFFSET_Y_MM": round(self._sp_oy.value(), 2),
            "PICK_OFFSET_Z_MM": round(self._sp_oz.value(), 2),
            "cad_path":        self.cad_path,
        }

    def set_config(self, cfg: dict) -> None:
        if not cfg:
            return
        cad_path = cfg.get("cad_path")
        if cad_path and os.path.exists(cad_path):
            self._load_cad_from_path(cad_path)
        for k, sp in [("PICK_OFFSET_X_MM", self._sp_ox),
                      ("PICK_OFFSET_Y_MM", self._sp_oy),
                      ("PICK_OFFSET_Z_MM", self._sp_oz)]:
            if k in cfg:
                sp.setValue(cfg[k])
        pick = cfg.get("CAD_PICK_LOCAL")
        if pick and len(pick) >= 3:
            x_mm, y_mm, z_mm = pick[0]*1000, pick[1]*1000, pick[2]*1000
            for sp, v in zip((self._sp_lx, self._sp_ly, self._sp_lz),
                             (x_mm, y_mm, z_mm)):
                sp.blockSignals(True)
                sp.setValue(v)
                sp.blockSignals(False)
            self._refresh_local_disp(x_mm, y_mm, z_mm)
            self.viewer.set_pick_pos_mm(x_mm, y_mm, z_mm)

    # ── 슬롯 ─────────────────────────────────────────────────────

    def _on_shape_changed(self, name: str) -> None:
        verts, edges, tris = SHAPE_PRESETS.get(name, SHAPE_PRESETS["박스 (Box)"])
        self.viewer.set_shape_real(verts, edges, tris, 1.0, 1.0)
        self._status_lbl.setText(f"더미 형상: {name}  ·  꼭짓점을 클릭해 픽포인트를 지정하세요.")
        self._cad_lbl.setText("불러온 파일: 없음")

    def _on_load_cad(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "CAD 파일 선택", "",
            "Mesh/PointCloud (*.ply *.stl *.obj);;모든 파일 (*)"
        )
        if path:
            self._load_cad_from_path(path)

    def _load_cad_from_path(self, path: str) -> None:
        fname = os.path.basename(path)
        self._status_lbl.setText(f"'{fname}'  읽는 중...")
        QApplication.processEvents()
        try:
            import open3d as o3d

            unit_text = self._unit_combo.currentText()
            unit_to_m = {"mm": 0.001, "m": 1.0, "cm": 0.01}.get(
                unit_text[:2].strip(), 0.001
            )
            ext = os.path.splitext(path)[1].lower()

            if ext == ".ply":
                mesh     = o3d.io.read_triangle_mesh(path)
                geo_type = "mesh" if len(mesh.triangles) > 0 else "pcd"
                if geo_type == "pcd":
                    pcd = o3d.io.read_point_cloud(path)
            elif ext in (".stl", ".obj"):
                mesh     = o3d.io.read_triangle_mesh(path)
                geo_type = "mesh"
            else:
                raise ValueError(f"지원하지 않는 형식: {ext}")

            if geo_type == "mesh":
                verts_np = np.asarray(mesh.vertices)
                if len(verts_np) == 0:
                    raise ValueError("꼭짓점이 없습니다.")
                center     = verts_np.mean(axis=0)
                scale_norm = float(np.abs(verts_np - center).max()) or 1.0

                # 균일 격자 포인트클라우드로 재구성 (실제 ICP 파이프라인과 동일 방식)
                grid_pts   = _mesh_to_grid_points(mesh)
                grid_pts_c = grid_pts - center

                # 저해상도 와이어프레임으로 윤곽선 추가 (색만 있으면 실루엣이 안 보이므로)
                wire_verts_np, wire_edges = _mesh_wire_edges(mesh)
                wire_verts_c = wire_verts_np - center
                wire_count   = len(wire_verts_c)

                verts_real = [tuple(v) for v in wire_verts_c] + [tuple(v) for v in grid_pts_c]
                edges      = wire_edges   # wire 정점이 배열 앞부분이므로 인덱스 그대로 사용
                tris_list  = []           # 삼각형 채우기 없음 → 점 + 윤곽선만 렌더링
                size_mm    = scale_norm * unit_to_m * 1000
                info = (f"격자 포인트 {len(grid_pts_c):,}개 + 윤곽선 {wire_count:,}점"
                        f"  (원본 정점 {len(verts_np):,})  |  최대 반경 {size_mm:.1f} mm")
            else:
                pts_np = np.asarray(pcd.points)
                if len(pts_np) == 0:
                    raise ValueError("포인트가 없습니다.")
                center     = pts_np.mean(axis=0)
                scale_norm = float(np.abs(pts_np - center).max()) or 1.0

                pcd_n = o3d.geometry.PointCloud()
                pcd_n.points = o3d.utility.Vector3dVector(pts_np - center)
                grid_pts_c = _pcd_to_grid_points(pcd_n)

                # 포인트클라우드는 볼록껍질로 대략적인 윤곽선을 만들어 겹쳐 그린다
                wire_verts_np, wire_edges = _pcd_wire_edges(pcd_n)
                wire_count = len(wire_verts_np)

                verts_real = [tuple(v) for v in wire_verts_np] + [tuple(v) for v in grid_pts_c]
                edges      = wire_edges
                tris_list  = []
                size_mm    = scale_norm * unit_to_m * 1000
                info = (f"격자 포인트 {len(grid_pts_c):,}개 + 윤곽선(볼록껍질) {wire_count:,}점"
                        f"  (원본 포인트 {len(pts_np):,})  |  최대 반경 {size_mm:.1f} mm")

            self._raw_verts = verts_real
            self._raw_edges = edges
            self._raw_tris  = tris_list
            self._raw_scale = scale_norm
            self._raw_unit  = unit_to_m
            self._raw_wire_count = wire_count
            self.cad_path   = path

            remapped = self._remap_verts(verts_real)
            self.viewer.set_shape_real(
                remapped, edges, tris_list, scale_norm, unit_to_m,
                wire_vertex_count=wire_count,
            )
            self._cad_lbl.setText(f"파일: {fname}  [{unit_text[:2].strip()}]")
            self._status_lbl.setText(info + "  ·  꼭짓점 클릭으로 픽포인트 지정")
            self._shape_combo.blockSignals(True)
            self._shape_combo.setCurrentIndex(-1)
            self._shape_combo.blockSignals(False)

        except ImportError:
            self._status_lbl.setText("open3d 미설치 — pip install open3d")
        except Exception as e:
            self._status_lbl.setText(f"로드 실패: {e}")
            self._cad_lbl.setText(f"오류: {fname}")

    def _on_axis_changed(self) -> None:
        if not self._raw_verts:
            return
        remapped = self._remap_verts(self._raw_verts)
        self.viewer.set_shape_real(
            remapped, self._raw_edges, self._raw_tris,
            self._raw_scale, self._raw_unit,
            wire_vertex_count=self._raw_wire_count,
        )

    def _remap_verts(self, verts: list) -> list:
        axis_map = {
            "+X":(0,1), "+Y":(1,1), "+Z":(2,1),
            "-X":(0,-1),"-Y":(1,-1),"-Z":(2,-1),
        }
        xi, xs = axis_map.get(self._ax_x.currentText(), (0, 1))
        yi, ys = axis_map.get(self._ax_y.currentText(), (1, 1))
        zi, zs = axis_map.get(self._ax_z.currentText(), (2, 1))
        return [(v[xi]*xs, v[yi]*ys, v[zi]*zs) for v in verts]

    def _on_rotation_changed(self) -> None:
        rx = self._sl_rx.value()
        ry = self._sl_ry.value()
        rz = self._sl_rz.value()
        for sl, sp, v in [
            (self._sl_rx, self._lbl_rx, rx),
            (self._sl_ry, self._lbl_ry, ry),
            (self._sl_rz, self._lbl_rz, rz),
        ]:
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self.viewer.set_rotation(rx, ry, rz)

    def _on_reset_view(self) -> None:
        self._sl_rx.setValue(-23)
        self._sl_ry.setValue(29)
        self._sl_rz.setValue(0)

    def _on_vertex_picked(self, x_m, y_m, z_m) -> None:
        x_mm, y_mm, z_mm = x_m*1000, y_m*1000, z_m*1000
        for sp, v in zip((self._sp_lx, self._sp_ly, self._sp_lz),
                         (x_mm, y_mm, z_mm)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self._refresh_local_disp(x_mm, y_mm, z_mm)
        self._status_lbl.setText(
            f"픽포인트 지정:  [{x_mm:.2f},  {y_mm:.2f},  {z_mm:.2f}]  mm"
        )

    def _on_local_changed(self) -> None:
        x_mm = self._sp_lx.value()
        y_mm = self._sp_ly.value()
        z_mm = self._sp_lz.value()
        self.viewer.set_pick_pos_mm(x_mm, y_mm, z_mm)
        self._refresh_local_disp(x_mm, y_mm, z_mm)

    def _refresh_local_disp(self, x_mm, y_mm, z_mm) -> None:
        x_m, y_m, z_m = x_mm/1000, y_mm/1000, z_mm/1000
        self._local_disp.setText(
            f"CAD_PICK_LOCAL = [{x_m:.4f}, {y_m:.4f}, {z_m:.4f}, 1.0]  m"
        )

    def _on_save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "픽포인트 저장", "pickpoint.json", "JSON (*.json)"
        )
        if not path:
            return
        rx_d, ry_d, rz_d = self.viewer.get_rotation_deg()
        x_m, y_m, z_m = (
            self._sp_lx.value()/1000,
            self._sp_ly.value()/1000,
            self._sp_lz.value()/1000,
        )
        data = {
            "CAD_PICK_LOCAL":  [round(x_m, 6), round(y_m, 6), round(z_m, 6), 1.0],
            "PICK_OFFSET_X_MM": round(self._sp_ox.value(), 2),
            "PICK_OFFSET_Y_MM": round(self._sp_oy.value(), 2),
            "PICK_OFFSET_Z_MM": round(self._sp_oz.value(), 2),
            "view": {
                "pitch_deg": round(rx_d, 1),
                "yaw_deg":   round(ry_d, 1),
                "roll_deg":  round(rz_d, 1),
                "cad_file":  self._cad_lbl.text(),
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        self._status_lbl.setText(f"저장 완료:  {os.path.basename(path)}")

    # ── 위젯 헬퍼 ────────────────────────────────────────────────

    def _preset_btn(self, name, px, py, pz):
        b = self.__class__._make_preset_btn(name)
        b.clicked.connect(lambda _, x=px, y=py, z=pz:
                          self._apply_axis_preset(x, y, z))
        return b

    @staticmethod
    def _make_preset_btn(name: str):
        from PyQt6.QtWidgets import QPushButton
        b = QPushButton(name)
        b.setFixedHeight(22)
        b.setStyleSheet(f"""
            QPushButton {{
                background:{BG_BTN}; color:{TEXT_SEC};
                border:1px solid {BORDER_LT}; border-radius:3px;
                font-size:9px; padding:0 6px;
            }}
            QPushButton:hover {{
                background:{BG_HOVER}; color:{BRAND};
                border-color:{BRAND};
            }}
        """)
        return b

    def _apply_axis_preset(self, px, py, pz) -> None:
        for combo, val in zip((self._ax_x, self._ax_y, self._ax_z), (px, py, pz)):
            combo.blockSignals(True)
            combo.setCurrentText(val)
            combo.blockSignals(False)
        self._on_axis_changed()

    @staticmethod
    def _make_slider(lo, hi, val):
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        sl.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                height:4px; background:{BORDER_LT}; border-radius:2px;
            }}
            QSlider::handle:horizontal {{
                width:14px; height:14px; margin:-5px 0;
                background:{BRAND}; border-radius:7px;
            }}
            QSlider::sub-page:horizontal {{
                background:{BRAND}; border-radius:2px;
            }}
        """)
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(val)
        sp.setSuffix("°")
        sp.setFixedWidth(62)
        sp.setStyleSheet(f"""
            QSpinBox {{
                background:{BG_WHITE}; color:{TEXT_PRI};
                border:1px solid {BORDER_LT}; border-radius:4px;
                padding:2px 4px; font-size:10px;
            }}
            QSpinBox:focus {{ border-color:{BRAND}; }}
            QSpinBox::up-button, QSpinBox::down-button {{
                width:14px; border:none; background:{BG_BTN};
            }}
        """)
        sl.valueChanged.connect(
            lambda v: (sp.blockSignals(True), sp.setValue(v), sp.blockSignals(False))
        )
        sp.valueChanged.connect(
            lambda v: (sl.blockSignals(True), sl.setValue(v), sl.blockSignals(False))
        )
        return sl, sp

    @staticmethod
    def _slider_row(sl, sp) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        h.addWidget(sl)
        h.addWidget(sp)
        return w

    @staticmethod
    def _slbl(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px;")
        return l

    @staticmethod
    def _plbl(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(f"color:{TEXT_PRI}; font-size:10px; font-weight:600;")
        l.setFixedWidth(74)
        return l