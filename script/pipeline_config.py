"""
pipeline_config.py — PipelineConfig dataclass.

UI에서 수집한 모든 파라미터를 하나의 구조체로 묶어
VisionEngine / TcpServer 에 주입합니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    # ── 카메라 ────────────────────────────────────────────────────
    # src.camera.create_camera() 에 그대로 전달되는 dict.
    # config_mapper.map_ui_camera_config_to_backend() 결과를 넣으면 됩니다.
    camera_cfg: dict = field(default_factory=dict)
    warmup_frames: int = 3

    # ── RTMDet ────────────────────────────────────────────────────
    rtmdet_config:     Path = None
    rtmdet_checkpoint: Path = None
    device: str = "cuda:0"
    score_threshold:       float = 0.30
    mask_iou_threshold:    float = 0.60   # 중복 검출 제거 IoU 임계값
    min_points_per_instance: int = 100    # 이보다 적으면 ICP 시도 안 함

    # ── CAD / ICP ─────────────────────────────────────────────────
    cad_path:         Path  = None
    cad_sample_points: int  = 20_000
    voxel_size_cad:   float = 0.002       # m
    voxel_size_scene: float = 0.003       # m
    outlier_nb_neighbors: int   = 20
    outlier_std_ratio:    float = 1.5
    icp_stages: list = field(default_factory=lambda: [
        {"max_dist": 0.020, "max_iter": 100},
        {"max_dist": 0.010, "max_iter": 100},
        {"max_dist": 0.005, "max_iter": 100},
    ])
    icp_fitness_threshold: float = 0.50
    xyz_max_m:             float = 2.0    # 정합 결과 유효 범위 (m)
    cad_axis_correction_deg: tuple = (-90.0, 90.0, 90.0)

    # ── 포인트클라우드 저장 여부 ──────────────────────────────────
    # True면 매 프레임 PLY 저장 (검출 성공 시 *_colored.ply, 실패 시 *_point.ply)
    save_pointcloud: bool = True

    # ── 픽포인트 ──────────────────────────────────────────────────
    # CAD 로컬좌표계, m 단위 동차좌표 [x, y, z, 1.0]
    cad_pick_local: tuple = (0.0, -0.100, 0.031, 1.0)
    # 그리퍼 TCP 보정 오프셋 (mm)
    pick_offset_mm: tuple = (-5.0, 0.0, 0.0)

    # ── ICP 병렬화 ────────────────────────────────────────────────
    max_icp_workers: int = 4   # ThreadPoolExecutor 최대 스레드 수

    # ── TCP 서버 ──────────────────────────────────────────────────
    tcp_host: str = "0.0.0.0"
    tcp_port: int = 29999

    # ── 출력 경로 ─────────────────────────────────────────────────
    out_dir: Path = field(
        default_factory=lambda: Path("data/captures/live")
    )