"""
config_mapper.py — UI 설정 dict → src.camera.create_camera() 백엔드 dict 변환.

순수 함수만 있습니다. PyQt6 의존 없음 → 단독 단위 테스트 가능.

지원 카메라:
    - Orbbec Femto Bolt   (pyorbbecsdk2)
    - LUCID Helios2 ToF   (arena_api)
"""

from __future__ import annotations

# ── Femto Bolt: 유효한 (width, height) → fps 매핑 ─────────────────
# 출처: OrbbecSDK v2 공식 문서 및 config_femto_bolt.yaml
FEMTO_VALID_PROFILES: dict[tuple[int, int], int] = {
    (640,  576): 30,   # NFOV Unbinned  — 기본값, 0.5~3.86 m
    (320,  288): 30,   # NFOV 2x2 Binned — 0.5~5.46 m
    (512,  512): 30,   # WFOV Binned    — 0.25~2.5 m
    (1024, 1024): 15,  # WFOV Unbinned  — 0.25~2.5 m
}

# ── Helios2: 노출시간 μs → SDK 선택자 문자열 ─────────────────────
HELIOS_EXPOSURE_TABLE: list[tuple[float, str]] = [
    (62.5,  "Exp62_5Us"),
    (250.0, "Exp250Us"),
    (1000.0,"Exp1000Us"),
]

# ── Helios2: 동작 거리 모드 선택지 (mm) ───────────────────────────
HELIOS_DISTANCE_TABLE: list[int] = [1500, 3000, 4000, 5000, 6000]


def map_ui_camera_config_to_backend(ui_cfg: dict) -> dict:
    """CameraPage.get_config() 결과 → create_camera() 가 받는 dict 로 변환.

    Args:
        ui_cfg: CameraPage.get_config() 반환값.
                예) {"camera": {"model": "Orbbec Femto Bolt",
                                "resolution": "640×576", ...}}

    Returns:
        create_camera() 에 전달할 backend dict.

    Raises:
        ValueError: 지원하지 않는 카메라 모델인 경우.
    """
    cam          = ui_cfg.get("camera", {})
    model        = cam.get("model", "")
    depth_min    = float(cam.get("depth_min_mm", 300))
    depth_max    = float(cam.get("depth_max_mm", 1500))
    resolution   = cam.get("resolution", "")
    exposure_us  = float(cam.get("exposure_us", 250))

    if model == "Orbbec Femto Bolt":
        return _map_femto_bolt(resolution, depth_min, depth_max)

    if model == "LUCID Helios2 (ToF)":
        return _map_helios2(exposure_us, depth_min, depth_max)

    raise ValueError(
        f"'{model}' 은(는) 아직 src/camera 백엔드에 구현되지 않았습니다.\n"
        f"현재 지원: Orbbec Femto Bolt, LUCID Helios2 (ToF)"
    )


# ── 내부 헬퍼 ─────────────────────────────────────────────────────

def _map_femto_bolt(
    resolution: str,
    depth_min: float,
    depth_max: float,
) -> dict:
    w, h = 640, 576   # 기본값 (NFOV Unbinned)
    if "×" in resolution:
        try:
            rw, rh = (int(v) for v in resolution.split("×"))
            if (rw, rh) in FEMTO_VALID_PROFILES:
                w, h = rw, rh
        except ValueError:
            pass   # 파싱 실패 시 기본값 유지

    return {
        "type":               "femto_bolt",
        "serial":             None,
        "depth_width":        w,
        "depth_height":       h,
        "fps":                FEMTO_VALID_PROFILES.get((w, h), 15),
        "capture_timeout_ms": 2000,
        "warmup_frames":      3,
        "valid_z_range_mm":   [depth_min, depth_max],
    }


def _map_helios2(
    exposure_us: float,
    depth_min: float,
    depth_max: float,
) -> dict:
    # 가장 가까운 노출 시간 선택자 선택
    exposure_sel = min(
        HELIOS_EXPOSURE_TABLE,
        key=lambda t: abs(t[0] - exposure_us)
    )[1]

    # 가장 가까운 거리 모드 선택
    nearest_dist = min(
        HELIOS_DISTANCE_TABLE,
        key=lambda d: abs(d - depth_max)
    )

    return {
        "type":                    "lucid_helios",
        "serial":                  None,
        "pixel_format":            "Coord3D_ABCY16",
        "exposure_time_selector":  exposure_sel,
        "operating_mode":          f"Distance{nearest_dist}mm",
        "connect_timeout_ms":      5000,
        "capture_timeout_ms":      2000,
        "valid_z_range_mm":        [depth_min, depth_max],
    }
