"""
vision_engine.py — 비전 파이프라인 전담 QThread.

[2순위 개선] ICP 병렬화 + TCP/UI 로직 분리.

책임:
    캡쳐 → RTMDet 추론 → Mask NMS → ICP 병렬 정합 → 픽포인트 계산
    → result_ready 시그널 발행

책임 없음:
    TCP I/O, Qt UI 업데이트, 파일 저장 경로 결정
    (→ TcpServer / SignalBridge 가 담당)

ICP 병렬화 근거:
    - 인스턴스별 ICP 는 서로 독립적 → 병렬화 자연스러움.
    - open3d registration_icp 는 C++ 내부 루프로 GIL 해제
      → ThreadPoolExecutor 로 실질적 병렬화 가능.
    - Ryzen 9 9900X (24 스레드) 환경 기준:
      직렬 ~300ms × N개 → 병렬 ~300ms (N개 동시)
"""

from __future__ import annotations

import json
import queue
import time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from camera_session import CameraSession
from pipeline_config import PipelineConfig


# ── 인스턴스 오버레이 색상 팔레트 (BGR) ──────────────────────────
_PALETTE_BGR = np.array([
    [50,  50,  255],
    [50,  200, 50],
    [255, 100, 50],
    [30,  180, 255],
    [230, 50,  180],
    [200, 200, 30],
], dtype=np.uint8)

# PLY 채색용 RGB float 팔레트 + 배경색
_PALETTE_RGB_FLOAT = _PALETTE_BGR[:, ::-1].astype(np.float64) / 255.0
_BG_COLOR_RGB      = np.array([0.55, 0.55, 0.55], dtype=np.float64)

# 높이포인트 전용 색상 (BGR Yellow)
_HEIGHT_COLOR_BGR = (0, 255, 255)

# Z/높이포인트 실측용 이웃 패턴 (중심+상하좌우 5포인트)
_Z_NEIGHBOR_OFFSETS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]

# 높이포인트: 픽포인트에서 Y 방향 오프셋 (mm)
HEIGHT_POINT_OFFSET_Y_MM = 15.0


class VisionEngine(QThread):
    """비전 파이프라인 전담 스레드.

    TcpServer 로부터 request() 를 통해 처리 요청을 받고,
    결과를 result_ready 시그널로 발행합니다.

    Signals:
        result_ready (dict): 프레임 처리 결과.
            {
                "status":       "ok" | "No" | "error",
                "frame_idx":    int,
                "timestamp":    str,
                "capture_ms":   float,
                "det_ms":       float,
                "icp_ms":       float,
                "valid_ratio":  float,
                "z_min":        float,
                "z_max":        float,
                "num_detected": int,
                "num_icp_ok":   int,
                "picks":        list[dict],
                "overlay_path": str,
                "points_mm":    np.ndarray | None,
                "tcp_payload":  dict,   # TcpServer 가 사용
            }
        log_message (str, str): (메시지, 레벨)
        frame_started (int):    프레임 번호 — UI "Processing" 표시용
        error (str):            예외 메시지
    """

    result_ready  = pyqtSignal(dict)
    log_message   = pyqtSignal(str, str)
    frame_started = pyqtSignal(int)
    error         = pyqtSignal(str)

    def __init__(
        self,
        cam_session: CameraSession,
        cfg: PipelineConfig,
    ) -> None:
        super().__init__()
        self._cam   = cam_session
        self._cfg   = cfg
        self._req_q: queue.Queue = queue.Queue()
        self._stop  = False
        self._frame_idx = 0

        # 내부 상태 (run() 에서 초기화)
        self._inferencer = None
        self._cad_down   = None
        self._o3d        = None
        self._cv2        = None

    # ── 외부 인터페이스 ──────────────────────────────────────────

    def request(self) -> None:
        """처리 요청 — TcpServer.request_received 에 연결."""
        self._req_q.put(True)

    def stop(self) -> None:
        """스레드 종료 요청."""
        self._stop = True

    # ── QThread.run() ─────────────────────────────────────────────

    def run(self) -> None:
        try:
            self._init_models()
            self._process_loop()
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")

    def _init_models(self) -> None:
        """RTMDet 모델 + CAD 포인트클라우드 초기화."""
        import open3d as o3d
        import cv2
        from src.detection import RTMDetInferencer

        self._o3d  = o3d
        self._cv2  = cv2
        cfg = self._cfg

        self._log(f"RTMDet 로드 중... ({Path(cfg.rtmdet_checkpoint).name})")
        self._inferencer = RTMDetInferencer(
            config=cfg.rtmdet_config,
            checkpoint=cfg.rtmdet_checkpoint,
            device=cfg.device,
            score_threshold=cfg.score_threshold,
        )
        self._log(f"    클래스: {self._inferencer.class_names}", "OK")

        self._log("CAD 모델 로드 중...")
        cad_pcd = self._load_cad_as_pcd(
            o3d, cfg.cad_path, cfg.cad_sample_points,
            cfg.cad_axis_correction_deg,
        )
        self._cad_down = cad_pcd.voxel_down_sample(cfg.voxel_size_cad)
        self._log(
            f"    {len(cad_pcd.points)}pts → 다운샘플 "
            f"{len(self._cad_down.points)}pts", "OK"
        )

    def _process_loop(self) -> None:
        """요청 Queue 를 폴링하며 프레임 처리."""
        while not self._stop:
            try:
                self._req_q.get(timeout=0.5)
            except queue.Empty:
                continue

            self._frame_idx += 1
            self.frame_started.emit(self._frame_idx)
            try:
                result = self._process_one_frame()
            except Exception as e:
                import traceback
                traceback.print_exc()
                result = {
                    "status": "error",
                    "frame_idx": self._frame_idx,
                    "message": str(e),
                    "picks": [],
                    "overlay_path": "",
                    "points_mm": None,
                    "tcp_payload": {"status": "error", "message": str(e)},
                }
            self.result_ready.emit(result)

    # ── 프레임 처리 ───────────────────────────────────────────────

    def _process_one_frame(self) -> dict:
        cfg  = self._cfg
        o3d  = self._o3d
        cv2  = self._cv2
        now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._log(f"[frame_{self._frame_idx:04d}] 캡쳐 중... {now}")

        # ── 캡쳐 ────────────────────────────────────────────────
        t0 = _time.perf_counter()
        frame = self._cam.capture()
        capture_ms = (_time.perf_counter() - t0) * 1000.0

        gray        = frame.intensity
        pcd_org     = frame.points_organized.astype(np.float32)
        valid_mask  = frame.valid_mask.astype(bool)
        bgr         = np.stack([gray, gray, gray], axis=-1)

        valid_cnt   = int(valid_mask.sum())
        total       = valid_mask.size
        valid_ratio = 100.0 * valid_cnt / total if total else 0.0
        pts_all     = frame.points
        z_min = float(pts_all[:, 2].min()) if pts_all.size else float("nan")
        z_max = float(pts_all[:, 2].max()) if pts_all.size else float("nan")

        info_base = {
            "frame_idx": self._frame_idx,
            "timestamp": now,
            "capture_ms": capture_ms,
            "valid_ratio": valid_ratio,
            "z_min": z_min,
            "z_max": z_max,
        }

        # ── RTMDet 추론 ─────────────────────────────────────────
        t0 = _time.perf_counter()
        results = self._inferencer.infer(bgr)
        results, nms_removed = self._mask_nms(results, cfg.mask_iou_threshold)
        det_ms = (_time.perf_counter() - t0) * 1000.0

        for rem, _, iou in nms_removed:
            self._log(f"  [NMS] score={rem.score:.2f} 제거 (IoU={iou:.2f})")
        self._log(f"검출: {len(results)}개")

        overlay = self._overlay_results(bgr, results, valid_mask)
        out_dir = Path(cfg.out_dir) / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        dt_name    = datetime.now().strftime("%Y%m%d_%H%M%S")
        frame_name = f"result_{dt_name}"

        # ① 원본 이미지 저장 (오버레이 없는 순수 intensity)
        raw_path = out_dir / f"{frame_name}_raw.png"
        cv2.imwrite(str(raw_path), bgr)
        self._log(f"원본 PNG 저장: {raw_path.name}")

        # 미검출
        if not results:
            overlay_path = out_dir / f"{frame_name}_overlay.png"
            cv2.imwrite(str(overlay_path), overlay)

            if cfg.save_pointcloud and pts_all.size:
                point_path = out_dir / f"{frame_name}_point.ply"
                self._save_plain_ply(point_path, o3d, pts_all)
                self._log(f"포인트클라우드 저장: {point_path.name}")

            info = {
                **info_base,
                "status": "No detection", "det_ms": det_ms, "icp_ms": 0.0,
                "num_detected": 0, "num_icp_ok": 0, "picks": [],
                "overlay_path": str(overlay_path),
                "points_mm": pts_all if pts_all.size else None,
                "tcp_payload": {"status": "No"},
            }
            return info

        # ── ICP 병렬 정합 ────────────────────────────────────────
        t0 = _time.perf_counter()
        icp_results = self._icp_stage_parallel(
            results, pcd_org, valid_mask, o3d, cfg
        )
        icp_ms = (_time.perf_counter() - t0) * 1000.0

        # ── 픽포인트 계산 ────────────────────────────────────────
        picks_2d   = []
        final_list = []
        for r, icp_res in icp_results:
            T, fit, rmse, flipped = icp_res
            pose = self._transform_to_pose(T)
            pick = self._compute_pick_point(T, cfg)

            # bbox 중심 픽셀 — 크로스헤어 위치 (원본 유지)
            cx = float((r.bbox[0] + r.bbox[2]) / 2)
            cy = float((r.bbox[1] + r.bbox[3]) / 2)

            # ── Z 실측 재계산: bbox 중심 픽셀 주변 5포인트 median ────
            # cx, cy 는 물체 중심이므로 organized PCD 역탐색 없이 바로 사용
            z_robust = self._robust_z_at_pixel(
                int(cx), int(cy), pcd_org, valid_mask
            )
            if z_robust is not None:
                pick["position_mm"][2] = round(z_robust, 3)
            ppos = pick["position_mm"]

            # ── 높이포인트: 픽포인트 Y+15mm, Z 동일 방식 ────────────
            # 높이포인트 XY → organized PCD 역탐색 → 해당 픽셀의 Z median
            height_point = self._compute_height_point(
                ppos, pcd_org, valid_mask,
                fallback_px=(int(cx), int(cy))
            )

            final_list.append((r, {
                "icp_fitness":  fit,
                "icp_rmse_m":   rmse,
                "was_flipped":  flipped,
                "pose":         pose,
                "pick_point":   pick,
                "height_point": height_point,
            }))

            # 높이포인트 오버레이용 픽셀
            # organized PCD는 픽셀↔3D 1:1 대응이므로:
            # bbox 중심 픽셀(cx,cy)에서 organized PCD를 따라
            # Y+15mm에 해당하는 행 방향으로 스캔해 가장 가까운 픽셀을 찾는다.
            hp_px = self._find_height_pixel(
                int(cx), int(cy),
                HEIGHT_POINT_OFFSET_Y_MM,
                pcd_org, valid_mask
            )
            picks_2d.append((cx, cy, pick, fit, r.bbox,
                             hp_px[0], hp_px[1], height_point))

        overlay_f = (
            self._draw_picks_on_overlay(overlay, picks_2d, cv2)
            if picks_2d else overlay
        )
        overlay_path = out_dir / f"{frame_name}_overlay.png"
        cv2.imwrite(str(overlay_path), overlay_f)

        # ② ICP 결과 PLY 저장
        # 배경(회색) + 인스턴스별 채색 씬 + CAD 정합 결과(녹색) + 픽포인트 구(빨간색)
        if cfg.save_pointcloud:
            ply_path = out_dir / f"{frame_name}_colored.ply"
            self._save_icp_ply(
                ply_path, o3d,
                pcd_org, valid_mask, results,
                final_list, cfg,
            )
            self._log(f"ICP PLY 저장: {ply_path.name}")

        # JSON 저장
        result_json = out_dir / f"{frame_name}_result.json"
        with result_json.open("w", encoding="utf-8") as f:
            json.dump({
                "frame": frame_name,
                "num_detected": len(results),
                "num_success": len(final_list),
                "instances": [
                    {"class": r.class_name, "score": r.score, **info}
                    for r, info in final_list
                ],
            }, f, indent=2, ensure_ascii=False)

        # 미성공
        if not final_list:
            info = {
                **info_base,
                "status": "No detection", "det_ms": det_ms, "icp_ms": icp_ms,
                "num_detected": len(results), "num_icp_ok": 0, "picks": [],
                "overlay_path": str(overlay_path),
                "points_mm": pts_all if pts_all.size else None,
                "tcp_payload": {"status": "No"},
            }
            return info

        # fitness 내림차순 정렬
        final_list.sort(key=lambda t: t[1]["icp_fitness"], reverse=True)
        picks = [{
            "position_mm":  info["pick_point"]["position_mm"],
            "approach_deg": info["pick_point"]["approach_deg"],
            "icp_fitness":  info["icp_fitness"],
            "class_name":   r.class_name,
            "score":        r.score,
            "height_point": info["height_point"],
        } for r, info in final_list]

        best = picks[0]["position_mm"]
        self._log(
            f"픽포인트: ({best[0]:.1f}, {best[1]:.1f}, {best[2]:.1f}) mm  "
            f"fit={picks[0]['icp_fitness']:.3f}  (총 {len(picks)}개)", "OK"
        )

        return {
            **info_base,
            "status":       "Done",
            "det_ms":       det_ms,
            "icp_ms":       icp_ms,
            "num_detected": len(results),
            "num_icp_ok":   len(final_list),
            "picks":        picks,
            "overlay_path": str(overlay_path),
            "points_mm":    pts_all if pts_all.size else None,
            "tcp_payload":  {"status": "ok", "picks": picks},
        }

    # ── ICP 병렬 처리 ─────────────────────────────────────────────

    def _icp_stage_parallel(
        self, det_results, pcd_org, valid_mask, o3d, cfg
    ) -> list:
        """인스턴스별 ICP 를 ThreadPoolExecutor 로 병렬 실행.

        Returns:
            [(DetectionResult, (T, fitness, rmse, flipped)), ...]
            ICP 실패 인스턴스는 제외됨.
        """

        def _run_one(r):
            combined = r.mask & valid_mask
            pts = pcd_org[combined]
            if len(pts) < cfg.min_points_per_instance:
                return r, None
            res = self._icp_one_instance(pts, self._cad_down, o3d, cfg)
            return r, res

        workers = min(len(det_results), cfg.max_icp_workers)
        out = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, r): r for r in det_results}
            for fut in as_completed(futures):
                r, res = fut.result()
                if res is not None:
                    out.append((r, res))

        return out

    # ── ICP 단일 인스턴스 ─────────────────────────────────────────

    def _icp_one_instance(self, obj_pts, cad_down, o3d, cfg):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(obj_pts / 1000.0)
        sc, _ = pcd.remove_statistical_outlier(
            cfg.outlier_nb_neighbors, cfg.outlier_std_ratio
        )
        sd = sc.voxel_down_sample(cfg.voxel_size_scene)
        if len(sd.points) < 20:
            return None

        T_init = np.eye(4)
        T_init[:3, 3] = (
            np.asarray(sd.get_center()) - np.asarray(cad_down.get_center())
        )

        T, fit, rmse = self._run_icp_multistage(
            cad_down, sd, T_init, o3d, cfg.icp_stages
        )
        T, fit, rmse, flipped = self._correct_flipped_pose(
            T, cad_down, sd, o3d, cfg.icp_stages
        )

        if fit < cfg.icp_fitness_threshold:
            self._log(f"  ICP 실패 (fitness={fit:.4f})")
            return None
        if max(abs(v) for v in T[:3, 3]) > cfg.xyz_max_m:
            self._log("  xyz 범위 이상")
            return None

        return T, fit, rmse, flipped

    @staticmethod
    def _run_icp_multistage(src, tgt, T_init, o3d, stages):
        T = T_init.copy()
        for stage in stages:
            res = o3d.pipelines.registration.registration_icp(
                src, tgt, stage["max_dist"], T,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    max_iteration=stage["max_iter"]
                ),
            )
            T = np.asarray(res.transformation)
        final = o3d.pipelines.registration.evaluate_registration(
            src, tgt, stages[-1]["max_dist"], T
        )
        return T, float(final.fitness), float(final.inlier_rmse)

    @classmethod
    def _correct_flipped_pose(cls, T, src, tgt, o3d, stages):
        """Z축 뒤집힘 보정."""
        if T[:3, :3][2, 2] >= 0:
            final = o3d.pipelines.registration.evaluate_registration(
                src, tgt, stages[-1]["max_dist"], T
            )
            return T, float(final.fitness), float(final.inlier_rmse), False

        R_flip = np.diag([-1.0, -1.0, 1.0])
        T_flip = np.eye(4)
        T_flip[:3, :3] = R_flip
        c = T[:3, 3]
        T_flip[:3, 3] = c - R_flip @ c

        T_f, fit, rmse = cls._run_icp_multistage(
            src, tgt, T_flip @ T, o3d, stages
        )
        return T_f, fit, rmse, True

    # ── 포즈 / 픽포인트 계산 ─────────────────────────────────────

    @staticmethod
    def _transform_to_pose(T) -> dict:
        xyz_mm = (T[:3, 3] * 1000.0).tolist()
        R = T[:3, :3]
        pitch = np.arctan2(-R[2, 0], np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
        cp = np.cos(pitch)
        if abs(cp) > 1e-6:
            roll = np.arctan2(R[2, 1] / cp, R[2, 2] / cp)
            yaw  = np.arctan2(R[1, 0] / cp, R[0, 0] / cp)
        else:
            roll = 0.0
            yaw  = np.arctan2(-R[0, 1], R[1, 1])
        e = np.degrees([roll, pitch, yaw]).tolist()
        return {
            "xyz_mm": [round(v, 3) for v in xyz_mm],
            "euler_deg": {
                "roll_deg":  round(e[0], 4),
                "pitch_deg": round(e[1], 4),
                "yaw_deg":   round(e[2], 4),
            },
            "transform_matrix": T.tolist(),   # PLY 저장용
        }

    @staticmethod
    def _compute_pick_point(T, cfg: PipelineConfig) -> dict:
        pl  = np.array(cfg.cad_pick_local, dtype=float).copy()
        off = cfg.pick_offset_mm
        pl[0] += off[0] / 1000.0
        pl[1] += off[1] / 1000.0
        pl[2] += off[2] / 1000.0
        wt  = T @ pl
        pos = (wt[:3] * 1000.0).tolist()
        R   = T[:3, :3]
        pitch = float(np.degrees(
            np.arctan2(-R[2, 0], np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
        ))
        cp = np.cos(np.radians(pitch))
        if abs(cp) > 1e-6:
            roll = float(np.degrees(np.arctan2(R[2, 1] / cp, R[2, 2] / cp)))
            yaw  = float(np.degrees(np.arctan2(R[1, 0] / cp, R[0, 0] / cp)))
        else:
            roll = 0.0
            yaw  = float(np.degrees(np.arctan2(-R[0, 1], R[1, 1])))
        return {
            "position_mm": [round(v, 3) for v in pos],
            "approach_deg": {
                "roll_deg":  round(roll,  4),
                "pitch_deg": round(pitch, 4),
                "yaw_deg":   round(yaw,   4),
            },
        }

    # ── CAD 로드 ─────────────────────────────────────────────────

    @staticmethod
    def _load_cad_as_pcd(o3d, cad_path, sample_points, axis_correction_deg):
        def Rx(d):
            c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
            R = np.eye(3); R[1, 1] = c; R[1, 2] = -s
            R[2, 1] = s;  R[2, 2] =  c
            return R

        def Ry(d):
            c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
            R = np.eye(3); R[0, 0] = c; R[0, 2] =  s
            R[2, 0] = -s; R[2, 2] =  c
            return R

        def Rz(d):
            c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
            R = np.eye(3); R[0, 0] = c; R[0, 1] = -s
            R[1, 0] = s;  R[1, 1] =  c
            return R

        mesh = o3d.io.read_triangle_mesh(str(cad_path))
        ext  = np.asarray(
            mesh.get_axis_aligned_bounding_box().get_extent()
        )
        if ext.max() > 10.0:   # mm 단위 CAD → m 변환
            mesh.scale(1.0 / 1000.0, center=np.zeros(3))

        rx, ry, rz = axis_correction_deg
        R      = Rz(rz) @ Ry(ry) @ Rx(rx)
        center = np.asarray(mesh.get_center())
        T_fix  = np.eye(4)
        T_fix[:3, :3] = R
        T_fix[:3, 3]  = center - R @ center
        mesh.transform(T_fix)

        return mesh.sample_points_poisson_disk(sample_points)

    # ── Detection 후처리 ──────────────────────────────────────────

    @staticmethod
    def _mask_nms(results, iou_threshold):
        keep, removed = [], []
        suppressed = [False] * len(results)
        for i, ri in enumerate(results):
            if suppressed[i]:
                continue
            keep.append(ri)
            area_i = ri.mask.sum()
            if area_i == 0:
                continue
            for j in range(i + 1, len(results)):
                if suppressed[j]:
                    continue
                rj    = results[j]
                inter = (ri.mask & rj.mask).sum()
                if inter == 0:
                    continue
                area_j = rj.mask.sum()
                union  = area_i + area_j - inter
                iou    = inter / union if union > 0 else 0.0
                if iou >= iou_threshold:
                    suppressed[j] = True
                    removed.append((rj, ri, float(iou)))
        return keep, removed

    @staticmethod
    def _overlay_results(image_bgr, results, valid_mask=None):
        import cv2
        overlay = image_bgr.copy()
        if valid_mask is not None:
            overlay[~valid_mask] = (overlay[~valid_mask] * 0.4).astype(np.uint8)
        for i, r in enumerate(results):
            color = _PALETTE_BGR[i % len(_PALETTE_BGR)]
            layer = np.zeros_like(overlay)
            layer[r.mask] = color
            overlay[r.mask] = (
                0.5 * overlay[r.mask] + 0.5 * layer[r.mask]
            ).astype(np.uint8)
        for i, r in enumerate(results):
            color = tuple(int(c) for c in _PALETTE_BGR[i % len(_PALETTE_BGR)])
            x1, y1, x2, y2 = r.bbox.astype(int)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"#{i} {r.class_name} {r.score:.2f}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                overlay, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1
            )
            cv2.putText(
                overlay, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA,
            )
        return overlay

    @staticmethod
    def _draw_picks_on_overlay(image_bgr, picks_2d, cv2):
        """picks_2d: (px, py, pick, fit, bbox, hp_px_x, hp_px_y, height_point)"""
        out = image_bgr.copy()
        H, W = out.shape[:2]
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1

        for i, item in enumerate(picks_2d):
            px, py, pick, fit, bbox, hp_x, hp_y, height_point = item
            color = tuple(int(c) for c in _PALETTE_BGR[i % len(_PALETTE_BGR)])
            pp    = pick["position_mm"]

            # 픽포인트 크로스헤어 (팔레트 색, 24px / 2px)
            cv2.drawMarker(out, (int(px), int(py)), color,
                           cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)

            # 높이포인트 크로스헤어 (노란색, 12px / 1px)
            cv2.drawMarker(out, (int(hp_x), int(hp_y)), _HEIGHT_COLOR_BGR,
                           cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

            # 높이포인트 Z 레이블
            hz = height_point["position_mm"][2]
            h_label = f"H:{hz:+.1f}"
            (hl_w, hl_h), _ = cv2.getTextSize(h_label, font, 0.38, 1)
            hx = max(int(hp_x) - hl_w // 2, 0)
            hy = max(int(hp_y) - 8, hl_h + 2)
            cv2.putText(out, h_label, (hx, hy),
                        font, 0.38, _HEIGHT_COLOR_BGR, 1, cv2.LINE_AA)

            # 픽포인트 정보 박스
            line1 = f"#{i}  ({pp[0]:.1f}, {pp[1]:.1f}, {pp[2]:.1f}) mm"
            line2 = f"ICP fit: {fit:.3f}"
            (w1, h1), _ = cv2.getTextSize(line1, font, scale, thick)
            (w2, h2), _ = cv2.getTextSize(line2, font, scale, thick)
            box_w = max(w1, w2) + 8
            box_h = h1 + h2 + 12
            x1, y1, x2, y2 = (int(v) for v in bbox)
            tx, ty = max(x1, 0), y1 - box_h - 4
            if ty < 0:
                ty = y2 + 4
            ty = min(ty, H - box_h - 2)
            tx = min(tx, W - box_w - 2)
            cv2.rectangle(out, (tx - 2, ty), (tx + box_w, ty + box_h),
                          (0, 0, 0), -1)
            cv2.putText(out, line1, (tx + 2, ty + h1 + 2),
                        font, scale, color, thick, cv2.LINE_AA)
            cv2.putText(out, line2, (tx + 2, ty + h1 + h2 + 8),
                        font, scale, (200, 200, 200), thick, cv2.LINE_AA)
        return out

    # ── Z / 높이포인트 실측 헬퍼 ─────────────────────────────────

    @staticmethod
    def _robust_z_at_pixel(ix: int, iy: int,
                           pcd_org: np.ndarray,
                           valid_mask: np.ndarray) -> float | None:
        """픽셀 (ix, iy) 주변 5포인트의 유효 Z 중앙값.

        bbox 중심처럼 이미 픽셀 좌표를 알고 있을 때 사용.
        이웃이 전부 invalid이면 None 반환.
        """
        H, W = pcd_org.shape[:2]
        ix = min(max(ix, 0), W - 1)
        iy = min(max(iy, 0), H - 1)
        zs = []
        for dx, dy in _Z_NEIGHBOR_OFFSETS:
            nx, ny = ix + dx, iy + dy
            if 0 <= nx < W and 0 <= ny < H and valid_mask[ny, nx]:
                zs.append(float(pcd_org[ny, nx, 2]))
        return float(np.median(zs)) if zs else None

    @staticmethod
    def _xy_to_pixel(pos_mm: list, pcd_org: np.ndarray,
                     valid_mask: np.ndarray,
                     fallback_px: tuple) -> tuple[int, int]:
        """3D XYZ(mm) → organized PCD 역탐색 → 픽셀 (col, row).

        가장 가까운 valid 픽셀을 찾되, 50mm 초과이면 fallback_px 반환.
        높이포인트처럼 물체 중심과 다소 떨어진 위치를 찾을 때 사용.
        """
        target = np.array(pos_mm[:3], dtype=np.float32)
        vr, vc = np.where(valid_mask)
        if len(vr) == 0:
            return fallback_px
        pts  = pcd_org[vr, vc]
        dist = ((pts - target) ** 2).sum(axis=1)
        idx  = int(np.argmin(dist))
        if dist[idx] > 50.0 ** 2:
            return fallback_px
        return int(vc[idx]), int(vr[idx])   # (col=x, row=y)

    @staticmethod
    def _compute_height_point(pick_mm: list, pcd_org: np.ndarray,
                              valid_mask: np.ndarray,
                              fallback_px: tuple) -> dict:
        """높이 측정용 보조포인트.

        픽포인트 Y+15mm 위치를 organized PCD에서 역탐색하고
        그 픽셀 주변 5포인트 Z 중앙값을 산출한다.
        이웃이 전부 invalid이면 픽포인트 Z로 폴백.
        """
        target_x = pick_mm[0]
        target_y = pick_mm[1] + HEIGHT_POINT_OFFSET_Y_MM
        approx_z = pick_mm[2]

        # 높이포인트 XY 위치 픽셀 역탐색
        hp_px = VisionEngine._xy_to_pixel(
            [target_x, target_y, approx_z], pcd_org, valid_mask, fallback_px
        )
        # 그 픽셀의 Z median
        z_robust = VisionEngine._robust_z_at_pixel(
            hp_px[0], hp_px[1], pcd_org, valid_mask
        )
        final_z     = approx_z if z_robust is None else z_robust
        return {
            "position_mm":   [round(target_x, 3), round(target_y, 3),
                               round(final_z, 3)],
            "z_neighbor_count": 0 if z_robust is None else 5,
            "z_is_fallback": z_robust is None,
        }

    @staticmethod
    def _save_plain_ply(ply_path, o3d, pts_mm) -> None:
        """미검출 프레임용 — 색 구분 없이 캡쳐된 포인트클라우드 그대로 저장.

        _save_icp_ply와 동일한 배경색(RGB 0.55, 0.55, 0.55)을 사용해
        컬러 PLY와 미검출 PLY를 함께 뷰어에서 봐도 톤이 어색하지 않도록 함.
        """
        if pts_mm is None or len(pts_mm) == 0:
            return
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(pts_mm) / 1000.0)
        pcd.colors = o3d.utility.Vector3dVector(
            np.tile(_BG_COLOR_RGB, (len(pts_mm), 1))
        )
        o3d.io.write_point_cloud(str(ply_path), pcd, write_ascii=False)

    @staticmethod
    def _save_icp_ply(ply_path, o3d, pcd_org, valid_mask, det_results,
                      final_list, cfg) -> None:
        """ICP 결과 통합 PLY 저장.

        레이어 구성 (레퍼런스 6_Run_binpicking_TCP_UI 와 동일):
          - 배경 포인트     : 회색  (RGB 0.55, 0.55, 0.55)
          - 인스턴스 씬 PCD : 팔레트 색 (RTMDet 검출 순서)
          - CAD 정합 결과   : 녹색  (RGB 0.1, 0.9, 0.3)
          - 픽포인트 구     : 빨간색 (반지름 5mm, 500pts)
          - 어프로치 벡터   : 파란색 (50pts, 길이 30mm)
        """
        H, W = pcd_org.shape[:2]

        # ── 전체 valid 포인트 → 배경색으로 초기화 ────────────────
        vr, vc   = np.where(valid_mask)
        all_pts  = pcd_org[vr, vc]                         # (N, 3) mm
        if len(all_pts) == 0:
            return

        colors  = np.tile(_BG_COLOR_RGB, (len(all_pts), 1))
        lookup  = np.full((H, W), -1, dtype=np.int32)
        lookup[vr, vc] = np.arange(len(vr))

        # 인스턴스 마스크 영역 채색 (RTMDet 검출 순서)
        for i, r in enumerate(det_results):
            ir, ic = np.where(r.mask & valid_mask)
            if len(ir):
                colors[lookup[ir, ic]] = (
                    _PALETTE_RGB_FLOAT[i % len(_PALETTE_RGB_FLOAT)]
                )

        combined = o3d.geometry.PointCloud()
        combined.points = o3d.utility.Vector3dVector(all_pts / 1000.0)
        combined.colors = o3d.utility.Vector3dVector(colors)

        # ── ICP 성공 인스턴스별 CAD + 픽포인트 요소 추가 ─────────
        # cad_pick_local: offset 미포함 순수 CAD 로컬 좌표 (동차, m 단위)
        cad_pick_local = np.array(cfg.cad_pick_local, dtype=float)

        for i, (r, info) in enumerate(final_list):
            T    = np.array(info["pose"].get("transform_matrix",
                                              np.eye(4).tolist()))
            pick = info["pick_point"]

            # CAD 정합 결과 (녹색)
            try:
                cad_pcd = VisionEngine._load_cad_as_pcd(
                    o3d, cfg.cad_path, cfg.cad_sample_points,
                    cfg.cad_axis_correction_deg,
                )
                cad_t = o3d.geometry.PointCloud()
                cad_t.points = o3d.utility.Vector3dVector(
                    np.asarray(cad_pcd.points)
                )
                cad_t.transform(T)
                n_cad = len(np.asarray(cad_t.points))
                cad_t.colors = o3d.utility.Vector3dVector(
                    np.tile([0.1, 0.9, 0.3], (n_cad, 1))
                )
                combined = combined + cad_t
            except Exception:
                pass

            # 픽포인트 구 (빨간색, 반지름 5mm)
            # ★ offset·Z보정 없는 순수 ICP 픽포인트 = T @ cad_pick_local
            #   → CAD 녹색 위치와 정확히 일치
            wt_pick = T @ cad_pick_local          # (4,) 동차, m 단위
            pm      = wt_pick[:3]                  # (3,) m 단위
            sp   = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
            sp.translate(pm)
            sp.paint_uniform_color([1.0, 0.1, 0.1])
            combined = combined + sp.sample_points_uniformly(500)

            # 어프로치 벡터 (파란색, 길이 30mm)
            deg  = pick["approach_deg"]
            cr   = np.cos(np.radians(deg["roll_deg"]))
            sr   = np.sin(np.radians(deg["roll_deg"]))
            cp_  = np.cos(np.radians(deg["pitch_deg"]))
            sp_  = np.sin(np.radians(deg["pitch_deg"]))
            cy   = np.cos(np.radians(deg["yaw_deg"]))
            sy   = np.sin(np.radians(deg["yaw_deg"]))
            app  = np.array([
                cr * sy * sp_ + sr * cy,
                sr * sy - cr * cy * sp_,
                cr * cp_,
            ])
            app = app / (np.linalg.norm(app) + 1e-9)
            ap_pts = np.array([pm + t * app * 0.03
                                for t in np.linspace(0, 1, 50)])
            ap_pcd = o3d.geometry.PointCloud()
            ap_pcd.points = o3d.utility.Vector3dVector(ap_pts)
            ap_pcd.colors = o3d.utility.Vector3dVector(
                np.tile([0.1, 0.3, 1.0], (50, 1))
            )
            combined = combined + ap_pcd

        o3d.io.write_point_cloud(str(ply_path), combined, write_ascii=False)

    @staticmethod
    def _find_height_pixel(cx: int, cy: int,
                           offset_y_mm: float,
                           pcd_org: np.ndarray,
                           valid_mask: np.ndarray) -> tuple[int, int]:
        """높이포인트의 오버레이 픽셀 좌표를 구한다.

        organized PCD는 픽셀(row, col) ↔ 3D(X,Y,Z)가 1:1 대응이다.
        bbox 중심 픽셀 (cx, cy)에서 출발해 같은 열(col=cx)을 따라
        위아래 행을 탐색하면서 Y 좌표가 (픽포인트_Y + offset_y_mm)에
        가장 가까운 valid 픽셀을 반환한다.

        탐색 실패(valid 픽셀 없음)면 (cx, cy) 그대로 반환.
        """
        H, W = pcd_org.shape[:2]
        cx = min(max(cx, 0), W - 1)
        cy = min(max(cy, 0), H - 1)

        # 기준: 픽포인트 픽셀의 3D Y 좌표
        ref_y_mm = float(pcd_org[cy, cx, 1]) if valid_mask[cy, cx] else None
        if ref_y_mm is None:
            # cy 열에서 가장 가까운 valid row 탐색
            col_valid = np.where(valid_mask[:, cx])[0]
            if len(col_valid) == 0:
                return (cx, cy)
            nearest_row = col_valid[np.argmin(np.abs(col_valid - cy))]
            ref_y_mm = float(pcd_org[nearest_row, cx, 1])

        target_y_mm = ref_y_mm + offset_y_mm

        # cx 열(column) 전체에서 target_y_mm에 가장 가까운 valid row를 찾는다
        col_valid_rows = np.where(valid_mask[:, cx])[0]
        if len(col_valid_rows) == 0:
            return (cx, cy)

        y_vals = pcd_org[col_valid_rows, cx, 1]          # 해당 열의 Y값들
        diffs  = np.abs(y_vals - target_y_mm)
        best_row = int(col_valid_rows[np.argmin(diffs)])

        return (cx, best_row)

    # ── 내부 로그 ─────────────────────────────────────────────────

    def _log(self, msg: str, level: str = "INFO") -> None:
        self.log_message.emit(msg, level)