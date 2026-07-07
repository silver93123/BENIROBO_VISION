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

        # 미검출
        if not results:
            overlay_path = out_dir / f"{frame_name}_overlay.png"
            cv2.imwrite(str(overlay_path), overlay)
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
            final_list.append((r, {
                "icp_fitness": fit, "icp_rmse_m": rmse,
                "was_flipped": flipped,
                "pose": pose, "pick_point": pick,
            }))
            cx = float((r.bbox[0] + r.bbox[2]) / 2)
            cy = float((r.bbox[1] + r.bbox[3]) / 2)
            picks_2d.append((cx, cy, pick, fit, r.bbox))

        overlay_f = (
            self._draw_picks_on_overlay(overlay, picks_2d, cv2)
            if picks_2d else overlay
        )
        overlay_path = out_dir / f"{frame_name}_overlay.png"
        cv2.imwrite(str(overlay_path), overlay_f)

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
        out = image_bgr.copy()
        H, W = out.shape[:2]
        for i, (px, py, pick, fit, bbox) in enumerate(picks_2d):
            color = tuple(int(c) for c in _PALETTE_BGR[i % len(_PALETTE_BGR)])
            pp    = pick["position_mm"]
            cv2.drawMarker(
                out, (int(px), int(py)), color,
                cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA,
            )
            line1 = f"#{i}  ({pp[0]:.1f}, {pp[1]:.1f}, {pp[2]:.1f}) mm"
            line2 = f"ICP fit: {fit:.3f}"
            font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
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

    # ── 내부 로그 ─────────────────────────────────────────────────

    def _log(self, msg: str, level: str = "INFO") -> None:
        self.log_message.emit(msg, level)
