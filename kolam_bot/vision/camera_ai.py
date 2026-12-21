"""OpenCV bottom-camera processor for optical flow, dust, moisture, and flour verification."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(slots=True)
class CameraTelemetry:
    """Real-time perception outputs from the downward-facing camera."""

    dust_ratio: float
    flour_ratio: float
    is_dry_enough: bool
    on_drawable_surface: bool
    edge_ahead: bool
    flow_dx_px: float
    flow_dy_px: float
    flow_dtheta_rad: float
    annotated_bgr: np.ndarray


class BottomCameraProcessor:
    """Processes 160x160 downward-facing frames with OpenCV."""

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def process_frame(self, frame_bgr: np.ndarray) -> CameraTelemetry:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        annotated = frame_bgr.copy()

        # 1. Lucas-Kanade sparse optical flow + affine rotation for visual odometry
        flow_dx, flow_dy, flow_dtheta = 0.0, 0.0, 0.0
        if self._prev_gray is not None and self._prev_pts is not None and len(self._prev_pts) >= 4:
            nxt_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None, winSize=(15, 15), maxLevel=2
            )
            if nxt_pts is not None and status is not None:
                good_new = nxt_pts[status.flatten() == 1].reshape(-1, 2)
                good_old = self._prev_pts[status.flatten() == 1].reshape(-1, 2)
                if len(good_new) >= 3:
                    deltas = good_new - good_old
                    flow_dx = float(np.median(deltas[:, 0]))
                    flow_dy = float(np.median(deltas[:, 1]))
                    if len(good_new) >= 5:
                        mat, _ = cv2.estimateAffinePartial2D(
                            good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=2.0
                        )
                        if mat is not None:
                            flow_dtheta = -math.atan2(float(mat[1, 0]), float(mat[0, 0]))
                    for (x1, y1), (x0, y0) in zip(good_new[:12], good_old[:12]):
                        cv2.arrowedLine(
                            annotated,
                            (int(x0), int(y0)),
                            (int(x1), int(y1)),
                            (255, 220, 0),
                            1,
                            tipLength=0.35,
                        )

        self._prev_gray = gray
        # Track only stationary floor texture (exclude bright white rice flour)
        floor_tex_mask = (gray < 185).astype(np.uint8) * 255
        self._prev_pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=35, qualityLevel=0.04, minDistance=12, blockSize=5, mask=floor_tex_mask
        )

        # 2. Dust segmentation (warm tan-gray medium brightness, below white flour)
        b, g, r = cv2.split(frame_bgr)
        dust_mask = ((gray >= 74) & (gray <= 172) & (r.astype(np.int16) - b.astype(np.int16) >= 6)).astype(
            np.uint8
        ) * 255
        dust_ratio = float(np.mean(dust_mask > 0))
        dust_contours, _ = cv2.findContours(dust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, dust_contours, -1, (0, 180, 255), 1)

        # 3. Rice-flour line segmentation (bright white)
        flour_mask = (gray >= 195).astype(np.uint8) * 255
        flour_ratio = float(np.mean(flour_mask > 0))
        flour_contours, _ = cv2.findContours(flour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, flour_contours, -1, (80, 255, 120), 1)

        # 4. Terrain boundary & moisture check
        h, w = gray.shape
        top_band = gray[: max(1, h // 4), w // 4 : (3 * w) // 4]
        center_band = gray[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3]
        edge_ahead = float(np.mean(top_band < 36)) > 0.30
        on_drawable_surface = float(np.mean(center_band >= 36)) > 0.60
        is_dry_enough = (not on_drawable_surface) or (float(np.mean(center_band < 30)) < 0.35)

        if edge_ahead:
            cv2.rectangle(annotated, (2, 2), (w - 3, h // 4), (0, 80, 255), 2)
            cv2.putText(annotated, "EDGE", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 1)

        return CameraTelemetry(
            dust_ratio=dust_ratio,
            flour_ratio=flour_ratio,
            is_dry_enough=is_dry_enough,
            on_drawable_surface=on_drawable_surface,
            edge_ahead=edge_ahead,
            flow_dx_px=flow_dx,
            flow_dy_px=flow_dy,
            flow_dtheta_rad=flow_dtheta,
            annotated_bgr=annotated,
        )
