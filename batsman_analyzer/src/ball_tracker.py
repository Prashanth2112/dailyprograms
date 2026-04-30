import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple


@dataclass
class BallDetection:
    x: float          # normalized [0, 1]
    y: float          # normalized [0, 1]
    radius: float     # normalized
    confidence: float
    frame_number: int


@dataclass
class DeliveryAnalysis:
    delivery_line: str    # wide_off | off | middle | leg | wide_leg | unknown
    delivery_length: str  # full_toss | full | good_length | short_of_good | short | unknown
    bounce_point: Optional[Tuple[float, float]]
    detections: List[BallDetection]
    confidence: float     # 0-1 overall tracking confidence


LINE_LABELS = {
    "wide_off":  "Wide Outside Off",
    "off":       "Outside Off Stump",
    "middle":    "On/Off Stump Line",
    "leg":       "On/Leg Stump Line",
    "wide_leg":  "Wide Down Leg",
    "unknown":   "Unknown",
}

LENGTH_LABELS = {
    "full_toss":     "Full Toss",
    "full":          "Full",
    "good_length":   "Good Length",
    "short_of_good": "Short of Good Length",
    "short":         "Short / Bouncer",
    "unknown":       "Unknown",
}


class BallTracker:
    def __init__(self, ball_color: str = "auto"):
        self.ball_color = ball_color
        self.detections: List[BallDetection] = []

        # Red ball HSV ranges
        self._red1_lo = np.array([0,   120, 70])
        self._red1_hi = np.array([10,  255, 255])
        self._red2_lo = np.array([160, 120, 70])
        self._red2_hi = np.array([180, 255, 255])

        # White ball HSV ranges
        self._white_lo = np.array([0,   0, 200])
        self._white_hi = np.array([180, 30, 255])

        # Pink ball HSV ranges
        self._pink_lo = np.array([140, 50, 150])
        self._pink_hi = np.array([170, 255, 255])

    def detect_ball(self, frame: np.ndarray, frame_number: int) -> Optional[BallDetection]:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Build mask based on selected color
        if self.ball_color == "red" or self.ball_color == "auto":
            m1 = cv2.inRange(hsv, self._red1_lo, self._red1_hi)
            m2 = cv2.inRange(hsv, self._red2_lo, self._red2_hi)
            mask = cv2.bitwise_or(m1, m2)
        elif self.ball_color == "white":
            mask = cv2.inRange(hsv, self._white_lo, self._white_hi)
        elif self.ball_color == "pink":
            mask = cv2.inRange(hsv, self._pink_lo, self._pink_hi)
        else:
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        if self.ball_color == "auto":
            white_mask = cv2.inRange(hsv, self._white_lo, self._white_hi)
            mask = cv2.bitwise_or(mask, white_mask)

        # Clean up mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[BallDetection] = None
        best_score = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 20 or area > 5000:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri == 0:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity < 0.4:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            min_dim = min(w, h)
            norm_radius = radius / min_dim

            if not (0.005 < norm_radius < 0.08):
                continue

            score = circularity * min(1.0, area / 300)
            if score > best_score:
                best_score = score
                best = BallDetection(
                    x=float(cx / w),
                    y=float(cy / h),
                    radius=norm_radius,
                    confidence=float(circularity),
                    frame_number=frame_number,
                )

        if best:
            self.detections.append(best)
        return best

    def draw_detection(self, frame: np.ndarray, detection: BallDetection) -> np.ndarray:
        h, w = frame.shape[:2]
        cx = int(detection.x * w)
        cy = int(detection.y * h)
        r  = int(detection.radius * min(w, h))
        annotated = frame.copy()
        cv2.circle(annotated, (cx, cy), r, (0, 255, 255), 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
        return annotated

    def analyze_trajectory(self) -> DeliveryAnalysis:
        if len(self.detections) < 2:
            return DeliveryAnalysis(
                delivery_line="unknown", delivery_length="unknown",
                bounce_point=None, detections=self.detections, confidence=0.0,
            )

        dets = sorted(self.detections, key=lambda d: d.frame_number)

        # Find bounce point (y reaches local maximum, i.e. ball is lowest on screen)
        bounce_point = None
        for i in range(1, len(dets) - 1):
            if dets[i].y > dets[i-1].y and dets[i].y > dets[i+1].y:
                bounce_point = (dets[i].x, dets[i].y)
                break

        # Delivery line from average x in last 40% of trajectory
        cut = max(1, int(len(dets) * 0.6))
        avg_x = float(np.mean([d.x for d in dets[cut:]]))

        if avg_x < 0.28:
            line = "wide_off"
        elif avg_x < 0.42:
            line = "off"
        elif avg_x < 0.58:
            line = "middle"
        elif avg_x < 0.72:
            line = "leg"
        else:
            line = "wide_leg"

        # Delivery length from bounce point y (higher y = ball lands closer to batsman)
        if bounce_point:
            bp_y = bounce_point[1]
            if bp_y < 0.35:
                length = "full_toss"
            elif bp_y < 0.50:
                length = "full"
            elif bp_y < 0.65:
                length = "good_length"
            elif bp_y < 0.80:
                length = "short_of_good"
            else:
                length = "short"
        else:
            # Estimate from trajectory steepness
            if len(dets) >= 2:
                dy = dets[-1].y - dets[0].y
                if dy < 0.1:
                    length = "full_toss"
                elif dy < 0.3:
                    length = "full"
                else:
                    length = "good_length"
            else:
                length = "unknown"

        confidence = float(np.mean([d.confidence for d in dets]))

        return DeliveryAnalysis(
            delivery_line=line,
            delivery_length=length,
            bounce_point=bounce_point,
            detections=dets,
            confidence=confidence,
        )

    def reset(self):
        self.detections = []
