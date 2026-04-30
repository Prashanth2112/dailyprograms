import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

# YOLOv8 COCO class index for "sports ball"
_COCO_SPORTS_BALL = 32
_YOLO_MODEL       = "yolov8n.pt"   # ~6 MB, auto-downloaded on first use
_YOLO_CONF        = 0.18           # keep low — cricket/tennis balls are small
_TRACKER_MAX_MISS = 6              # CSRT frames before giving up


@dataclass
class BallDetection:
    x: float          # normalized [0, 1]
    y: float          # normalized [0, 1]
    radius: float     # normalized
    confidence: float
    frame_number: int
    source: str = "yolo"   # "yolo" | "motion" | "tracker"


@dataclass
class DeliveryAnalysis:
    delivery_line: str    # wide_off | off | middle | leg | wide_leg | unknown
    delivery_length: str  # full_toss | full | good_length | short_of_good | short | unknown
    bounce_point: Optional[Tuple[float, float]]
    detections: List[BallDetection]
    confidence: float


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


def _load_yolo():
    try:
        from ultralytics import YOLO
        return YOLO(_YOLO_MODEL)
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required: pip install ultralytics>=8.0.0"
        ) from exc


class BallTracker:
    """
    Three-tier AI ball tracker — works for red, white, pink cricket balls
    and yellow tennis cricket balls.

    Tier 1 — YOLOv8 (neural network):
        Detects COCO 'sports ball' class. Best for clearly visible balls.

    Tier 2 — MOG2 motion detector (Gaussian mixture model):
        Learns the background statistically each frame and flags fast-moving
        circular blobs. Color-agnostic — catches yellow tennis balls, blurry
        red balls, anything that moves differently from the background.
        Falls back to this when YOLO confidence is too low.

    Tier 3 — CSRT visual tracker:
        Discriminative correlation filter. Bridges gaps where both YOLO and
        MOG2 miss the ball (e.g. during the bowler's run-up occlusion).

    The `ball_color` parameter is accepted for API compatibility but detection
    is fully color-agnostic across all three tiers.
    """

    def __init__(self, ball_color: str = "auto"):
        self.ball_color = ball_color
        self.detections: List[BallDetection] = []
        self._model = _load_yolo()

        # MOG2 — history=80 frames adapts quickly to camera pans
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=80, varThreshold=40, detectShadows=False
        )
        self._morph_kernel = np.ones((3, 3), np.uint8)

        self._cv_tracker = None
        self._tracking = False
        self._missed = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_ball(self, frame: np.ndarray, frame_number: int) -> Optional[BallDetection]:
        # Always feed MOG2 even if YOLO succeeds — keeps background model fresh
        motion_det = self._motion_detect(frame, frame_number)

        yolo_det = self._yolo_detect(frame, frame_number)

        # Tier 1: YOLO wins when confident
        if yolo_det and yolo_det.confidence >= _YOLO_CONF:
            self._init_csrt(frame, yolo_det)
            self._missed = 0
            self.detections.append(yolo_det)
            return yolo_det

        # Tier 2: MOG2 motion detection (color-agnostic)
        if motion_det:
            # If YOLO also got a low-confidence hit near the motion candidate,
            # boost the motion detection's confidence
            if yolo_det and self._nearby(motion_det, yolo_det):
                motion_det.confidence = min(0.75, motion_det.confidence + 0.2)
                motion_det.source = "yolo+motion"
            self._init_csrt(frame, motion_det)
            self._missed = 0
            self.detections.append(motion_det)
            return motion_det

        # Tier 3: CSRT visual tracker
        if self._tracking and self._missed < _TRACKER_MAX_MISS:
            tracker_det = self._csrt_update(frame, frame_number)
            if tracker_det:
                self._missed += 1
                self.detections.append(tracker_det)
                return tracker_det

        self._missed += 1
        if self._missed >= _TRACKER_MAX_MISS:
            self._tracking = False
        return None

    def draw_detection(self, frame: np.ndarray, detection: BallDetection) -> np.ndarray:
        h, w = frame.shape[:2]
        cx = int(detection.x * w)
        cy = int(detection.y * h)
        r  = max(6, int(detection.radius * min(w, h)))
        annotated = frame.copy()

        if "yolo" in detection.source and "motion" in detection.source:
            color = (0, 255, 0)     # green — both agreed
        elif detection.source == "yolo":
            color = (0, 255, 255)   # yellow — YOLO only
        elif detection.source == "motion":
            color = (255, 165, 0)   # blue — MOG2 only
        else:
            color = (0, 165, 255)   # orange — tracker

        cv2.circle(annotated, (cx, cy), r, color, 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
        cv2.putText(annotated, f"{detection.source} {detection.confidence:.2f}",
                    (cx + r + 2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    color, 1, cv2.LINE_AA)
        return annotated

    def analyze_trajectory(self) -> DeliveryAnalysis:
        if len(self.detections) < 2:
            return DeliveryAnalysis(
                delivery_line="unknown", delivery_length="unknown",
                bounce_point=None, detections=self.detections, confidence=0.0,
            )

        dets = sorted(self.detections, key=lambda d: d.frame_number)

        bounce_point = None
        for i in range(1, len(dets) - 1):
            if dets[i].y > dets[i - 1].y and dets[i].y > dets[i + 1].y:
                bounce_point = (dets[i].x, dets[i].y)
                break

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
            dy = dets[-1].y - dets[0].y if len(dets) >= 2 else 0
            length = "full_toss" if dy < 0.1 else "full" if dy < 0.3 else "good_length"

        # Weight by source quality
        _weight = {"yolo+motion": 1.0, "yolo": 0.9, "motion": 0.75, "tracker": 0.5}
        confs = [d.confidence * _weight.get(d.source, 0.6) for d in dets]
        confidence = float(np.mean(confs))

        return DeliveryAnalysis(
            delivery_line=line,
            delivery_length=length,
            bounce_point=bounce_point,
            detections=dets,
            confidence=confidence,
        )

    def reset(self):
        """Reset per-delivery state. MOG2 background model is kept across deliveries."""
        self.detections = []
        self._cv_tracker = None
        self._tracking = False
        self._missed = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _yolo_detect(self, frame: np.ndarray, frame_number: int) -> Optional[BallDetection]:
        h, w = frame.shape[:2]
        results = self._model.predict(
            frame, verbose=False,
            classes=[_COCO_SPORTS_BALL],
            conf=_YOLO_CONF,
        )
        best: Optional[BallDetection] = None
        best_conf = 0.0
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf <= best_conf:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                radius = ((x2 - x1) + (y2 - y1)) / 4
                best_conf = conf
                best = BallDetection(
                    x=cx / w, y=cy / h,
                    radius=radius / min(w, h),
                    confidence=conf,
                    frame_number=frame_number,
                    source="yolo",
                )
        return best

    def _motion_detect(self, frame: np.ndarray, frame_number: int) -> Optional[BallDetection]:
        """
        MOG2 Gaussian mixture background subtraction.
        Finds fast-moving circular blobs — works for any ball color.
        """
        h, w = frame.shape[:2]
        fg = self._mog2.apply(frame)

        # Clean mask — remove noise and shadow artefacts
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  self._morph_kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._morph_kernel)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[BallDetection] = None
        best_score = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 25 or area > 5000:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri < 1:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity < 0.35:   # must be roughly circular
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            norm_r = radius / min(w, h)
            if not (0.004 < norm_r < 0.09):
                continue

            score = circularity * min(1.0, area / 350.0)
            if score > best_score:
                best_score = score
                best = BallDetection(
                    x=float(cx / w),
                    y=float(cy / h),
                    radius=norm_r,
                    confidence=float(min(0.70, score)),
                    frame_number=frame_number,
                    source="motion",
                )

        return best

    def _init_csrt(self, frame: np.ndarray, det: BallDetection):
        h, w = frame.shape[:2]
        r  = max(8, int(det.radius * min(w, h)))
        cx = int(det.x * w)
        cy = int(det.y * h)
        x0 = max(0, cx - r)
        y0 = max(0, cy - r)
        bw = min(2 * r, w - x0)
        bh = min(2 * r, h - y0)
        self._cv_tracker = cv2.TrackerCSRT_create()
        self._cv_tracker.init(frame, (x0, y0, bw, bh))
        self._tracking = True

    def _csrt_update(self, frame: np.ndarray, frame_number: int) -> Optional[BallDetection]:
        if self._cv_tracker is None:
            return None
        ok, bbox = self._cv_tracker.update(frame)
        if not ok:
            self._tracking = False
            return None
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        return BallDetection(
            x=(x + bw / 2) / w,
            y=(y + bh / 2) / h,
            radius=((bw + bh) / 4) / min(w, h),
            confidence=0.45,
            frame_number=frame_number,
            source="tracker",
        )

    @staticmethod
    def _nearby(a: BallDetection, b: BallDetection, tol: float = 0.08) -> bool:
        return abs(a.x - b.x) < tol and abs(a.y - b.y) < tol
