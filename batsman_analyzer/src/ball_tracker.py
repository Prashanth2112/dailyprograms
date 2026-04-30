import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

# YOLOv8 COCO class index for "sports ball" (covers cricket / tennis / soccer balls)
_COCO_SPORTS_BALL = 32
_YOLO_MODEL = "yolov8n.pt"   # ~6 MB, auto-downloaded by ultralytics on first use
_YOLO_CONF  = 0.20            # low threshold — cricket balls are small
_TRACKER_MAX_MISS = 6         # frames without YOLO before giving up on CSRT


@dataclass
class BallDetection:
    x: float          # normalized [0, 1]
    y: float          # normalized [0, 1]
    radius: float     # normalized
    confidence: float
    frame_number: int
    source: str = "yolo"   # "yolo" | "tracker"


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


def _load_yolo():
    """Load YOLOv8-nano; ultralytics downloads the weights automatically."""
    try:
        from ultralytics import YOLO
        return YOLO(_YOLO_MODEL)
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for AI ball tracking: "
            "pip install ultralytics>=8.0.0"
        ) from exc


class BallTracker:
    """
    AI-powered cricket ball tracker.

    Detection pipeline:
      1. YOLOv8-nano predicts 'sports ball' bounding boxes for the frame.
      2. Highest-confidence detection is converted to a BallDetection.
      3. When YOLO misses (ball partially occluded / blurred), a CSRT visual
         tracker fills the gap for up to _TRACKER_MAX_MISS consecutive frames.
      4. If CSRT also loses the ball the tracker is reset and we wait for the
         next YOLO hit.

    The `ball_color` parameter is accepted for API compatibility but is no
    longer used — the neural detector is color-agnostic.
    """

    def __init__(self, ball_color: str = "auto"):
        self.ball_color = ball_color   # kept for caller compatibility
        self.detections: List[BallDetection] = []
        self._model = _load_yolo()
        self._cv_tracker = None
        self._tracking = False
        self._missed = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_ball(self, frame: np.ndarray, frame_number: int) -> Optional[BallDetection]:
        det = self._yolo_detect(frame, frame_number)

        if det:
            self._init_csrt(frame, det)
            self._missed = 0
            self.detections.append(det)
            return det

        # YOLO missed — try CSRT tracker
        if self._tracking and self._missed < _TRACKER_MAX_MISS:
            det = self._csrt_update(frame, frame_number)
            if det:
                self._missed += 1
                self.detections.append(det)
                return det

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
        color = (0, 255, 255) if detection.source == "yolo" else (0, 165, 255)
        cv2.circle(annotated, (cx, cy), r, color, 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
        label = f"{detection.source} {detection.confidence:.2f}"
        cv2.putText(annotated, label, (cx + r + 2, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return annotated

    def analyze_trajectory(self) -> DeliveryAnalysis:
        if len(self.detections) < 2:
            return DeliveryAnalysis(
                delivery_line="unknown", delivery_length="unknown",
                bounce_point=None, detections=self.detections, confidence=0.0,
            )

        dets = sorted(self.detections, key=lambda d: d.frame_number)

        # Bounce point — y reaches a local maximum (ball lowest on screen)
        bounce_point = None
        for i in range(1, len(dets) - 1):
            if dets[i].y > dets[i - 1].y and dets[i].y > dets[i + 1].y:
                bounce_point = (dets[i].x, dets[i].y)
                break

        # Delivery line from average x in last 40 % of trajectory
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

        # Delivery length from bounce-point y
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
            if dy < 0.1:
                length = "full_toss"
            elif dy < 0.3:
                length = "full"
            else:
                length = "good_length"

        # Weight YOLO detections higher than tracker in confidence
        confs = [d.confidence if d.source == "yolo" else d.confidence * 0.6
                 for d in dets]
        confidence = float(np.mean(confs))

        return DeliveryAnalysis(
            delivery_line=line,
            delivery_length=length,
            bounce_point=bounce_point,
            detections=dets,
            confidence=confidence,
        )

    def reset(self):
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
                    x=cx / w,
                    y=cy / h,
                    radius=radius / min(w, h),
                    confidence=conf,
                    frame_number=frame_number,
                    source="yolo",
                )

        return best

    def _init_csrt(self, frame: np.ndarray, det: BallDetection):
        h, w = frame.shape[:2]
        r  = max(8, det.radius * min(w, h))
        cx = det.x * w
        cy = det.y * h
        bbox = (int(cx - r), int(cy - r), int(2 * r), int(2 * r))
        self._cv_tracker = cv2.TrackerCSRT_create()
        self._cv_tracker.init(frame, bbox)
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
        cx = x + bw / 2
        cy = y + bh / 2
        radius = (bw + bh) / 4
        return BallDetection(
            x=cx / w,
            y=cy / h,
            radius=radius / min(w, h),
            confidence=0.45,
            frame_number=frame_number,
            source="tracker",
        )
