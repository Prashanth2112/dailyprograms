import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmark
from dataclasses import dataclass, field
from typing import Optional, List


# Pose connections (subset of MediaPipe's full skeleton, sufficient for visualization)
POSE_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15),
    # Right arm
    (12, 14), (14, 16),
    # Left leg
    (23, 25), (25, 27), (27, 29), (29, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (30, 32),
]


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_PATH = Path(__file__).parent.parent / ".cache" / "pose_landmarker_full.task"


def _ensure_model() -> str:
    if MODEL_PATH.exists():
        return str(MODEL_PATH)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe pose model to {MODEL_PATH}…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


@dataclass
class StanceMetrics:
    frame_number: int
    stance_width: float
    head_stability_x: float
    head_stability_y: float
    shoulder_angle: float
    hip_angle: float
    weight_distribution: float
    bat_position_x: float
    bat_position_y: float
    front_knee_angle: float
    back_knee_angle: float
    body_lean: float
    pose_detected: bool = True


@dataclass
class AggregatedStance:
    avg_stance_width: float
    stance_width_variance: float
    head_stability_score: float
    avg_weight_distribution: float
    weight_distribution_variance: float
    avg_shoulder_angle: float
    avg_hip_angle: float
    avg_front_knee_angle: float
    avg_bat_height: float
    body_lean_consistency: float
    overall_consistency_score: float
    frames_with_pose: int
    total_frames: int
    warnings: List[str] = field(default_factory=list)


class PoseAnalyzer:
    def __init__(self):
        model_path = _ensure_model()
        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=3,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.metrics_history: List[StanceMetrics] = []
        self._last_landmarks = None

    def _detect(self, frame: np.ndarray, frame_number: int):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(mp_image, int(frame_number * 33))
        return self._select_batsman_pose(result.pose_landmarks)

    def _select_batsman_pose(self, pose_landmarks_list):
        """
        From up to 3 detected poses, pick the batsman.

        The batsman stands at the crease — horizontally centered in a side-on
        camera, feet near the bottom of the frame, body fully upright.
        A wicket keeper crouches (smaller nose-to-ankle span); an umpire
        stands to the side (feet far from horizontal center).
        """
        if not pose_landmarks_list:
            return None
        if len(pose_landmarks_list) == 1:
            return pose_landmarks_list[0]

        best = None
        best_score = float("-inf")

        for landmarks in pose_landmarks_list:
            la = landmarks[PoseLandmark.LEFT_ANKLE.value]
            ra = landmarks[PoseLandmark.RIGHT_ANKLE.value]
            nose = landmarks[PoseLandmark.NOSE.value]
            lh = landmarks[PoseLandmark.LEFT_HIP.value]
            rh = landmarks[PoseLandmark.RIGHT_HIP.value]

            avg_foot_x = (la.x + ra.x) / 2
            avg_foot_y = (la.y + ra.y) / 2

            # 1. Horizontal center — batsman is near the middle of the frame
            center_score = 1.0 - 2.0 * abs(avg_foot_x - 0.5)

            # 2. Feet near the ground — batsman's feet are low in the frame
            foot_low_score = avg_foot_y

            # 3. Upright body — large vertical span from nose to feet
            #    Keeper crouches → small span; umpire may be partly off-frame
            body_span = avg_foot_y - nose.y
            upright_score = min(1.0, max(0.0, body_span / 0.55))

            score = 0.4 * center_score + 0.3 * foot_low_score + 0.3 * upright_score
            if score > best_score:
                best_score = score
                best = landmarks

        return best

    def analyze_frame(self, frame: np.ndarray, frame_number: int) -> Optional[StanceMetrics]:
        landmarks = self._detect(frame, frame_number)
        self._last_landmarks = landmarks

        if not landmarks:
            metrics = StanceMetrics(
                frame_number=frame_number,
                stance_width=0, head_stability_x=0, head_stability_y=0,
                shoulder_angle=0, hip_angle=0, weight_distribution=0,
                bat_position_x=0, bat_position_y=0,
                front_knee_angle=0, back_knee_angle=0,
                body_lean=0, pose_detected=False,
            )
            self.metrics_history.append(metrics)
            return metrics

        def pt(idx: int) -> np.ndarray:
            lm = landmarks[idx]
            return np.array([lm.x, lm.y])

        left_ankle    = pt(PoseLandmark.LEFT_ANKLE.value)
        right_ankle   = pt(PoseLandmark.RIGHT_ANKLE.value)
        left_shoulder = pt(PoseLandmark.LEFT_SHOULDER.value)
        right_shoulder = pt(PoseLandmark.RIGHT_SHOULDER.value)
        left_hip   = pt(PoseLandmark.LEFT_HIP.value)
        right_hip  = pt(PoseLandmark.RIGHT_HIP.value)
        left_knee  = pt(PoseLandmark.LEFT_KNEE.value)
        right_knee = pt(PoseLandmark.RIGHT_KNEE.value)
        left_wrist  = pt(PoseLandmark.LEFT_WRIST.value)
        right_wrist = pt(PoseLandmark.RIGHT_WRIST.value)
        nose = pt(PoseLandmark.NOSE.value)

        stance_width = float(np.linalg.norm(left_ankle - right_ankle))

        d = right_shoulder - left_shoulder
        shoulder_angle = float(np.degrees(np.arctan2(d[1], d[0])))

        d = right_hip - left_hip
        hip_angle = float(np.degrees(np.arctan2(d[1], d[0])))

        feet_mid_x = float((left_ankle[0] + right_ankle[0]) / 2)
        hip_mid_x  = float((left_hip[0] + right_hip[0]) / 2)
        weight_distribution = float((hip_mid_x - feet_mid_x) * 10)

        bat_x = float((left_wrist[0] + right_wrist[0]) / 2)
        bat_y = float((left_wrist[1] + right_wrist[1]) / 2)

        def knee_angle(hip, knee, ankle):
            v1 = hip - knee
            v2 = ankle - knee
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            return float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))

        front_knee_angle = knee_angle(left_hip, left_knee, left_ankle)
        back_knee_angle  = knee_angle(right_hip, right_knee, right_ankle)

        shoulder_mid = (left_shoulder + right_shoulder) / 2
        hip_mid      = (left_hip + right_hip) / 2
        d = shoulder_mid - hip_mid
        body_lean = float(np.degrees(np.arctan2(d[0], -d[1])))

        metrics = StanceMetrics(
            frame_number=frame_number,
            stance_width=stance_width,
            head_stability_x=float(nose[0]),
            head_stability_y=float(nose[1]),
            shoulder_angle=shoulder_angle,
            hip_angle=hip_angle,
            weight_distribution=weight_distribution,
            bat_position_x=bat_x,
            bat_position_y=bat_y,
            front_knee_angle=front_knee_angle,
            back_knee_angle=back_knee_angle,
            body_lean=body_lean,
            pose_detected=True,
        )
        self.metrics_history.append(metrics)
        return metrics

    def get_annotated_frame(self, frame: np.ndarray) -> np.ndarray:
        """Draws skeleton from the most recently-analyzed frame's landmarks."""
        annotated = frame.copy()
        if not self._last_landmarks:
            return annotated

        h, w = annotated.shape[:2]
        landmarks = self._last_landmarks

        # Draw connections
        for a, b in POSE_CONNECTIONS:
            la, lb = landmarks[a], landmarks[b]
            pa = (int(la.x * w), int(la.y * h))
            pb = (int(lb.x * w), int(lb.y * h))
            cv2.line(annotated, pa, pb, (245, 117, 66), 2)

        # Draw landmarks
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(annotated, (cx, cy), 4, (245, 66, 230), -1)

        return annotated

    def aggregate(self) -> Optional[AggregatedStance]:
        detected = [m for m in self.metrics_history if m.pose_detected]
        if not detected:
            return None

        def s(vals):
            return float(np.std(vals)) if len(vals) > 1 else 0.0

        stance_widths = [m.stance_width for m in detected]
        head_x = [m.head_stability_x for m in detected]
        head_y = [m.head_stability_y for m in detected]
        weights = [m.weight_distribution for m in detected]
        body_leans = [m.body_lean for m in detected]

        head_var = s(head_x) + s(head_y)
        head_stability_score = float(max(0, min(10, 10 - head_var * 100)))

        lean_std = s(body_leans)
        lean_consistency = float(max(0, min(10, 10 - lean_std * 0.5)))

        stance_var = s(stance_widths)
        weight_var = s(weights)
        overall = float(np.mean([
            head_stability_score,
            lean_consistency,
            max(0, min(10, 10 - stance_var * 20)),
            max(0, min(10, 10 - weight_var * 2)),
        ]))

        warnings = []
        avg_width = float(np.mean(stance_widths))
        avg_weight = float(np.mean(weights))
        avg_knee = float(np.mean([m.front_knee_angle for m in detected]))
        avg_bat_y = float(np.mean([m.bat_position_y for m in detected]))

        if avg_width < 0.15:
            warnings.append("Stance is too narrow — increases vulnerability to pace and bounce.")
        elif avg_width > 0.45:
            warnings.append("Stance is very wide — may reduce mobility and footwork.")

        if avg_weight > 0.5:
            warnings.append("Weight consistently too far forward — vulnerable to short-pitched deliveries.")
        elif avg_weight < -0.5:
            warnings.append("Weight consistently back — may struggle against full-pitched deliveries.")

        if head_stability_score < 5:
            warnings.append("Head movement is excessive — keep the head still through the shot.")

        if avg_knee > 170:
            warnings.append("Front knee too straight — limits power generation through the shot.")

        return AggregatedStance(
            avg_stance_width=avg_width,
            stance_width_variance=float(np.var(stance_widths)),
            head_stability_score=head_stability_score,
            avg_weight_distribution=avg_weight,
            weight_distribution_variance=float(np.var(weights)),
            avg_shoulder_angle=float(np.mean([m.shoulder_angle for m in detected])),
            avg_hip_angle=float(np.mean([m.hip_angle for m in detected])),
            avg_front_knee_angle=avg_knee,
            avg_bat_height=float(1 - avg_bat_y),
            body_lean_consistency=lean_consistency,
            overall_consistency_score=overall,
            frames_with_pose=len(detected),
            total_frames=len(self.metrics_history),
            warnings=warnings,
        )

    def close(self):
        self.detector.close()
