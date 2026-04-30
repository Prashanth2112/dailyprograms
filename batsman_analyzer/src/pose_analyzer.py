import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


@dataclass
class StanceMetrics:
    frame_number: int
    stance_width: float          # normalized ankle-to-ankle distance
    head_stability_x: float      # head x position (normalized)
    head_stability_y: float      # head y position (normalized)
    shoulder_angle: float        # degrees from horizontal
    hip_angle: float             # degrees from horizontal
    weight_distribution: float   # -1 (back) to 1 (forward)
    bat_position_x: float        # normalized wrist x
    bat_position_y: float        # normalized wrist y
    front_knee_angle: float      # degrees
    back_knee_angle: float       # degrees
    body_lean: float             # forward/backward lean angle
    pose_detected: bool = True


@dataclass
class AggregatedStance:
    avg_stance_width: float
    stance_width_variance: float
    head_stability_score: float      # 0-10
    avg_weight_distribution: float
    weight_distribution_variance: float
    avg_shoulder_angle: float
    avg_hip_angle: float
    avg_front_knee_angle: float
    avg_bat_height: float            # 0=low, 1=high
    body_lean_consistency: float     # 0-10
    overall_consistency_score: float # 0-10
    frames_with_pose: int
    total_frames: int
    warnings: List[str] = field(default_factory=list)


class PoseAnalyzer:
    def __init__(self):
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.metrics_history: List[StanceMetrics] = []

    def analyze_frame(self, frame: np.ndarray, frame_number: int) -> Optional[StanceMetrics]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if not results.pose_landmarks:
            return StanceMetrics(
                frame_number=frame_number,
                stance_width=0, head_stability_x=0, head_stability_y=0,
                shoulder_angle=0, hip_angle=0, weight_distribution=0,
                bat_position_x=0, bat_position_y=0,
                front_knee_angle=0, back_knee_angle=0,
                body_lean=0, pose_detected=False,
            )

        lm = results.pose_landmarks.landmark
        L = mp_pose.PoseLandmark

        def pt(landmark):
            return np.array([lm[landmark].x, lm[landmark].y])

        left_ankle  = pt(L.LEFT_ANKLE)
        right_ankle = pt(L.RIGHT_ANKLE)
        left_shoulder  = pt(L.LEFT_SHOULDER)
        right_shoulder = pt(L.RIGHT_SHOULDER)
        left_hip  = pt(L.LEFT_HIP)
        right_hip = pt(L.RIGHT_HIP)
        left_knee  = pt(L.LEFT_KNEE)
        right_knee = pt(L.RIGHT_KNEE)
        left_wrist  = pt(L.LEFT_WRIST)
        right_wrist = pt(L.RIGHT_WRIST)
        nose = pt(L.NOSE)

        # Stance width
        stance_width = float(np.linalg.norm(left_ankle - right_ankle))

        # Shoulder angle
        d = right_shoulder - left_shoulder
        shoulder_angle = float(np.degrees(np.arctan2(d[1], d[0])))

        # Hip angle
        d = right_hip - left_hip
        hip_angle = float(np.degrees(np.arctan2(d[1], d[0])))

        # Weight distribution: positive = forward, negative = back
        feet_mid_x = float((left_ankle[0] + right_ankle[0]) / 2)
        hip_mid_x  = float((left_hip[0]  + right_hip[0])  / 2)
        weight_distribution = float((hip_mid_x - feet_mid_x) * 10)

        # Bat position (average wrist)
        bat_x = float((left_wrist[0] + right_wrist[0]) / 2)
        bat_y = float((left_wrist[1] + right_wrist[1]) / 2)

        # Front knee angle (left leg assumed front for right-handed batsman)
        def knee_angle(hip, knee, ankle):
            v1 = hip - knee
            v2 = ankle - knee
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            return float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))

        front_knee_angle = knee_angle(left_hip, left_knee, left_ankle)
        back_knee_angle  = knee_angle(right_hip, right_knee, right_ankle)

        # Body lean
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
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        annotated = frame.copy()
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                annotated,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
            )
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

        # Head stability: lower variance = higher score
        head_var = s(head_x) + s(head_y)
        head_stability_score = float(max(0, min(10, 10 - head_var * 100)))

        # Body lean consistency
        lean_std = s(body_leans)
        lean_consistency = float(max(0, min(10, 10 - lean_std * 0.5)))

        # Overall consistency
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
            avg_bat_height=float(1 - avg_bat_y),  # invert: lower y = higher position
            body_lean_consistency=lean_consistency,
            overall_consistency_score=overall,
            frames_with_pose=len(detected),
            total_frames=len(self.metrics_history),
            warnings=warnings,
        )

    def close(self):
        self.pose.close()
