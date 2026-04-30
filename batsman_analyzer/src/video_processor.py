import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable
from pathlib import Path

from .pose_analyzer import PoseAnalyzer, StanceMetrics, AggregatedStance
from .ball_tracker import BallTracker, BallDetection, DeliveryAnalysis
from .shot_classifier import ShotClassifier, ShotResult, BatsmanProfile


@dataclass
class ProcessingResult:
    stance_data: Optional[AggregatedStance]
    profile: BatsmanProfile
    annotated_frames: List[np.ndarray] = field(default_factory=list)
    fps: float = 25.0
    duration_seconds: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    ball_detection_rate: float = 0.0


def process_video(
    video_path: str,
    ball_color: str = "auto",
    sample_every: int = 3,
    max_frames: int = 600,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    save_annotated: bool = True,
) -> ProcessingResult:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = min(total, max_frames * sample_every)

    pose_analyzer  = PoseAnalyzer()
    ball_tracker   = BallTracker(ball_color=ball_color)
    shot_classifier = ShotClassifier()

    annotated_frames: List[np.ndarray] = []
    pose_window: List[StanceMetrics] = []
    balls_detected = 0
    frame_idx = 0
    processed = 0

    # Delivery segmentation: collect poses between "ball released" events.
    # Simple heuristic: reset every 2 seconds of video (assuming ~1 delivery per 2s in highlight clips)
    delivery_window_size = int(fps * 2)
    delivery_start_frame = 0
    all_shot_results: List[ShotResult] = []
    deliveries_analyzed = 0

    _report_progress(progress_callback, 0.0, "Starting video processing…")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx > max_frames * sample_every:
            break

        # Sample every N frames
        if frame_idx % sample_every != 0:
            continue

        processed += 1
        progress = min(0.95, processed / (total / sample_every + 1))
        _report_progress(progress_callback, progress, f"Analysing frame {frame_idx}…")

        # Resize for faster processing
        h, w = frame.shape[:2]
        scale = min(1.0, 640 / max(w, h))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        # Pose analysis
        metrics = pose_analyzer.analyze_frame(frame, frame_idx)
        if metrics:
            pose_window.append(metrics)

        # Ball detection
        ball = ball_tracker.detect_ball(frame, frame_idx)
        if ball:
            balls_detected += 1

        # Annotate frame
        if save_annotated and processed % 5 == 0:
            ann = pose_analyzer.get_annotated_frame(frame)
            if ball:
                ann = ball_tracker.draw_detection(ann, ball)
            annotated_frames.append(ann)

        # Classify delivery when window is full
        if frame_idx - delivery_start_frame >= delivery_window_size:
            if len(pose_window) >= 5 and len(ball_tracker.detections) >= 2:
                traj = ball_tracker.analyze_trajectory()
                shot = shot_classifier.classify(
                    pose_window,
                    traj.delivery_line,
                    traj.delivery_length,
                    delivery_start_frame,
                    frame_idx,
                )
                if shot:
                    all_shot_results.append(shot)
                    deliveries_analyzed += 1

            # Reset for next delivery
            pose_window = []
            ball_tracker.reset()
            delivery_start_frame = frame_idx

    cap.release()

    # Process any remaining window
    if len(pose_window) >= 5 and len(ball_tracker.detections) >= 2:
        traj = ball_tracker.analyze_trajectory()
        shot = shot_classifier.classify(
            pose_window,
            traj.delivery_line,
            traj.delivery_length,
            delivery_start_frame,
            frame_idx,
        )
        if shot:
            all_shot_results.append(shot)
            deliveries_analyzed += 1

    pose_analyzer.close()

    _report_progress(progress_callback, 1.0, "Analysis complete.")

    stance = pose_analyzer.aggregate()
    profile = BatsmanProfile(
        total_deliveries=deliveries_analyzed,
        shots=all_shot_results,
    )
    ball_detection_rate = balls_detected / max(processed, 1)

    return ProcessingResult(
        stance_data=stance,
        profile=profile,
        annotated_frames=annotated_frames,
        fps=fps,
        duration_seconds=total / fps,
        total_frames=total,
        processed_frames=processed,
        ball_detection_rate=ball_detection_rate,
    )


def _report_progress(cb: Optional[Callable], progress: float, message: str):
    if cb:
        cb(progress, message)
