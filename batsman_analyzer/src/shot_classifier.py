import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from .pose_analyzer import StanceMetrics


@dataclass
class ShotResult:
    delivery_line: str
    delivery_length: str
    shot_type: str
    quality: str          # excellent | good | average | poor
    quality_score: float  # 0-10
    head_stable: bool
    body_rotation: float
    trigger_movement: float
    frame_start: int
    frame_end: int


@dataclass
class BatsmanProfile:
    total_deliveries: int
    shots: List[ShotResult] = field(default_factory=list)

    @property
    def quality_counts(self) -> Dict[str, int]:
        counts = {"excellent": 0, "good": 0, "average": 0, "poor": 0}
        for s in self.shots:
            counts[s.quality] = counts.get(s.quality, 0) + 1
        return counts

    @property
    def line_length_matrix(self) -> Dict[str, Dict[str, int]]:
        """Returns {line: {length: count}}"""
        matrix: Dict[str, Dict[str, int]] = {}
        for s in self.shots:
            if s.delivery_line not in matrix:
                matrix[s.delivery_line] = {}
            matrix[s.delivery_line][s.delivery_length] = (
                matrix[s.delivery_line].get(s.delivery_length, 0) + 1
            )
        return matrix

    @property
    def quality_by_zone(self) -> Dict[str, Dict[str, float]]:
        """Returns {line: {length: avg_quality_score}}"""
        scores: Dict[str, Dict[str, List[float]]] = {}
        for s in self.shots:
            if s.delivery_line not in scores:
                scores[s.delivery_line] = {}
            if s.delivery_length not in scores[s.delivery_line]:
                scores[s.delivery_line][s.delivery_length] = []
            scores[s.delivery_line][s.delivery_length].append(s.quality_score)

        result: Dict[str, Dict[str, float]] = {}
        for line, lengths in scores.items():
            result[line] = {length: float(np.mean(vals)) for length, vals in lengths.items()}
        return result

    @property
    def shot_type_distribution(self) -> Dict[str, int]:
        dist: Dict[str, int] = {}
        for s in self.shots:
            dist[s.shot_type] = dist.get(s.shot_type, 0) + 1
        return dist

    @property
    def strength_zones(self) -> List[str]:
        zones = []
        qbz = self.quality_by_zone
        for line, lengths in qbz.items():
            for length, score in lengths.items():
                if score >= 7.0:
                    zones.append(f"{line} / {length}")
        return zones

    @property
    def weakness_zones(self) -> List[str]:
        zones = []
        qbz = self.quality_by_zone
        for line, lengths in qbz.items():
            for length, score in lengths.items():
                if score < 4.0:
                    zones.append(f"{line} / {length}")
        return zones


SHOT_MAP = {
    # (line, length): shot_type
    ("wide_off", "full_toss"):     "Cover Drive",
    ("wide_off", "full"):          "Cover Drive",
    ("wide_off", "good_length"):   "Cut Shot",
    ("wide_off", "short_of_good"): "Cut Shot",
    ("wide_off", "short"):         "Cut Shot",
    ("off", "full_toss"):          "Off Drive",
    ("off", "full"):               "Off Drive",
    ("off", "good_length"):        "Forward Defensive",
    ("off", "short_of_good"):      "Cut Shot",
    ("off", "short"):              "Cut Shot",
    ("middle", "full_toss"):       "Straight Drive",
    ("middle", "full"):            "Straight Drive",
    ("middle", "good_length"):     "Forward Defensive",
    ("middle", "short_of_good"):   "Back Foot Punch",
    ("middle", "short"):           "Pull Shot",
    ("leg", "full_toss"):          "Flick",
    ("leg", "full"):               "On Drive",
    ("leg", "good_length"):        "Flick",
    ("leg", "short_of_good"):      "Pull Shot",
    ("leg", "short"):              "Pull Shot",
    ("wide_leg", "full_toss"):     "Sweep",
    ("wide_leg", "full"):          "Sweep",
    ("wide_leg", "good_length"):   "Sweep",
    ("wide_leg", "short_of_good"): "Pull Shot",
    ("wide_leg", "short"):         "Hook Shot",
}


class ShotClassifier:
    def classify(
        self,
        pose_sequence: List[StanceMetrics],
        delivery_line: str,
        delivery_length: str,
        frame_start: int,
        frame_end: int,
    ) -> Optional[ShotResult]:
        detected = [p for p in pose_sequence if p.pose_detected]
        if len(detected) < 3:
            return None

        # Body rotation from first to last detected frame
        first_angle = detected[0].shoulder_angle
        last_angle  = detected[-1].shoulder_angle
        body_rotation = abs(last_angle - first_angle)

        # Head stability
        head_x_vals = [p.head_stability_x for p in detected]
        head_y_vals = [p.head_stability_y for p in detected]
        head_var = float(np.var(head_x_vals) + np.var(head_y_vals))
        head_stable = head_var < 0.002

        # Trigger movement: weight distribution change before shot
        weight_vals = [p.weight_distribution for p in detected]
        trigger = float(abs(max(weight_vals) - min(weight_vals)))

        # Shot type lookup
        key = (delivery_line, delivery_length)
        shot_type = SHOT_MAP.get(key, "Undefined Shot")

        # Refine by body rotation (over-rotation may indicate mistimed shot)
        if body_rotation > 90:
            shot_type += " (Over-rotated)"

        # Quality scoring
        score = self._score_shot(
            head_stable, body_rotation, trigger,
            delivery_line, delivery_length,
        )

        if score >= 8:
            quality = "excellent"
        elif score >= 6:
            quality = "good"
        elif score >= 4:
            quality = "average"
        else:
            quality = "poor"

        return ShotResult(
            delivery_line=delivery_line,
            delivery_length=delivery_length,
            shot_type=shot_type,
            quality=quality,
            quality_score=score,
            head_stable=head_stable,
            body_rotation=body_rotation,
            trigger_movement=trigger,
            frame_start=frame_start,
            frame_end=frame_end,
        )

    def _score_shot(
        self,
        head_stable: bool,
        body_rotation: float,
        trigger: float,
        line: str,
        length: str,
    ) -> float:
        score = 5.0  # base

        # Head stability is most important (±3 points)
        if head_stable:
            score += 3.0
        else:
            score -= 2.0

        # Body rotation appropriateness (±2 points)
        if length in ("full_toss", "full"):
            # Drives need good rotation (40-80 degrees)
            if 40 <= body_rotation <= 80:
                score += 2.0
            elif 20 <= body_rotation < 40 or 80 < body_rotation <= 100:
                score += 0.5
            else:
                score -= 1.0
        elif length in ("short", "short_of_good"):
            # Pull/cut shots: 30-70 degrees
            if 30 <= body_rotation <= 70:
                score += 2.0
            else:
                score += 0.5
        else:
            # Defensive or good-length: moderate rotation OK
            if 10 <= body_rotation <= 50:
                score += 1.5

        # Trigger movement (±1 point)
        if 0.05 <= trigger <= 0.4:
            score += 1.0
        elif trigger > 0.6:
            score -= 0.5

        return float(np.clip(score, 0, 10))
