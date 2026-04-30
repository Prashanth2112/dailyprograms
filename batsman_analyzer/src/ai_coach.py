import os
import json
from typing import Generator, Optional
import anthropic

from .pose_analyzer import AggregatedStance
from .shot_classifier import BatsmanProfile
from .ball_tracker import LINE_LABELS, LENGTH_LABELS


def _get_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found. Set it in your environment or .env file."
        )
    return anthropic.Anthropic(api_key=api_key)


def build_analysis_report(
    stance: Optional[AggregatedStance],
    profile: Optional[BatsmanProfile],
    video_filename: str,
) -> str:
    lines = [
        "BATSMAN ANALYSIS REPORT",
        "=" * 50,
        f"Video: {video_filename}",
        "",
    ]

    # --- Stance section ---
    if stance:
        detection_pct = (stance.frames_with_pose / max(stance.total_frames, 1)) * 100
        lines += [
            "STANCE & BODY MECHANICS",
            "-" * 30,
            f"Frames analyzed: {stance.total_frames}  |  Pose detected: {stance.frames_with_pose} ({detection_pct:.0f}%)",
            "",
            f"Stance width (normalized):     {stance.avg_stance_width:.3f}  "
            f"(variance: {stance.stance_width_variance:.4f})",
            f"Head stability score:          {stance.head_stability_score:.1f}/10",
            f"Weight distribution:           {stance.avg_weight_distribution:+.2f}  "
            f"({'forward' if stance.avg_weight_distribution > 0 else 'backward'} bias)",
            f"Weight distribution variance:  {stance.weight_distribution_variance:.3f}",
            f"Average shoulder angle:        {stance.avg_shoulder_angle:.1f}°",
            f"Average hip angle:             {stance.avg_hip_angle:.1f}°",
            f"Average front knee angle:      {stance.avg_front_knee_angle:.1f}°  "
            f"({'good bend' if stance.avg_front_knee_angle < 160 else 'too straight'})",
            f"Bat height (0=low, 1=high):    {stance.avg_bat_height:.2f}",
            f"Body lean consistency:         {stance.body_lean_consistency:.1f}/10",
            f"Overall consistency score:     {stance.overall_consistency_score:.1f}/10",
            "",
        ]
        if stance.warnings:
            lines.append("STANCE WARNINGS DETECTED:")
            for w in stance.warnings:
                lines.append(f"  ⚠ {w}")
            lines.append("")
    else:
        lines += ["STANCE: No pose data detected in video.", ""]

    # --- Shot analysis section ---
    if profile and profile.shots:
        lines += [
            "SHOT & DELIVERY ANALYSIS",
            "-" * 30,
            f"Total deliveries classified: {len(profile.shots)}",
            "",
        ]

        # Quality distribution
        qc = profile.quality_counts
        total = sum(qc.values()) or 1
        lines.append("Shot quality distribution:")
        for q, n in qc.items():
            pct = n / total * 100
            lines.append(f"  {q.capitalize():10s}: {n:3d} ({pct:.0f}%)")
        lines.append("")

        # Shot type distribution
        dist = profile.shot_type_distribution
        lines.append("Shot types played:")
        for shot, count in sorted(dist.items(), key=lambda x: -x[1]):
            lines.append(f"  {shot:25s}: {count}")
        lines.append("")

        # Line × Length matrix (count + avg quality)
        qbz = profile.quality_by_zone
        lines.append("Zone analysis (avg quality score 0-10, — = no data):")
        lengths = ["full_toss", "full", "good_length", "short_of_good", "short"]
        col_w = 14
        header = "Line \\ Length  " + "".join(
            LENGTH_LABELS.get(l, l)[:col_w].ljust(col_w) for l in lengths
        )
        lines.append(header)
        for line_key in ["wide_off", "off", "middle", "leg", "wide_leg"]:
            row = LINE_LABELS.get(line_key, line_key)[:18].ljust(18)
            for length_key in lengths:
                score = qbz.get(line_key, {}).get(length_key)
                cell = f"{score:.1f}" if score is not None else "—"
                row += cell.ljust(col_w)
            lines.append(row)
        lines.append("")

        # Strengths and weaknesses
        if profile.strength_zones:
            lines.append("IDENTIFIED STRENGTHS (score ≥ 7.0):")
            for z in profile.strength_zones:
                lines.append(f"  ✓ {z}")
            lines.append("")

        if profile.weakness_zones:
            lines.append("IDENTIFIED WEAKNESSES (score < 4.0):")
            for z in profile.weakness_zones:
                lines.append(f"  ✗ {z}")
            lines.append("")

        # Common patterns
        head_stable_pct = sum(1 for s in profile.shots if s.head_stable) / total * 100
        avg_rotation = float(sum(s.body_rotation for s in profile.shots) / total)
        avg_trigger  = float(sum(s.trigger_movement for s in profile.shots) / total)

        lines += [
            "BEHAVIORAL PATTERNS:",
            f"  Head kept still:        {head_stable_pct:.0f}% of shots",
            f"  Average body rotation:  {avg_rotation:.1f}°",
            f"  Average trigger move:   {avg_trigger:.3f} (normalized)",
            "",
        ]
    else:
        lines += ["SHOT ANALYSIS: Insufficient delivery data detected.", ""]

    return "\n".join(lines)


SYSTEM_PROMPT = """You are a world-class cricket batting coach with 30+ years of experience coaching batsmen
from grassroots to international level. Your coaching philosophy combines biomechanical precision with
practical, on-ground advice.

When analyzing a batsman, you:
1. Identify the most critical technical flaws first and address them in priority order
2. Explain WHY each issue matters and what it causes in match conditions
3. Prescribe specific, named drills (shadow batting, throwdowns, machine drills, etc.)
4. Connect technical advice to match strategy (e.g., which shots to avoid against certain bowlers)
5. Keep the tone encouraging but direct — you don't sugarcoat problems
6. Use proper cricket terminology throughout
"""

USER_PROMPT_TEMPLATE = """Analyze the following cricket batsman performance data and provide comprehensive coaching feedback.

{report}

Please structure your response with these sections:

## 🏏 Overall Assessment
A clear summary of the batsman's current level, their most critical issue, and their biggest asset.

## 💪 Key Strengths
What they do well. Be specific — cite the data. Explain how to leverage these in match play.

## ⚠️ Critical Weaknesses (Prioritized)
List the 3-5 most important weaknesses in order of urgency. For each:
- Describe the technical flaw
- Explain what it causes in match conditions (which deliveries will expose it, which bowlers target it)
- Give a specific drill to fix it

## 📋 12-Week Improvement Plan
A structured practice roadmap with weekly focus areas.

## 🎯 Match Strategy Advice
Based on the weakness zones, what shots should this batsman avoid? What should they play on merit vs. leave?

## 🧠 Mental Game Observations
Any patterns in the data (consistency issues, trigger movement problems) that hint at mental/confidence factors.
"""


def stream_coaching_analysis(
    stance: Optional[AggregatedStance],
    profile: Optional[BatsmanProfile],
    video_filename: str,
) -> Generator[str, None, None]:
    client = _get_client()
    report = build_analysis_report(stance, profile, video_filename)
    user_content = USER_PROMPT_TEMPLATE.format(report=report)

    with client.messages.stream(
        model="claude-opus-4-7",
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    ) as stream:
        for text in stream.text_stream:
            yield text


def get_quick_tip(
    delivery_line: str,
    delivery_length: str,
    quality: str,
) -> str:
    client = _get_client()
    prompt = (
        f"A batsman just played a {quality} shot against a {delivery_length.replace('_', ' ')} "
        f"delivery on {delivery_line.replace('_', ' ')} line. "
        f"Give one concise coaching tip (2 sentences max) to help them improve this specific shot."
    )
    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
