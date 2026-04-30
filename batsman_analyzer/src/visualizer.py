import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional

from .pose_analyzer import AggregatedStance
from .shot_classifier import BatsmanProfile
from .ball_tracker import LINE_LABELS, LENGTH_LABELS


LINES   = ["wide_off", "off", "middle", "leg", "wide_leg"]
LENGTHS = ["full_toss", "full", "good_length", "short_of_good", "short"]

QUALITY_COLORS = {
    "excellent": "#2ecc71",
    "good":      "#3498db",
    "average":   "#f39c12",
    "poor":      "#e74c3c",
}


def stance_radar_chart(stance: AggregatedStance) -> go.Figure:
    categories = [
        "Head Stability",
        "Stance Consistency",
        "Weight Balance",
        "Knee Flex",
        "Body Lean",
        "Overall",
    ]

    # Normalize each metric to 0-10
    stance_con = max(0, min(10, 10 - stance.stance_width_variance * 200))
    weight_bal = max(0, min(10, 10 - abs(stance.avg_weight_distribution) * 2))
    knee_flex  = max(0, min(10, (180 - stance.avg_front_knee_angle) / 18 * 10))

    values = [
        stance.head_stability_score,
        stance_con,
        weight_bal,
        knee_flex,
        stance.body_lean_consistency,
        stance.overall_consistency_score,
    ]
    values.append(values[0])  # close the polygon

    fig = go.Figure(data=go.Scatterpolar(
        r=values,
        theta=categories + [categories[0]],
        fill="toself",
        fillcolor="rgba(52, 152, 219, 0.3)",
        line=dict(color="#3498db", width=2),
        name="Batsman",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[7, 7, 7, 7, 7, 7, 7],
        theta=categories + [categories[0]],
        mode="lines",
        line=dict(color="rgba(46, 204, 113, 0.5)", width=1, dash="dash"),
        name="Target (7/10)",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=True,
        title="Stance Quality Radar",
        height=400,
    )
    return fig


def shot_quality_pie(profile: BatsmanProfile) -> go.Figure:
    qc = profile.quality_counts
    labels = list(qc.keys())
    values = list(qc.values())
    colors = [QUALITY_COLORS.get(q, "#95a5a6") for q in labels]

    fig = go.Figure(data=go.Pie(
        labels=[l.capitalize() for l in labels],
        values=values,
        marker=dict(colors=colors),
        hole=0.4,
        textinfo="label+percent",
    ))
    fig.update_layout(title="Shot Quality Distribution", height=350)
    return fig


def zone_heatmap(profile: BatsmanProfile) -> go.Figure:
    qbz = profile.quality_by_zone

    z_matrix = []
    hover = []
    for line in LINES:
        row = []
        hover_row = []
        for length in LENGTHS:
            score = qbz.get(line, {}).get(length)
            row.append(score if score is not None else np.nan)
            hover_row.append(
                f"{LINE_LABELS.get(line, line)}<br>{LENGTH_LABELS.get(length, length)}<br>"
                f"Avg Quality: {score:.1f}/10" if score is not None else "No data"
            )
        z_matrix.append(row)
        hover.append(hover_row)

    fig = go.Figure(data=go.Heatmap(
        z=z_matrix,
        x=[LENGTH_LABELS.get(l, l) for l in LENGTHS],
        y=[LINE_LABELS.get(l, l) for l in LINES],
        colorscale=[
            [0.0, "#e74c3c"],   # red  = poor (0)
            [0.4, "#f39c12"],   # amber = average (4)
            [0.7, "#3498db"],   # blue = good (7)
            [1.0, "#2ecc71"],   # green = excellent (10)
        ],
        zmin=0,
        zmax=10,
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        colorbar=dict(title="Quality<br>Score"),
    ))
    fig.update_layout(
        title="Shot Quality by Delivery Zone",
        xaxis_title="Delivery Length →",
        yaxis_title="Delivery Line",
        height=380,
    )
    return fig


def wagon_wheel(profile: BatsmanProfile) -> go.Figure:
    if not profile.shots:
        return go.Figure().update_layout(title="No shot data")

    shot_to_angle = {
        "Cover Drive":       30,
        "Off Drive":         60,
        "Straight Drive":    90,
        "On Drive":          110,
        "Flick":             135,
        "Sweep":             150,
        "Pull Shot":         200,
        "Hook Shot":         210,
        "Cut Shot":          340,
        "Back Foot Punch":   60,
        "Forward Defensive": 90,
        "Undefined Shot":    90,
    }

    angles, radii, colors, texts = [], [], [], []

    for shot in profile.shots:
        base_name = shot.shot_type.replace(" (Over-rotated)", "")
        angle_deg = shot_to_angle.get(base_name, 90)
        angle_rad = np.radians(angle_deg + np.random.uniform(-10, 10))
        radius = 0.5 + (shot.quality_score / 10) * 0.5 + np.random.uniform(-0.05, 0.05)

        angles.append(angle_rad)
        radii.append(radius)
        colors.append(QUALITY_COLORS.get(shot.quality, "#95a5a6"))
        texts.append(f"{shot.shot_type}<br>Quality: {shot.quality}<br>Score: {shot.quality_score:.1f}")

    x = [r * np.cos(a) for r, a in zip(radii, angles)]
    y = [r * np.sin(a) for r, a in zip(radii, angles)]

    fig = go.Figure()

    # Draw pitch zones
    for zone, color, angle_range in [
        ("Offside",   "rgba(52,152,219,0.05)",  (0, np.pi)),
        ("Onside",    "rgba(231,76,60,0.05)",   (np.pi, 2*np.pi)),
    ]:
        theta = np.linspace(angle_range[0], angle_range[1], 50)
        xz = [np.cos(t) for t in theta]
        yz = [np.sin(t) for t in theta]
        fig.add_trace(go.Scatter(
            x=[0] + xz + [0], y=[0] + yz + [0],
            fill="toself", fillcolor=color,
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))

    # Shots
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="markers",
        marker=dict(color=colors, size=10, line=dict(width=1, color="white")),
        text=texts,
        hovertemplate="%{text}<extra></extra>",
        name="Shots",
    ))

    # Annotations
    for label, angle in [
        ("Cover", 30), ("Off Drive", 60), ("Straight", 90),
        ("On Drive", 110), ("Sweep", 150), ("Pull/Hook", 200), ("Cut", 340),
    ]:
        rad = np.radians(angle)
        fig.add_annotation(
            x=1.15 * np.cos(rad), y=1.15 * np.sin(rad),
            text=label, showarrow=False, font=dict(size=9, color="#7f8c8d"),
        )

    fig.update_layout(
        title="Wagon Wheel (Shot Distribution)",
        xaxis=dict(visible=False, range=[-1.4, 1.4]),
        yaxis=dict(visible=False, range=[-1.4, 1.4], scaleanchor="x"),
        height=450,
        showlegend=False,
        plot_bgcolor="#f9f9f9",
    )
    return fig


def shot_type_bar(profile: BatsmanProfile) -> go.Figure:
    dist = profile.shot_type_distribution
    if not dist:
        return go.Figure().update_layout(title="No shot data")

    df = pd.DataFrame(
        [(k, v) for k, v in sorted(dist.items(), key=lambda x: -x[1])],
        columns=["Shot", "Count"],
    )
    fig = px.bar(df, x="Count", y="Shot", orientation="h",
                 color="Count", color_continuous_scale="Blues",
                 title="Shot Type Frequency")
    fig.update_layout(height=350, showlegend=False, coloraxis_showscale=False)
    return fig


def head_position_scatter(
    head_x: list,
    head_y: list,
    frame_numbers: list,
) -> go.Figure:
    fig = go.Figure(data=go.Scatter(
        x=head_x, y=head_y,
        mode="markers",
        marker=dict(
            color=frame_numbers,
            colorscale="Viridis",
            size=4,
            colorbar=dict(title="Frame"),
        ),
        hovertemplate="Head X: %{x:.3f}<br>Head Y: %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title="Head Position Over Time (lower scatter = better stability)",
        xaxis_title="Head X (normalized)",
        yaxis_title="Head Y (normalized)",
        height=300,
        yaxis_autorange="reversed",
    )
    return fig
