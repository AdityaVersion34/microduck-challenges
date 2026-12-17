"""The sprint's own reward terms."""

import math

import torch


def forward_speed(env, max_speed: float) -> torch.Tensor:
    """Speed along the spawn heading, linear from 0 at rest to 1 at max_speed (m/s).

    Ignores the commanded speed on purpose: the Arena scores the time alone, and
    tracking its command (1.20 m/s at most) prices going faster. World-frame
    velocity on the spawn heading, so neither turning nor pitching reads as speed.
    """
    data = env.scene["robot"].data
    w, x, y, z = data.root_link_quat_w.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    # heading_hold captures _heading_ref, but may run after this term: on a fresh
    # episode the current yaw is the spawn heading.
    heading = torch.where(env.episode_length_buf <= 1, yaw, getattr(env, "_heading_ref", yaw))
    vel = data.root_link_lin_vel_w
    forward = vel[:, 0] * torch.cos(heading) + vel[:, 1] * torch.sin(heading)
    return torch.clamp(forward / max_speed, 0.0, 1.0)


def lane_drift_cost(env, scale_m: float, half_width_m: float) -> torch.Tensor:
    """Symmetric cost from 0 on the spawn line to 1 at the virtual wall."""
    xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    # Match heading_hold's reset boundary; it has already captured the yaw.
    env._lane_origin_xy = torch.where(
        (env.episode_length_buf <= 1).unsqueeze(-1), xy, getattr(env, "_lane_origin_xy", xy)
    )
    delta = xy - env._lane_origin_xy
    heading = env._heading_ref
    lateral = delta[:, 1] * heading.cos() - delta[:, 0] * heading.sin()
    # Training has no physical side walls. Cap the cost for out-of-lane rollouts.
    distance = lateral.abs().clamp(max=half_width_m)
    return torch.expm1(distance / scale_m) / math.expm1(half_width_m / scale_m)
