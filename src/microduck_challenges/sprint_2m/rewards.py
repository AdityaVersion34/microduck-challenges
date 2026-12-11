"""The sprint's own reward terms."""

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
