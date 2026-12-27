"""Heading and cascaded depth/pitch PID. Integrators live in an explicit PyTree."""
from flax import struct
import jax
import jax.numpy as jnp

from .env import STEP_SECONDS
from .gnc import F, ssa


@struct.dataclass
class PIDState:
    integral: jax.Array


def init_pid():
    return PIDState(jnp.zeros(3, F))


def pid_action(state, pid_state, params, rpm=450.):
    """Return normalized action and updated integral state, positive depth down."""
    p = params
    iz, iyaw, ipitch = pid_state.integral
    depth_error = state.eta[2] - state.goal[2]
    desired_pitch = jnp.clip(.25*depth_error + .012*iz, -.45, .45)
    pitch_error = ssa(desired_pitch-state.eta[4])
    heading = state.delta_psi
    rudder = 1.1*heading + .025*iyaw - 1.25*state.nu[5]
    stern = 1.5*pitch_error + .04*ipitch - 1.3*state.nu[4]
    if p.phys.right_hand_pitch:
        stern = -stern
    errors = jnp.array([depth_error, heading, pitch_error], F)
    lim = jnp.array([8., 2., 2.], F)
    integral = jnp.clip(pid_state.integral + STEP_SECONDS*errors, -lim, lim)
    throttle = 2*(F(rpm)-p.thruster_min)/jnp.maximum(p.thruster_max-p.thruster_min, 1e-6) - 1
    action = jnp.array([rudder/jnp.maximum(p.delta_max_r, 1e-6),
                        stern/jnp.maximum(p.delta_max_s, 1e-6), throttle], F)
    return jnp.clip(action, -1., 1.), PIDState(integral)
