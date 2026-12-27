"""Broadcastable collision and sonar primitives in NED coordinates."""
import jax.numpy as jnp

from .gnc import Rzyx


def _sq(x):
    return jnp.sum(x*x, axis=-1)


def check_cylinder_collision(position, cyl_x, cyl_y, cyl_r, safety_radius=0.):
    d = position[..., :2] - jnp.stack((cyl_x, cyl_y), axis=-1)
    return _sq(d) <= (cyl_r + safety_radius)**2


def check_sphere_collision(position, center, radius, safety_radius=0.):
    return _sq(position-center) <= (radius+safety_radius)**2


def check_capsule_collision(position, start, end, radius, safety_radius=0.):
    axis = end - start
    t = jnp.sum((position-start)*axis, axis=-1) / jnp.maximum(_sq(axis), 1e-12)
    nearest = start + jnp.clip(t, 0, 1)[..., None]*axis
    return check_sphere_collision(position, nearest, radius, safety_radius)


def raycast_cylinder(origin, directions, cyl_x=-13., cyl_y=0., cyl_r=4., max_range=100.):
    """First contact in metres for (..., 3) rays. Misses return max_range.

    The cylinder extends through all depths. An origin on or inside it gives 0.
    """
    d = directions / jnp.sqrt(jnp.maximum(_sq(directions), 1e-16))[..., None]
    xy = origin[..., :2] - jnp.stack((cyl_x, cyl_y), axis=-1)
    a = _sq(d[..., :2])
    b = jnp.sum(xy*d[..., :2], axis=-1)
    c = _sq(xy) - cyl_r**2
    disc = b*b-a*c
    root = jnp.where(disc > 0, jnp.sqrt(jnp.maximum(disc, 1e-16)), 0.)
    t = (-b-root) / jnp.maximum(a, 1e-12)
    hit = (a > 1e-12) & (disc >= 0) & (t >= 0)
    return jnp.where(c <= 0, 0., jnp.where(hit, jnp.minimum(t, max_range),
                                         max_range)).astype(jnp.float32)


SONAR_RAYS = 16


def default_sonar_directions():
    """Body unit vectors. Positive elevation points up (negative NED z)."""
    azimuth = jnp.deg2rad(jnp.concatenate((jnp.linspace(-75., 75., 12),
                                           jnp.array([-15., 15., -15., 15.]))))
    elevation = jnp.deg2rad(jnp.concatenate((jnp.zeros(12), jnp.array([15., 15., -15., -15.]))))
    horizontal = jnp.cos(elevation)
    return jnp.stack((horizontal*jnp.cos(azimuth), horizontal*jnp.sin(azimuth),
                      -jnp.sin(elevation)), axis=-1).astype(jnp.float32)


def check_multi_cylinder_collision(position, obstacles_xyr, safety_radius=0.):
    """Broadcast positions against the penultimate (cylinder) axis."""
    x, y, r = jnp.moveaxis(obstacles_xyr, -1, 0)
    hits = check_cylinder_collision(position[..., None, :], x, y, r, safety_radius)
    return jnp.any((r > 0) & hits, axis=-1)


def sonar_scan(eta, obstacles_xyr, max_range=15.):
    """Nearest active cylinder for every ray, retaining 3-D slant distance."""
    rays = default_sonar_directions() @ Rzyx(*eta[3:]).T
    x, y, r = obstacles_xyr.T
    limit = jnp.maximum(max_range, 1e-6)
    ranges = raycast_cylinder(eta[:3], rays[:, None, :], x, y, r, limit)
    nearest = jnp.min(jnp.where(r > 0, ranges, limit), axis=-1)
    return jnp.clip(nearest/limit, 0., 1.).astype(jnp.float32)
