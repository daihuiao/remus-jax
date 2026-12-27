import json
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from remus_jax import (FlowField, compute_vorticity, flow_to_json, generate_karman_flow_lbm,
                       load_flow_npz, load_legacy_karmen_pkl, sample_current, save_flow_npz)


def test_lbm_cylinder_and_alternating_wake():
    f = generate_karman_flow_lbm(nx=130, ny=90, num_frames=16)
    u, v = np.asarray(f.u_frames), np.asarray(f.v_frames)
    assert u.shape == v.shape == (16, 90, 130)
    assert np.isfinite(u).all() and np.isfinite(v).all()
    y, x = np.indices((90, 130))
    inside = (x-32.5)**2 + (y-45)**2 <= 10**2
    assert np.all(u[:, inside] == 0) and np.all(v[:, inside] == 0)
    assert .7 < np.hypot(u, v).max() < 1.3
    np.testing.assert_allclose(u[:, :, 0].mean(), .55, atol=.003)
    probe = v[:, 45, 72]
    assert probe.max() > .15 and probe.min() < -.15
    assert np.count_nonzero(np.diff(np.signbit(probe))) >= 3
    assert float(f.dt_frame) > 0.


def test_clamp_bilinear_and_periodic_time():
    a = jnp.array([[0., 2., 4.], [4., 6., 8.]], jnp.float32)
    u = jnp.stack((a, a+10))
    f = FlowField(u, -u, range_x=1., range_y=1., dt_frame=.2)
    sample = jax.jit(sample_current)
    for x, y, expected in [(-99, -99, 0), (99, 99, 8), (-1, 1, 4), (-.5, 0, 3)]:
        pos = jnp.array([x, y, 1], jnp.float32)
        np.testing.assert_allclose(sample(f, pos, 3, False, 1.), [expected, -expected, 0])
    origin = jnp.zeros(3, jnp.float32)
    for t, expected in enumerate([4, 9, 14, 9, 4]):
        np.testing.assert_allclose(sample(f, origin, t, True, .5),
                                   [.5*expected, -.5*expected, 0], atol=1e-6)
    left = sample(f, origin.at[0].set(-1e-5), 1, True, 1.)
    right = sample(f, origin.at[0].set(1e-5), 1, True, 1.)
    assert np.max(np.abs(left-right)) < 1e-4
    assert np.isfinite(jax.jacrev(lambda x: sample(f, x, 1, True, 1.))(origin)).all()


def test_cache_and_legacy(tmp_path):
    us = np.arange(2*2*6*4, dtype=np.float32).reshape(2, 2, 6, 4)
    old = tmp_path / 'old.pkl'
    old.write_bytes(pickle.dumps(list(us)))
    f = load_legacy_karmen_pkl(old)
    np.testing.assert_array_equal(f.u_frames, us[:, 0].transpose(0, 2, 1)*10)
    np.testing.assert_array_equal(f.v_frames, us[:, 1].transpose(0, 2, 1)*10)
    path = tmp_path / 'flow.npz'
    save_flow_npz(f, path)
    loaded = load_flow_npz(path)
    for a, b in zip(jax.tree.leaves(f), jax.tree.leaves(loaded)):
        np.testing.assert_allclose(a, b, atol=1e-6)
    grid = flow_to_json(loaded, 2)
    assert np.shape(grid['vorticity']) == (2, 2, 3)
    json.dumps(grid, allow_nan=False)


def test_vorticity_linear_shear():
    y, x = jnp.indices((4, 7), dtype=jnp.float32)
    curl = jax.jit(compute_vorticity)(-2*y, 3*x, .5, .25)
    np.testing.assert_allclose(curl, 14., atol=1e-6)
