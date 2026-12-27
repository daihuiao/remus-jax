"""Independent single-vehicle NumPy oracle. No device calls or JAX dependencies."""
from types import SimpleNamespace

import numpy as np


def reference_params(cl_delta_r=3., cl_delta_s=4.):
    """Build the reference mass, added mass and damping in double precision."""
    a, b = .8, .095
    m = 4*np.pi*1026*a*b**2/3
    ix, iy = .4*m*b*b, .2*m*(a*a+b*b)
    H = np.eye(6)
    H[0, 4], H[1, 3] = .02, -.02
    rb = H.T @ np.diag([m, m, m, ix, iy, iy]) @ H
    e = np.sqrt(1-(b/a)**2)
    alpha = 2*(1-e**2)/e**3*(np.arctanh(e)-e)
    beta = 1/e**2 - (1-e**2)*np.arctanh(e)/e**3
    kp = e**4*(beta-alpha)/((2-e**2)*(2*e**2-(2-e**2)*(beta-alpha)))
    ma = np.diag([m*alpha/(2-alpha), m*beta/(2-beta), m*beta/(2-beta),
                  .3*ix, kp*iy, kp*iy])
    M = rb+ma
    W = m*9.81
    wr, wp = np.sqrt(W*.02/np.diag(M)[3:5])
    damping = np.diag(M)*[.05, .05, .05, .6*wr, 1.6*wp, .2]
    return SimpleNamespace(MRB=rb, MA=ma, M=M, Minv=np.linalg.inv(M),
                           W=W, B=W, r_bg=np.array([0., 0., .02]), r_bb=np.zeros(3),
                           damping=damping, CD_0=.42*np.pi*b**2/.2128,
                           CL_delta_r=cl_delta_r, CL_delta_s=cl_delta_s,
                           L=1.6, diam=.19, S=.2128, A_r=.01, A_s=.01, x_r=-.8, x_s=-.8,
                           limits=np.array([np.pi/6, np.pi/6, 1525]), time_constants=np.ones(3))


def _coriolis(m, v):
    x, y, z, p, q, r = (.5*(m+m.T)) @ v
    return np.array([[0, 0, 0, 0, z, -y], [0, 0, 0, -z, 0, x],
                     [0, 0, 0, y, -x, 0], [0, z, -y, 0, r, -q],
                     [-z, 0, x, -r, 0, p], [y, -x, 0, q, -p, 0]])


def _pose_rate(eta, vel):
    a, b, c = eta[3:]
    sa, sb, sc = np.sin([a, b, c])
    ca, cb, cc = np.cos([a, b, c])
    rot = np.array([[cc*cb, cc*sb*sa-sc*ca, cc*sb*ca+sc*sa],
                    [sc*cb, sc*sb*sa+cc*ca, sc*sb*ca-cc*sa],
                    [-sb, cb*sa, cb*ca]])
    p, q, r = vel[3:]
    yaw_rate = (q*sa+r*ca)/np.copysign(max(abs(cb), 1e-4), cb)
    return np.r_[rot @ vel[:3], p+sb*yaw_rate, q*ca-r*sa, yaw_rate]


def numpy_remus_solver(phys, u_control, eta, nu, nu_c, u_actual, n_substeps=5, dt=.02):
    """Reference integrator. Pass host arrays/parameters when timing."""
    p = phys
    pose = np.clip(np.asarray(eta, float), -1e6, 1e6)
    vel = np.clip(np.asarray(nu, float), -20, 20)
    act = np.clip(np.asarray(u_actual, float), -p.limits, p.limits)
    cmd = np.clip(np.asarray(u_control, float), -p.limits, p.limits)
    current = np.clip(np.asarray(nu_c[:3], float), -10, 10)
    ar = p.diam**2/p.S
    x = np.linspace(-p.L/2, p.L/2, 21)
    # The REMUS circular cross section always has B/(2T) = 0.5.
    cd2d = np.interp(.5, [.4933, .5585], [1.2108, 1.0836])
    acc = np.zeros(6)
    for _ in range(n_substeps):
        v = vel.copy()
        v[:3] -= current
        u, sway, w = v[:3]
        speed = np.linalg.norm(v[:3])
        dr, ds, n = act
        rps = n/60
        kt, kq = .4566*rps, .07*rps
        if n > 0:
            advance = .944*np.linalg.norm(vel[:3])/(.14*.6632)
            kt += (.1798-.4566)*advance
            kq += (.0312-.07)*advance
        thrust, torque = 1026*.14**4*abs(rps)*kt, 1026*.14**5*abs(rps)*kq
        yr = -513*(u*u+sway*sway)*p.A_r*p.CL_delta_r*dr
        zs = -513*(u*u+w*w)*p.A_s*p.CL_delta_s*ds
        tau = np.array([.9*thrust+yr*dr+zs*ds, yr, zs, torque/10, p.x_s*zs, p.x_r*yr])
        alpha = np.arctan2(w, u) if u or w else 0.
        cl = np.pi*ar*alpha/(1+np.sqrt(1+(ar/2)**2))
        cd = p.CD_0+cl**2/(np.pi*.7*ar)
        drag, lift = 513*p.S*speed**2*cd, 513*p.S*speed**2*cl
        tau[0] += -np.cos(alpha)*drag+np.sin(alpha)*lift
        tau[2] += -np.sin(alpha)*drag-np.cos(alpha)*lift
        lateral = sway+x*v[5]
        strip = -513*p.diam*cd2d*np.abs(lateral)*lateral*p.L/20
        tau[1] += strip.sum()
        tau[5] += strip @ x
        ca = _coriolis(p.MA, v)
        ca[4, 0] = ca[4, 3] = ca[5, 0] = ca[5, 1] = 0.
        decay = np.exp(-3*speed)
        D = p.damping * [decay, decay, 1, 1, 1, decay]
        phi, theta = pose[3:5]
        up = np.array([np.sin(theta), -np.cos(theta)*np.sin(phi), -np.cos(theta)*np.cos(phi)])
        restoring = np.r_[(p.W-p.B)*up, np.cross(p.W*p.r_bg-p.B*p.r_bb, up)]
        acc = p.Minv @ (tau - (_coriolis(p.MRB, v)+ca) @ v - D*v - restoring)
        acc[:2] += [vel[5]*current[1], -vel[5]*current[0]]
        vel = np.clip(vel+dt*acc, -20, 20)
        act = np.clip(act+dt*(cmd-act)/p.time_constants, -p.limits, p.limits)
        pose = pose + dt*_pose_rate(pose, vel)
        pose[:3] = np.clip(pose[:3], -1e6, 1e6)
        pose[3:] = (pose[3:]+np.pi) % (2*np.pi) - np.pi
    return pose, vel, act, np.r_[_pose_rate(pose, vel), acc]
