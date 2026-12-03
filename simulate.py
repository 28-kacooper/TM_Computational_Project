import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

"""Parameters can be put here ; assuming non-dimensionalized constants"""
"""
q = (r, psi, theta, phi)  # phi is cyclic
state = (r, psi, theta, phi, rdot, psidot, thetadot, phidot)

Non-dimensionalization: 
r' = r/R

tau = sqrt(R/g)
t' = t/tau

g*tau**2/R = 1
kappa = k (R/*mg)
r_rest = r0 / R
"""

kappa = 5.0
r_rest = 2.0 # non dimensionalized rest length (r0/R)
I_rod = 0.5
time = 50.0  # in seconds
n = 1000000 # number of points

# let integrator tolerances be set??
RTOL, ATOL = 1e-10, 1e-12 

"""Initial Conditions """
# form is (r, psi, theta, phi, rdot, psidot, thetadot, phidot)
# equilbrium is where theta = 0, pi ; small pertubations
initial_conditions = [
    [1.0, 0.3, 0.5, 1.0, 0.0, 0.0, 0.0, 0.5],
    
]

labels = [f"IC {i}" for i in range(len(initial_conditions))]

"""Lagrangian = 1/2 qdot^T M(q) qdot - U (q)"""
# kinetic energy  term for 1/2 qdot^T M qdot
def M_term(q):
    r, psi, theta, phi = q
    comb = np.sqrt(1+r**2)            # sqrt(R^2 + r^2), with R = 1
    M = np.zeros((4, 4))
    M[0, 0] = 1
    M[0, 2] = comb*np.cos(psi)
    M[0, 3] = -comb*np.sin(psi)*np.sin(theta)
    M[1, 1] = r**2
    M[1, 2] = -r * comb*np.sin(psi)
    M[1, 3] =  -r*comb*np.cos(psi)*np.sin(theta)
    M[2, 2] = comb**2 + I_rod
    M[3, 3] = comb**2 *np.sin(theta)**2 + I_rod*np.sin(theta)**2
    return M + np.triu(M, 1).T # triu mirrors triangles across lower part (helps ensure invertability); source: 

# potential energy
def U_term(q):
    r, psi, theta, phi = q
    return (np.cos(theta) + r * np.cos(psi) * np.sin(theta) + 0.5 * kappa * (r - r_rest)**2)

"""Euler-Lagrange Solving"""
# changes lagrangian with respect to the coordinates, which we have to update with time later
def dL_dq(q, qdot):
    r, psi, theta, phi = q
    rdot, psidot, thetadot, phidot = qdot
    comb = np.sqrt(1 + r**2) 
    # these ones are just for writing this more simply
    sp = np.sin(psi)
    cp = np.cos(psi)
    st = np.sin(theta)
    ct = np.cos(theta)
    out = np.zeros(4) 

    """To:Do - Check the written solutions"""
    out[0] = (r * psidot**2 - comb * psidot * thetadot * sp - (r**2 / comb) * psidot * thetadot * sp- comb * psidot * phidot * cp * st - (r**2 / comb) * psidot * phidot * cp * st + r * thetadot**2
              + r * phidot**2 * st**2 + (r * rdot / comb) * thetadot * cp - (r * rdot / comb) * phidot * sp * st - cp * st - kappa * (r - r_rest))
    out[1] = (- comb * r * psidot * thetadot * cp + comb * r * psidot * phidot * sp * st - comb * rdot * thetadot * sp  - comb * rdot * phidot * cp * st + r * sp * st)
    # aaron, help i'm guessing where inertia goes, please know my choice is arbitrary
    out[2] = ((-comb * r * psidot * phidot * cp * ct + comb**2 * phidot**2 * st * ct - comb * rdot * phidot * sp * ct + st - r * cp * ct )) + I_rod * st * ct * phidot**2
    out[3] = 0.0 # phi is cylic, so dL/dphi = 0; YAYYYYYY
    return out

# need some way to update with current q and p to make sure solve_ivp changing correctly
# solve_ivp takes form of q_dot=f(t,y)
"""To-DO: check and see if alternative way than momentum approach"""
def rhs(t, y):
    q, p = y[:4], y[4:]
    qdot = np.linalg.solve(M_term(q), p)     # we know that the canonical momentum is p = M qdot, so qdot  = p / M
    return np.concatenate([qdot, dL_dq(q, qdot)])  # returns qdot and p_dot

# good check, need to check for drift
def energy(q, p):
    qdot = np.linalg.solve(M_term(q), p)
    return 0.5 * p @ qdot + U_term(q)

"""This actually finally integrates for q with respect to t, why did we choose this disgusting Lagrangian"""
def simulate(initial_cond):
    initial_cond = np.asarray(initial_cond, float)
    q0, qdot0 = initial_cond[:4], initial_cond[4:]
    p0 = M_term(q0) @ qdot0    # calculates initial can momentum; i genuinely don't know how to get around this for solve_ivp
    return solve_ivp(rhs, (0, time), np.concatenate([q0, p0]), t_eval=np.linspace(0, time, n), rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    names = ["r", "psi", "theta", "phi"]
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(9, 8))
    for initial_cond, lab in zip(initial_conditions, labels):
        for i in range(4):
            if 0 < i < 4:
                ax[i].plot(simulate(initial_cond).t, (simulate(initial_cond).y[i] % (2*np.pi)), label=lab)
            else: 
                ax[i].plot(simulate(initial_cond).t, simulate(initial_cond).y[i], label=lab)

    for j in range(4):
        ax[i].set_ylabel(names[i])
    ax[-1].set_xlabel("t")
    ax[0].legend()
    plt.tight_layout()
    plt.show()