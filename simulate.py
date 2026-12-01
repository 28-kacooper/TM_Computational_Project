import numpy as np
import matplotlib.pyploy as plt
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
r_rest = 2.0 # rest length (r0/R)
I_rod = 0.5
time = 50.0  # in seconds
n = 5000 # number of points

# integrator tolerances??
RTOL, ATOL = 1e-10, 1e-12 

"""Initial Conditions """
# form is (r, psi, theta, phi, rdot, psidot, thetadot, phidot)
# equilbrium is where theta = 0, pi ; small pertubations
initial_conditions = [
    [2.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5],
    [2.5, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5],
    [2.0, 0.3, 1.2, 0.0, 0.0, 0.0, 0.0, 0.5],
    [2.0, 0.8, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]

labels = [f"IC {i}" for i in range(len(initial_conditions))]

"""Lagrangian = 1/2 qdot^T M(q) qdot - U (q)"""
# kinetic energy  term for 1/2 qdot^T M qdot
def M_term(q):
    r, psi, theta, phi = q
    comb = np.sqrt(1 + r**2)            # sqrt(R^2 + r^2), with R = 1
    M = np.zeros((4, 4))
    M[0, 0] = 1
    M[0, 2] = comb * np.cos(psi)
    M[0, 3] = -comb * np.sin(psi) * np.sin(theta)
    M[1, 1] = r**2
    M[1, 2] = -r * comb * np.sin(psi)
    M[1, 3] =  -r * comb * np.cos(psi) * np.sin(theta)
    M[2, 2] = comb**2 + I_rod
    M[3, 3] = comb**2 * np.sin(theta)**2 + I_rod * np.sin(theta)**2
    return M + np.triu(M, 1).T # triu mirrors triangles across lower part (helps ensure invertability); source: 

# potential energy
def U_term(q):
    r, psi, theta, phi = q
    return (np.cos(theta) + r * np.cos(psi) * np.sin(theta) + 0.5 * kappa * (r - r_rest)**2)

"""Euler-Lagrange Solving"""
def dL_dq(q, qdot):
    r, psi, theta, phi = q
    rdot, psidot, thetadot, phidot = qdot
    out = np.zeros(4) # updates the numerical terms in the Lagrangian for each degree of freedom 
    """Retype the solutions"""
    out[0]
    out[1]
    out[2]
    out[3] = 0.0 # phi is cylic, so dL/dphi = 0
    return out

# need some way to update with current q and p to make sure solve_ivp changing correctly
def rhs(t, y):
    # 
    for (q, p_q)