import numpy as np
from scipy.integrate import solve_ivp

"""Parameters can be put here ; assuming non-dimensionalized constants"""
"""
Non-dimensionalization: 
t = sqrt(mR/g)
every term in r is divisible by m; go bye bye


To-Do: quantum pendulum ; only spin changes; neutrino changes mass based on w; make rigid rod

"""

initial_conditions = [[psi0, theta0, phi0, rdot0, psidot0, thetadot0, phidot0]]
kappa = 5.0
r0 = 2 # rest length
time_scale = 50 
n = 5000 # number of points

psi0 = 0 
theta0 = 0
phi0 =  0
rdot0 = 0
psidot0 = 0
thetadot0 = 0
phidot0 = 0
I1 = 0.5 # inertia of rod / comes with big R
m1 = 1
m2 = 2
m3 = 3
m4 = 4
g = 10.0


def M_term(q):
    """ Assume we want Lagrangian of q^TMq + ... """
    r, psi, theta, phi = q
    comb = np.sqrt(1+r**2) # non-dimensionalized version of sqrt(R**2 + r**2)
    M = np.zeros((4, 4), dtype=complex)
    M[0,0] = 1
    M[0,2] = comb*np.cos(psi)
    M[0,3] = -comb*np.sin(psi)*np.sin(theta)
    M[1,1] = r**2
    M[1,2] = -r*comb*np.sin(psi)
    M[1,3] = -r*comb*np.cos(psi)*np.sin(theta)
    M[2,2] = comb**2  # added rod inertia here for invertability
    M[3,3] = comb**2*np.sin(theta)**2
    return M + np.triu(M, 1).T # adds upper triangle to lower part (source: https://koshurai.medium.com/unlock-the-power-of-numpy-master-np-triu-and-np-tril-like-a-pro-3f24d39c3ea2)

"""Potential matrix"""
def U_term(q):
    r, psi, theta, phi = q
    return np.cos(theta) + r*np.cos(psi)*np.sin(theta) + 0.5*kappa*(r - r0)**2

""" Plugging into Euler Lagrange"""

# change in potential with time
# returns 
def dU(q):
    r, psi, theta, phi = q
    return np.array([np.cos(psi) * np.sin(theta) + kappa * (r-r0), -r*np.sin(psi)*np.sin(theta), -np.sin(theta) + r*np.cos(psi)*np.cos(theta), 0.0 ])

# how does the mass matrix change with each timestep / updater
def dM(q):
    h = 1e-20 # size of pertubation
    out = np.zeros((4, 4, 4))
    # loops over every dof 
    for k in range(4):
        # complex copy of q
        qc = q.astype(complex)
        # this does the perturbing / finds the slope / change
        qc[k] += 1j*h
        # recalculates m at new dofs
        out[k] = M_term(qc).imag / h
    return out

def double_dot(t, s):
    q, qdot = s[:4], s[4:]
    M = M_term(q).real
    D = dM(q)
   
   # apply changes to m to calculate acceleration here
    Mdot = np.zeros((4,4))
    for k in range(4):
        Mdot += D[k] + qdot[k]

    dT_dq = np.zeros(4)
    # change for each coordinate
    for k in range(4):
        # KE term
        dT_dq[k] = 0.5 * qdot @ D[k] @ qdot    

    # solve for acceleration with pieces of  lagrangian
    qddot = np.linalg.solve(M, -Mdot @ qdot + dT_dq - dU(q))
    return np.concatenate([qdot, qddot])
    

if __name__ == "__main__":
    s0 = np.array([r0, psi0, theta0, phi0, rdot0, psidot0, thetdot0, phidot0])
    t_range = np.linspace(0, T_END, N_PTS)
    sol = solve_ivp(double_dot, (0, T_END), s0, t_eval=t_eval, rtol=1e-10, atol=1e-12)
    np.savez("traj.npz", t=sol.t, q=sol.y[:4].T)
