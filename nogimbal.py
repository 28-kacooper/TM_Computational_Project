import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

"""Parameters"""

m =  1.0 # mass 
r = 0.5 # starting radius of the rod
g = 9.81
dt=1e-3
T = 10.0
t_range = np.linspace(0, T, int(T/dt + 1))
lam3 = m*r**2/2
 
# initial conditions (form is theta, thetadot, phi, phidot, psi) in inertial frame
initial_conditions = [
    [1.0, 0.0, 0.0, 1.0, 0.0, 5.0],
    [2.5, 0.0, 0.0, 1.0, 0.0, 5.0],
    ]
labels = [f"IC {i}" for i in range(len(initial_conditions))]

"""Use these a time-dependent axisymmetric inertia tensor"""
def l(t):
    return 1.0 + 0.2*np.sin(2.0*t)

def l_dot(t):
    return 0.4*np.cos(2.0*t)

# we're assuming some initial length 1.0, so we don't end up with 0 at any point, we can change this later
def inertia(t):
    It = m * ((l(t)**2/3) + r**2/4)
    return np.diag([It, It, lam3])

# find center of mass in body frame
def com_body(t):
    return np.array([0, 0, l(t)/2])


def ELeqns(t, q, p_psi):
    theta, thetadot, phi, phidot, psi = q
    lam = m*(l(t)**2/3 + r**2/4)
    lamdot = 2*m*l(t)*l_dot(t)/3

    psidot = p_psi/lam3 - phidot*np.cos(theta)
    thetaddot = (phidot**2*np.sin(theta)*np.cos(theta) - (p_psi/lam)*phidot*np.sin(theta)
                 + (m*g*l(t)/(2*lam))*np.sin(theta) - (lamdot/lam)*thetadot)
    phiddot = (p_psi*thetadot/(lam*np.sin(theta)) - 2*phidot*thetadot/np.tan(theta) - (lamdot/lam)*phidot)
    return [thetadot, thetaddot, phidot, phiddot, psidot]

for theta, thetadot, phi, phidot, psi, psidot in initial_conditions:
    p_psi = lam3 * (psidot + phidot * np.cos(theta))
    q = solve_ivp(ELeqns, (0, T), [theta, thetadot, phi, phidot, psi], args=(p_psi,), 
                  t_eval = t_range, method="DOP853", rtol = 1e-10, atol = 1e-12)
    
    theta, phi = q.y[0], q.y[2]

    plt.figure()
    plt.plot(q.t, theta, label="theta")
    plt.plot(q.t, phi, label="phi")
    plt.xlabel("time (s)")
    plt.ylabel("angle (rad)")
    plt.legend()

    """3D plot, based on projections"""
    x = l(q.t)*np.sin(theta)*np.sin(phi)
    y = -l(q.t)*np.sin(theta)*np.cos(phi)
    z = l(q.t)*np.cos(theta)
    ax = plt.figure().add_subplot(projection="3d")
    ax.plot(x, y, z)
    ax.set_title("rod tip path")

plt.show()

"""
#Directional vectors in our desperate attempt to avoid gimbal lock; these are in inertial frame
# the projections in every direction based on angle change about a primed axis; makes a matrix of psi, theta, phi 
def Rz(rot):
    return np.array([[np.cos(rot), -np.sin(rot), 0], 
                     [np.sin(rot), np.cos(rot), 0], [0,0,1]] )

def Rx(rot):
    return np.array([[1,0,0], 
                    [0, np.cos(rot), -np.sin(rot)], 
                    [0, np.sin(rot), np.cos(rot)]])

# TODO: Figure out line of nodes and the gimbal lock problem, then have so much fun graphing"""