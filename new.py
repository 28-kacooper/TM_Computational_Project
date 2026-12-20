import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

"""Parameters"""

m =  1.0 # mass 
r = 0.5 # starting radius of the rod
g = 9.81
dt=1e-3
time = 10.0
t_range = np.linspace(0, time, int(time/dt + 1))
lam3 = m*r**2/2
 
# initial conditions (form is theta, thetadot, phi, phidot, psi) in inertial frame
initial_conditions = [
    #[1.0, 0.0, 0.0,  0.30, 0.0, 60.0], # wavy nutation
    [1.0, 0.0, 0.0,  0.00, 0.0, 60.0],
   
    #[1.0, 0.0, 0.0,  1.00, 0.2, 5.0],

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

def energy(t, theta, thetadot, phidot,p_psi):
    """There's stretching, so we abandon that term for the conservation of energy check"""
    # from the 
    T = 0.5*(m*(l(t)**2/3 + r**2/4))*(thetadot**2 + phidot**2*np.sin(theta)**2 + p_psi**2/(lam3))
    U = 0.5 *m*g*l(t)*np.cos(theta)
    return T, U 

"""These help deal with the periodic boundary conditions"""
def wrap(angle):
    """Wrap to [-pi, pi)."""
    return (angle + np.pi) % (2*np.pi) - np.pi


def wrap_euler(theta, phi, psi):
    """Put theta in [0, pi] and phi, psi in [-pi, pi), keeping the same orientation."""
    theta = wrap(theta)
    flip = theta < 0  # boolean for the is it negative or not
    return (np.abs(theta),
            wrap(phi + np.pi*flip),
            wrap(psi + np.pi*flip))

for theta, thetadot, phi, phidot, psi, psidot in initial_conditions:
    p_psi = lam3 * (psidot + phidot * np.cos(theta))
    q = solve_ivp(ELeqns, (0, time), [theta, thetadot, phi, phidot, psi], args=(p_psi,), 
                  t_eval = t_range, method="DOP853", rtol = 1e-10, atol = 1e-12)
    
    theta_unwrapped, thetadot, phi_unwrapped, phidot, psi_unwrapped = q.y
    theta, phi, psi = wrap_euler(theta_unwrapped, phi_unwrapped, psi_unwrapped)

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(q.t, theta_unwrapped)
    ax[0].set(ylabel=r"$\theta$ (rad)", title=r"$\theta v.s. t")
    ax[1].plot(q.t, phi_unwrapped)
    ax[1].set(ylabel=r"$\phi$ (rad)", title=r"$\phi$ v.s. t")
    ax[2].plot(q.t, psi_unwrapped)
    ax[2].set(ylabel=r"\psi (rad)", xlabel="time (s)", title=r"$\psi$ v.s. t ")


    """3D plot in Cartesians, based on projections"""
    x = l(q.t)*np.sin(theta)*np.sin(phi)
    y = -l(q.t)*np.sin(theta)*np.cos(phi)
    z = l(q.t)*np.cos(theta)
    ax = plt.figure().add_subplot(projection="3d")
    ax.plot(x, y, z)
    ax.set_title("Rod Tip Path in Cartesian")

    """Energy Plot"""
    T, U = energy(q.t, theta, thetadot, phidot, p_psi)
    plt.figure()
    plt.plot(q.t, T+U)
    plt.xlabel("Time (s)")
    plt.ylabel("Energy (J)")
    plt.title("Energy v.s. Time")

plt.show()


def phase_plots():
    for (theta, thetadot, phi, phidot, psi, psidot), lab in zip(initial_conditions, labels):
        p_psi = lam3 * (psidot + phidot * np.cos(theta))
        q = solve_ivp(ELeqns, (0, time), [theta, thetadot, phi, phidot, psi], args=(p_psi,),
                      t_eval=t_range, method="DOP853", rtol=1e-10, atol=1e-12)
        th, thd, ph, phd, ps = q.y

        ph_w = wrap(ph)
        ph_w[np.where(np.abs(np.diff(ph_w)) > np.pi)[0]] = np.nan

        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle(lab)

        ax[0].plot(th, thd, lw=0.6)
        ax[0].plot(th[0], thd[0])
        ax[0].set(xlabel=r"$\theta$", ylabel=r"$\dot{\theta}$", title=r"$\theta$ phase plot")

        ax[1].plot(ph_w, phd, lw=0.6)
        ax[1].plot(ph_w[0], phd[0])
        ax[1].set(xlabel=r"$\phi\ \mathrm{(wrapped)}$", ylabel=r"$\dot{\phi}$", title=r"$\phi$ phase plot")
        fig.tight_layout()
    plt.show()

phase_plots()