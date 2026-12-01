import numpy as np

"""Parameters can be put here ; assuming non-dimensionalized constants"""
"""
Non-dimensionalization: 
t = sqrt(mR/g)


To-Do: quantum pendulum ; only spin changes; neutrino changes mass based on w; make rigid rod

"""
m = np.sin(2*np.pi*t)


initial_conditions = [[theta0, phi0, thetadot0, phidot0]]
kappa = 5.0
r0 = 2 # rest length
time_scale = 50 
n = 5000 # number of points
R = 

theta0 = 0
phi0 =  0
psidot0 = 0
thetadot0 = 0
phidot0 = 0
I1 = 0.5 # inertia of rod / comes with big R
m1 = 1
m2 = 2
# add constant pi term for psi to propogate second mass
g = 10.0