"""Aaron, if you're seeing this, Jonas offered it to me to maybe solve some of the drift issues and think about the behavior more. I will properly implement it later"""
# -*- coding: utf-8 -*-
"""
Testing and quick trials

Created on Tue Oct 27 15:13:28 2026

@author: jonas
"""

import numpy as np
import scipy
import matplotlib.pyplot as plt
#from matplotlib.animation import FuncAnimation
from concurrent.futures import ThreadPoolExecutor as tpool
from concurrent.futures import ProcessPoolExecutor as ppool
import matplotlib.animation as animation
#import numba as nb
from numba import njit
from time import time

def sci_wrap(args):
    r0,v0,m,k, t, n,s = args
    return solve_ivp(np.array(r0),np.array(v0),np.array(m),np.array(k),t,n,s)



@njit(parallel = False,fastmath = True, nogil = True, boundscheck= False)
def solve_ivp(r0,v0,m,k, t, n,s):
    bodies = len(r0)-1
    ind = 1
    dt =t/n
    size = n//s
    acc = 2**(1/3)
    w0 = -acc/(2-acc)*dt
    w1 = dt/(2-acc)
    c1 = w1/2
    c2 = (w0+w1)/2
    x = np.zeros(shape= (bodies+1,size), dtype= np.float64)
    vf = np.zeros(shape= (bodies+1,size), dtype= np.float64)
    force = np.zeros(bodies+1, dtype= np.float64)
    x[:,0] = r0[:]+0.0
    vf[:,0] = v0[:]+0.0
    v = v0+0.0
    curstep = r0+0.0
    for i in range(1,n):
        curstep, v = timestep(curstep,v,force,c1,w1,c2,w0,bodies,m,k)
        if i%s ==0:
            x[:,ind] = curstep[:]
            vf[:,ind] = v[:]
            ind +=1  
    return x,vf
            
            
@njit(parallel = False,fastmath = True, nogil = True, boundscheck= False)
def timestep(curstep,v,force, c1, w1, c2, w0, bodies,m,k):
    curstep += c1*v         
    v += w1*fcalc(curstep,force,bodies,m,k)
    curstep += v *c2       
    v += fcalc(curstep,force,bodies,m,k)  *w0
    curstep += v *c2        
    v += fcalc(curstep,force,bodies,m,k)  *w1
    curstep += v *c1
    return curstep, v
            
            
@njit(parallel = False, fastmath = True, nogil = True, boundscheck= False)
def fcalc(curstep,force,bodies,m,k):
    force[0] = k[0]*(-curstep[0]+curstep[1])/m[0]
    force[bodies] = k[-1]*(-curstep[bodies]+curstep[bodies-1])/m[-1]
    for i in range(1,bodies):
        force[i] = (-1*(k[i-1]+k[i])*curstep[i]+k[i]*curstep[i+1]+k[i-1]*curstep[i-1])/m[i]
    return force