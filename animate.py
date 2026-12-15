import runpy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
 
""" Animation structure copied from 064 code which is adopted from Prof. Saeta's baseline code, then adapted to 064 project, then adopted
to this code. """
 

data = runpy.run_path("new.py", run_name="__main__")  
q, l = data["q"], data["l"]

if q.y.shape[0] == 6: # (x, y, z)
    n = q.y[:3]
else: # euler angle version
    th, ph = q.y[0], q.y[2]
    n = np.array([np.sin(th)*np.sin(ph), -np.sin(th)*np.cos(ph), np.cos(th)])

fps = 30
t = np.arange(q.t[0], q.t[-1], 1/fps)
tip = np.array([np.interp(t, q.t, l(q.t)*row) for row in n]).T

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
L = 1.1*np.abs(l(q.t)).max()
ax.set(xlim=(-L, L), ylim=(-L, L), zlim=(-L, L), xlabel="x", ylabel="y", zlabel="z")
ax.set_box_aspect((1, 1, 1))

rod, = ax.plot([], [], [], color="black", lw=4)
trail, = ax.plot([], [], [], color="red", lw=0.8)

def show(i):
    rod.set_data_3d(*np.array([[0, 0, 0], tip[i]]).T)
    trail.set_data_3d(*tip[:i+1].T)
    ax.set_title(f"t = {t[i]:.2f} s")
    return rod, trail

ani = FuncAnimation(fig, show, frames=len(t), interval=1000/fps)
plt.show()