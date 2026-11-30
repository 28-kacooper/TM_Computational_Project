"""Acknowlegement : the second function was built with an LLM, mostly for testinf and it will probably change
but I believe it was made in a way that aligns with course guidelines"""

import numpy as np
import matplotlib.pyplot as plt

data = np.load("traj.npz")
t, q = data["t"], data["q"]          
names = ["r", "psi", "theta", "phi"]

fig, axs = plt.subplots(4, 1, sharex=True, figsize=(8, 7))
for i, ax in enumerate(axs):
    ax.plot(t, q[:, i])
    ax.set_ylabel(names[i])
axs[-1].set_xlabel("t")

r, psi, th, ph = q.T
Rhat = np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], axis=1)
That = np.stack([np.cos(th)*np.cos(ph), np.cos(th)*np.sin(ph), -np.sin(th)], axis=1)
Phat = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], axis=1)
P = Rhat + r[:, None]*(-np.cos(psi)[:, None]*That + np.sin(psi)[:, None]*Phat)

fig2 = plt.figure(figsize=(6, 6))
ax3 = fig2.add_subplot(projection="3d")
ax3.plot(P[:, 0], P[:, 1], P[:, 2], lw=0.8)
ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")
ax3.set_box_aspect((1, 1, 1))

plt.show()
