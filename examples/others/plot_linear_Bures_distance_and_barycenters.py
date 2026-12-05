# -*- coding: utf-8 -*-
"""
========================================================
Linear Gaussian Bures-Wasserstein distance
========================================================

Illustration of linear Gaussian Bures-Wasserstein distance and barycenters.

"""

# Authors: Guillaume MAHEY <mahey.guillaume@gmail.com>
#
# License: MIT License

# sphinx_gallery_thumbnail_number = 2
# %%

import time
import numpy as np
import ot
import scipy as sc
from matplotlib import colors
from matplotlib.patches import Ellipse
import matplotlib.pylab as pl


# %%
# Compute Linear Bures-Wasserstein distance at  Omega=Id
# -------------------------------------------

# Define covariate matrices
A = np.array([[0.5, -0.4], [-0.4, 0.5]])
B = np.array([[1.3, 0.3], [0.3, 1.2]])

# Compute (non-linearized) Bures-Wasserstein distance
BW = ot.gaussian.bures_distance(A, B)
print("BW = ", BW)

# Compute linear Bures-Wasserstein distance at Omega=Id
Omega = np.eye(2)

LBW1 = ot.gaussian.linear_bures_distance(A, B, Omega)
print("LBW = ", LBW1)

# LBW is always a upper bound of BW
# However LBW <= sqrt(2)BW whenever Omega=Id

print("sqrt(2) x BW = ", np.sqrt(2) * BW)


# %%
# Case of equality between Linear Bures-Wasserstein and Wasserstein
# -------------------------------------------

# 1st when Omega is in the geodesic between A and B, BW and LBW are equals

Omega = ot.gaussian.bures_barycenter_fixpoint(np.stack((A, B)))

LBW2 = ot.gaussian.linear_bures_distance(A, B, Omega)

print("LBW = ", LBW2)
# 2nd when A and B commute and Omega=Id (or equivalently are co-diagonalisable), BW and LBW are equals

A = np.array([[1.5, 0], [0, 0.5]])
B = np.array([[0.2, 0], [0, 1.7]])

Omega = np.eye(2)

BW2 = ot.gaussian.bures_distance(A, B)
LBW3 = ot.gaussian.linear_bures_distance(A, B, Omega)


print("BW = ", BW2, "and LBW = ", LBW3)


# %%
# Comparing computation burden for matrice of distance
# -------------------------------------------


def random_covs(k, d):
    S = np.zeros((k, d, d))
    for i in range(k):
        U = np.diag(np.random.uniform(0, 10, d))
        P = sc.stats.ortho_group.rvs(d)
        S[i, :, :] = P @ U @ (P.T)
    return S


# Define lists of covariates
d = 3
k1, k2 = 50, 60
A, B = random_covs(k1, d), random_covs(k2, d)
Omega = random_covs(1, d)[0]

# Compute the matrix of Bures distances of size k1 x k2
t = time.time()
CB = ot.gaussian.bures_distance(A, B)
print("Time for Bures ", time.time() - t)

t = time.time()
# Compute the matrix of linear Bures distances of size k1 x k2 at random Omega
CLB1 = ot.gaussian.linear_bures_distance(A, B, Omega)
print("Time for linear Bures", time.time() - t)

t = time.time()
# Compute the matrix of linear Bures distances of size k1 x k2 at Omega = Id
CLB2 = ot.gaussian.linear_bures_distance(A, B, Omega=np.eye(d))
print("Time for Bures at Omega=Id", time.time() - t)


# %%
# Comparing barycenters of Bures and linear Bures
# -------------------------------------------

# Defines covariates
C1 = np.array([[0.5, -0.4], [-0.4, 0.5]])
C2 = np.array([[1, 0.3], [0.3, 1]])
C3 = np.array([[1.5, 0], [0, 0.5]])
C4 = np.array([[0.5, 0], [0, 1.5]])

C = np.stack((C1, C2, C3, C4))

m1 = np.array([0, 0])
m2 = np.array([0, 4])
m3 = np.array([4, 0])
m4 = np.array([4, 4])

m = np.stack((m1, m2, m3, m4))


# Plot the distributions
def draw_cov(mu, C, color=None, label=None, nstd=1):
    def eigsorted(cov):
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        return vals[order], vecs[:, order]

    vals, vecs = eigsorted(C)
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * nstd * np.sqrt(vals)
    ell = Ellipse(
        xy=(mu[0], mu[1]),
        width=w,
        height=h,
        alpha=0.5,
        angle=theta,
        facecolor=color,
        edgecolor=color,
        label=label,
        fill=True,
    )
    pl.gca().add_artist(ell)
    # pl.scatter(mu[0],mu[1],color=color, marker='x')


axis = [-1.5, 5.5, -1.5, 5.5]

pl.figure(1, (8, 2))
pl.clf()

pl.subplot(1, 4, 1)
draw_cov(m1, C1, color="C0")
pl.axis(axis)
pl.title("$\mathcal{N}(m_1,\Sigma_1)$")

pl.subplot(1, 4, 2)
draw_cov(m2, C2, color="C1")
pl.axis(axis)
pl.title("$\mathcal{N}(m_2,\Sigma_2)$")

pl.subplot(1, 4, 3)
draw_cov(m3, C3, color="C2")
pl.axis(axis)
pl.title("$\mathcal{N}(m_3,\Sigma_3)$")

pl.subplot(1, 4, 4)
draw_cov(m4, C4, color="C3")
pl.axis(axis)
pl.title("$\mathcal{N}(m_4,\Sigma_4)$")

# Compute Bures-Wasserstein barycenters and plot them

# basis for bilinear interpolation
v1 = np.array((1, 0, 0, 0))
v2 = np.array((0, 1, 0, 0))
v3 = np.array((0, 0, 1, 0))
v4 = np.array((0, 0, 0, 1))


colors = np.stack(
    (colors.to_rgb("C0"), colors.to_rgb("C1"), colors.to_rgb("C2"), colors.to_rgb("C3"))
)

pl.figure(2, (5, 5))

nb_interp = 5

Cb_Bures = []

for i in range(nb_interp):
    for j in range(nb_interp):
        tx = float(i) / (nb_interp - 1)
        ty = float(j) / (nb_interp - 1)

        # weights are constructed by bilinear interpolation
        tmp1 = (1 - tx) * v1 + tx * v2
        tmp2 = (1 - tx) * v3 + tx * v4
        weights = (1 - ty) * tmp1 + ty * tmp2

        color = np.dot(colors.T, weights)

        mb, Cb = ot.gaussian.bures_wasserstein_barycenter(m, C, weights)
        Cb_Bures += [Cb]
        draw_cov(mb, Cb, color=color, label=None, nstd=0.3)

pl.title("Barycenter for the Bures distance")
pl.axis(axis)
pl.axis("off")
pl.tight_layout()


# Compute Linear Bures-Wasserstein barycenters at Omega=Id and plot them

pl.figure(3, (5, 5))

nb_interp = 5

Cb_LBures1 = []

for i in range(nb_interp):
    for j in range(nb_interp):
        tx = float(i) / (nb_interp - 1)
        ty = float(j) / (nb_interp - 1)

        # weights are constructed by bilinear interpolation
        tmp1 = (1 - tx) * v1 + tx * v2
        tmp2 = (1 - tx) * v3 + tx * v4
        weights = (1 - ty) * tmp1 + ty * tmp2

        color = np.dot(colors.T, weights)

        mb, Clb = ot.gaussian.linear_bures_wasserstein_barycenter(
            m, C, np.eye(2), weights
        )
        Cb_LBures1 += [Clb]
        draw_cov(mb, Clb, color=color, label=None, nstd=0.3)

pl.title("Barycenter for the linear Bures distance at Omega = Id")
pl.axis(axis)
pl.axis("off")
pl.tight_layout()

print(
    "Sum of Bures distances between barycenter and linear barycenter",
    ot.gaussian.bures_distance(Cb_Bures, Cb_LBures1, paired=True).sum(),
)
