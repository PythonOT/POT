"""Tests for main module ot.weak"""

# Author: Remi Flamary <remi.flamary@unice.fr>
#
# License: MIT License

import ot
import numpy as np
import pytest


def test_factored_ot():
    # test weak ot solver and identity stationary point
    n = 50
    rng = np.random.RandomState(0)

    xs = rng.randn(n, 2)
    xt = rng.randn(n, 2)
    u = ot.utils.unif(n)

    Ga, Gb, X, log = ot.factored_optimal_transport(xs, xt, u, u, r=10, log=True)

    # check constraints
    np.testing.assert_allclose(u, Ga.sum(1))
    np.testing.assert_allclose(u, Gb.sum(0))

    Ga, Gb, X, log = ot.factored_optimal_transport(xs, xt, u, u, reg=1, r=10, log=True)

    # check constraints
    np.testing.assert_allclose(u, Ga.sum(1))
    np.testing.assert_allclose(u, Gb.sum(0))
    np.testing.assert_allclose(1, log["lazy_plan"][:].sum())


def test_factored_ot_backends(nx):
    # test weak ot solver for different backends
    n = 50
    rng = np.random.RandomState(0)

    xs = rng.randn(n, 2)
    xt = rng.randn(n, 2)
    u = ot.utils.unif(n)

    xs2 = nx.from_numpy(xs)
    xt2 = nx.from_numpy(xt)
    u2 = nx.from_numpy(u)

    Ga2, Gb2, X2 = ot.factored_optimal_transport(xs2, xt2, u2, u2, r=10)

    # check constraints
    np.testing.assert_allclose(u, nx.to_numpy(Ga2).sum(1))
    np.testing.assert_allclose(u, nx.to_numpy(Gb2).sum(0))

    Ga2, Gb2, X2 = ot.factored_optimal_transport(xs2, xt2, reg=1, r=10, X0=X2)

    # check constraints
    np.testing.assert_allclose(u, nx.to_numpy(Ga2).sum(1))
    np.testing.assert_allclose(u, nx.to_numpy(Gb2).sum(0))


@pytest.mark.parametrize("reg", [0, 1])
def test_factored_ot_mass(nx, reg):
    # scaling the mass of a and b scales the plans and keeps the support
    rng = np.random.RandomState(0)
    xs, xt = nx.from_numpy(rng.randn(6, 2), rng.randn(5, 2) + 1)
    a, b = nx.from_numpy(ot.utils.unif(6), ot.utils.unif(5))

    nx.seed(0)
    Ga, Gb, X, log = ot.factored_optimal_transport(
        xs, xt, a, b, r=3, reg=reg, log=True
    )
    nx.seed(0)
    Ga2, Gb2, X2, log2 = ot.factored_optimal_transport(
        xs, xt, 0.5 * a, 0.5 * b, r=3, reg=reg, log=True
    )

    np.testing.assert_allclose(nx.to_numpy(X2), nx.to_numpy(X), rtol=1e-5)
    np.testing.assert_allclose(
        nx.to_numpy(log2["lazy_plan"][:]),
        0.5 * nx.to_numpy(log["lazy_plan"][:]),
        rtol=1e-5,
    )
