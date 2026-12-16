"""Tests for gromov._estimators.py"""

# Author: Rémi Flamary <remi.flamary@unice.fr>
#         Tanguy Kerdoncuff <tanguy.kerdoncuff@laposte.net>
#         Cédric Vincent-Cuaz <cedvincentcuaz@gmail.com>
#
# License: MIT License

import numpy as np
import pytest

import ot
from ot.backend import NumpyBackend


@pytest.mark.parametrize("loss_name", ["square_loss", "absolute_loss"])
def test_named_losses(nx, loss_name):
    rng = np.random.RandomState(0)
    C1, C2, p, q = nx.from_numpy(rng.rand(3, 3), rng.rand(4, 4), ot.unif(3), ot.unif(4))

    def loss(x, y):
        return (x - y) ** 2 if loss_name == "square_loss" else nx.abs(x - y)

    def estimate(loss_fun):
        return ot.gromov.GW_distance_estimation(
            C1, C2, p, q, loss_fun, nx.outer(p, q), nb_samples_q=4, random_state=0
        )

    np.testing.assert_allclose(
        nx.to_numpy(*estimate(loss_name)), nx.to_numpy(*estimate(loss))
    )

    for solver, options in (
        (ot.gromov.pointwise_gromov_wasserstein, {}),
        (ot.gromov.sampled_gromov_wasserstein, {"nb_samples_grad": (2, 2)}),
    ):
        kwargs = dict(max_iter=3, random_state=0, log=True, **options)
        T, log = solver(C1, C2, p, q, loss_name, **kwargs)
        reference, reference_log = solver(C1, C2, p, q, loss, **kwargs)
        np.testing.assert_allclose(
            nx.to_numpy(nx.todense(T)), nx.to_numpy(nx.todense(reference))
        )
        for key in ["gw_dist_estimated", "gw_dist_std"]:
            np.testing.assert_allclose(
                nx.to_numpy(log[key]), nx.to_numpy(reference_log[key])
            )


def test_unknown_loss():
    C = np.zeros((2, 2))
    p = ot.unif(2)
    with pytest.raises(ValueError, match="loss_fun"):
        ot.gromov.GW_distance_estimation(C, C, p, p, "other", np.outer(p, p))
    with pytest.raises(ValueError, match="loss_fun"):
        ot.gromov.pointwise_gromov_wasserstein(C, C, p, p, "other", max_iter=1)
    with pytest.raises(ValueError, match="loss_fun"):
        ot.gromov.sampled_gromov_wasserstein(
            C, C, p, p, "other", nb_samples_grad=2, max_iter=1
        )


@pytest.mark.parametrize("dtype, value", [(np.uint8, 16), (np.int16, 256)])
def test_named_losses_with_integer_costs(nx, dtype, value):
    C1, C2, p = nx.from_numpy(
        np.zeros((2, 2), dtype=dtype),
        np.array([[0, value], [value, 0]], dtype=dtype),
        ot.unif(2),
    )
    for name, expected in [("absolute_loss", value / 2), ("square_loss", value**2 / 2)]:
        cost, std = ot.gromov.GW_distance_estimation(
            C1, C2, p, p, name, nx.diag(p), std=True, random_state=0
        )
        np.testing.assert_allclose(nx.to_numpy(cost), expected)
        np.testing.assert_allclose(nx.to_numpy(std), 0.0, atol=1e-6)


def test_callable_string_loss():
    class Loss(str):
        def __call__(self, x, y):
            assert x.ndim == y.ndim == 2
            return np.abs(x - y)

    C1 = np.zeros((2, 2))
    C2 = np.array([[0, 2], [2, 0]])
    p = ot.unif(2)
    cost = ot.gromov.GW_distance_estimation(
        C1, C2, p, p, Loss("custom"), np.diag(p), std=False, random_state=0
    )
    np.testing.assert_equal(cost, 1)


def test_pointwise_gromov(nx):
    n_samples = 5  # nb samples

    mu_s = np.array([0, 0])
    cov_s = np.array([[1, 0], [0, 1]])

    xs = ot.datasets.make_2D_samples_gauss(n_samples, mu_s, cov_s, random_state=42)

    xt = xs[::-1].copy()

    p = ot.unif(n_samples)
    q = ot.unif(n_samples)

    C1 = ot.dist(xs, xs)
    C2 = ot.dist(xt, xt)

    C1 /= C1.max()
    C2 /= C2.max()

    C1b, C2b, pb, qb = nx.from_numpy(C1, C2, p, q)

    def loss(x, y):
        return np.abs(x - y)

    def lossb(x, y):
        return nx.abs(x - y)

    G, log = ot.gromov.pointwise_gromov_wasserstein(
        C1, C2, p, q, loss, max_iter=100, log=True, verbose=True, random_state=42
    )
    G = NumpyBackend().todense(G)
    Gb, logb = ot.gromov.pointwise_gromov_wasserstein(
        C1b, C2b, pb, qb, lossb, max_iter=100, log=True, verbose=True, random_state=42
    )
    Gb = nx.to_numpy(nx.todense(Gb))

    # check constraints
    np.testing.assert_allclose(G, Gb, atol=1e-06)
    np.testing.assert_allclose(p, Gb.sum(1), atol=1e-04)  # cf convergence gromov
    np.testing.assert_allclose(q, Gb.sum(0), atol=1e-04)  # cf convergence gromov

    np.testing.assert_allclose(float(logb["gw_dist_estimated"]), 0.0, atol=1e-08)
    np.testing.assert_allclose(float(logb["gw_dist_std"]), 0.0, atol=1e-08)

    G, log = ot.gromov.pointwise_gromov_wasserstein(
        C1,
        C2,
        p,
        q,
        loss,
        max_iter=100,
        alpha=0.1,
        log=True,
        verbose=True,
        random_state=42,
    )
    G = NumpyBackend().todense(G)
    Gb, logb = ot.gromov.pointwise_gromov_wasserstein(
        C1b,
        C2b,
        pb,
        qb,
        lossb,
        max_iter=100,
        alpha=0.1,
        log=True,
        verbose=True,
        random_state=42,
    )
    Gb = nx.to_numpy(nx.todense(Gb))

    np.testing.assert_allclose(G, Gb, atol=1e-06)


@pytest.skip_backend("tf", reason="test very slow with tf backend")
@pytest.skip_backend("jax", reason="test very slow with jax backend")
def test_sampled_gromov(nx):
    n_samples = 5  # nb samples

    mu_s = np.array([0, 0], dtype=np.float64)
    cov_s = np.array([[1, 0], [0, 1]], dtype=np.float64)

    xs = ot.datasets.make_2D_samples_gauss(n_samples, mu_s, cov_s, random_state=42)

    xt = xs[::-1].copy()

    p = ot.unif(n_samples)
    q = ot.unif(n_samples)

    C1 = ot.dist(xs, xs)
    C2 = ot.dist(xt, xt)

    C1 /= C1.max()
    C2 /= C2.max()

    C1b, C2b, pb, qb = nx.from_numpy(C1, C2, p, q)

    def loss(x, y):
        return np.abs(x - y)

    def lossb(x, y):
        return nx.abs(x - y)

    G, log = ot.gromov.sampled_gromov_wasserstein(
        C1,
        C2,
        p,
        q,
        loss,
        max_iter=20,
        nb_samples_grad=2,
        epsilon=1,
        log=True,
        verbose=True,
        random_state=42,
    )
    Gb, logb = ot.gromov.sampled_gromov_wasserstein(
        C1b,
        C2b,
        pb,
        qb,
        lossb,
        max_iter=20,
        nb_samples_grad=2,
        epsilon=1,
        log=True,
        verbose=True,
        random_state=42,
    )
    Gb = nx.to_numpy(Gb)

    # check constraints
    np.testing.assert_allclose(G, Gb, atol=1e-06)
    np.testing.assert_allclose(p, Gb.sum(1), atol=1e-04)  # cf convergence gromov
    np.testing.assert_allclose(q, Gb.sum(0), atol=1e-04)  # cf convergence gromov
