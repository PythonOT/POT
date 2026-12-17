"""Tests for module Unbalanced OT with entropy regularization"""

# Author: Hicham Janati <hicham.janati@inria.fr>
#         Laetitia Chapel <laetitia.chapel@univ-ubs.fr>
#         Quang Huy Tran <quang-huy.tran@univ-ubs.fr>
#
# License: MIT License

import itertools
import warnings

import numpy as np
import ot
import pytest
from ot.unbalanced import barycenter_unbalanced


@pytest.mark.parametrize(
    "method,reg_type",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        ["kl", "entropy"],
    ),
)
def test_unbalanced_convergence(nx, method, reg_type):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = ot.utils.unif(n) * 1.5
    M = ot.dist(x, x)
    a, b, M = nx.from_numpy(a, b, M)

    epsilon = 1.0
    reg_m = 1.0

    G, log = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        log=True,
        verbose=True,
    )
    loss = nx.to_numpy(
        ot.unbalanced.sinkhorn_unbalanced2(
            a,
            b,
            M,
            reg=epsilon,
            reg_m=reg_m,
            method=method,
            reg_type=reg_type,
            verbose=True,
        )
    )
    # check fixed point equations
    # in log-domain
    fi = reg_m / (reg_m + epsilon)
    logb = nx.log(b + 1e-16)
    loga = nx.log(a + 1e-16)
    if reg_type == "entropy":
        logKtu = nx.logsumexp(log["logu"][None, :] - M.T / epsilon, axis=1)
        logKv = nx.logsumexp(log["logv"][None, :] - M / epsilon, axis=1)
    elif reg_type == "kl":
        log_ab = loga[:, None] + logb[None, :]
        logKtu = nx.logsumexp(log["logu"][None, :] - M.T / epsilon + log_ab.T, axis=1)
        logKv = nx.logsumexp(log["logv"][None, :] - M / epsilon + log_ab, axis=1)
    v_final = fi * (logb - logKtu)
    u_final = fi * (loga - logKv)

    np.testing.assert_allclose(
        nx.to_numpy(u_final), nx.to_numpy(log["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(v_final), nx.to_numpy(log["logv"]), atol=1e-05
    )

    # check if sinkhorn_unbalanced2 returns the correct loss
    np.testing.assert_allclose(nx.to_numpy(nx.sum(G * M)), loss, atol=1e-5)


@pytest.mark.parametrize(
    "method,reg_type",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        ["kl", "entropy"],
    ),
)
def test_unbalanced_marginals(nx, method, reg_type):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)
    b = ot.utils.unif(n)
    M = ot.dist(x, x)
    a, b, M = nx.from_numpy(a, b, M)

    epsilon = 1.0
    reg_m = 1.0

    G0, log0 = ot.unbalanced.sinkhorn_unbalanced(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, reg_type=reg_type, log=True
    )
    loss0 = ot.unbalanced.sinkhorn_unbalanced2(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
    )

    # check in case no histogram is provided or histogram is None
    a_empty, b_empty = np.array([]), np.array([])
    a_empty, b_empty = nx.from_numpy(a_empty, b_empty)

    G_empty, log_empty = ot.unbalanced.sinkhorn_unbalanced(
        a_empty,
        b_empty,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        log=True,
    )
    loss_empty = ot.unbalanced.sinkhorn_unbalanced2(
        a_empty, b_empty, M, reg=epsilon, reg_m=reg_m, method=method, reg_type=reg_type
    )

    np.testing.assert_allclose(
        nx.to_numpy(log_empty["logu"]), nx.to_numpy(log0["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(log_empty["logv"]), nx.to_numpy(log0["logv"]), atol=1e-05
    )
    np.testing.assert_allclose(nx.to_numpy(G_empty), nx.to_numpy(G0), atol=1e-05)
    np.testing.assert_allclose(nx.to_numpy(loss_empty), nx.to_numpy(loss0), atol=1e-5)


@pytest.mark.parametrize(
    "method,reg_type",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        ["kl", "entropy"],
    ),
)
def test_unbalanced_warmstart(nx, method, reg_type):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)
    b = ot.utils.unif(n)
    M = ot.dist(x, x)
    a, b, M = nx.from_numpy(a, b, M)

    epsilon = 1.0
    reg_m = 1.0

    G0, log0 = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        warmstart=None,
        log=True,
        verbose=True,
    )
    loss0 = ot.unbalanced.sinkhorn_unbalanced2(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        warmstart=None,
        verbose=True,
    )

    dim_a, dim_b = M.shape
    warmstart = (nx.zeros(dim_a, type_as=M), nx.zeros(dim_b, type_as=M))
    G, log = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        warmstart=warmstart,
        log=True,
        verbose=True,
    )
    loss = ot.unbalanced.sinkhorn_unbalanced2(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        warmstart=warmstart,
        verbose=True,
    )

    _, log_emd = ot.lp.emd(a, b, M, log=True)
    warmstart1 = (log_emd["u"], log_emd["v"])
    G1, log1 = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        warmstart=warmstart1,
        log=True,
        verbose=True,
    )
    loss1 = ot.unbalanced.sinkhorn_unbalanced2(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        warmstart=warmstart1,
        verbose=True,
    )

    np.testing.assert_allclose(
        nx.to_numpy(log["logu"]), nx.to_numpy(log0["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(log["logv"]), nx.to_numpy(log0["logv"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(log0["logu"]), nx.to_numpy(log1["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(log0["logv"]), nx.to_numpy(log1["logv"]), atol=1e-05
    )

    np.testing.assert_allclose(nx.to_numpy(G), nx.to_numpy(G0), atol=1e-05)
    np.testing.assert_allclose(nx.to_numpy(G0), nx.to_numpy(G1), atol=1e-05)

    np.testing.assert_allclose(nx.to_numpy(loss), nx.to_numpy(loss0), atol=1e-5)
    np.testing.assert_allclose(nx.to_numpy(loss0), nx.to_numpy(loss1), atol=1e-5)


@pytest.mark.parametrize(
    "method,reg_type",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        ["kl", "entropy"],
    ),
)
def test_unbalanced_reference_measure(nx, method, reg_type):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)
    b = ot.utils.unif(n)
    M = ot.dist(x, x)
    a, b, M = nx.from_numpy(a, b, M)

    epsilon = 1.0
    reg_m = 1.0

    G0, log0 = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        c=None,
        log=True,
    )
    loss0 = ot.unbalanced.sinkhorn_unbalanced2(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, reg_type=reg_type, c=None
    )

    if reg_type == "kl":
        c = a[:, None] * b[None, :]
    elif reg_type == "entropy":
        c = nx.ones(M.shape, type_as=M)

    G, log = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=reg_m,
        method=method,
        reg_type=reg_type,
        c=c,
        log=True,
    )
    loss = ot.unbalanced.sinkhorn_unbalanced2(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, reg_type=reg_type, c=c
    )

    np.testing.assert_allclose(
        nx.to_numpy(log["logu"]), nx.to_numpy(log0["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(log["logv"]), nx.to_numpy(log0["logv"]), atol=1e-05
    )
    np.testing.assert_allclose(nx.to_numpy(G), nx.to_numpy(G0), atol=1e-05)
    np.testing.assert_allclose(nx.to_numpy(loss), nx.to_numpy(loss0), atol=1e-5)


@pytest.mark.parametrize(
    "method, log",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        [True, False],
    ),
)
def test_sinkhorn_unbalanced2(nx, method, log):
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = ot.utils.unif(n) * 1.5
    M = ot.dist(x, x)
    a, b, M = nx.from_numpy(a, b, M)

    epsilon = 1.0
    reg_m = 1.0

    loss = nx.to_numpy(
        ot.unbalanced.sinkhorn_unbalanced2(
            a,
            b,
            M,
            reg=epsilon,
            reg_m=reg_m,
            method=method,
            c=None,
            log=False,
            verbose=True,
        )
    )

    res = ot.unbalanced.sinkhorn_unbalanced2(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, c=None, log=log, verbose=True
    )
    loss0 = res[0] if log else res

    np.testing.assert_allclose(nx.to_numpy(loss), nx.to_numpy(loss0), atol=1e-5)


@pytest.mark.parametrize(
    "method,reg_m",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        [1, float("inf")],
    ),
)
def test_unbalanced_relaxation_parameters(nx, method, reg_m):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(50)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = rng.rand(n, 2)

    M = ot.dist(x, x)
    epsilon = 1.0

    a, b, M = nx.from_numpy(a, b, M)

    # options for reg_m
    full_list_reg_m = [reg_m, reg_m]
    full_tuple_reg_m = (reg_m, reg_m)
    tuple_reg_m, list_reg_m = (reg_m), [reg_m]
    nx_reg_m = reg_m * nx.ones(1)
    list_options = [
        nx_reg_m,
        full_tuple_reg_m,
        tuple_reg_m,
        full_list_reg_m,
        list_reg_m,
    ]

    loss, log = ot.unbalanced.sinkhorn_unbalanced(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, log=True, verbose=True
    )

    for opt in list_options:
        loss_opt, log_opt = ot.unbalanced.sinkhorn_unbalanced(
            a, b, M, reg=epsilon, reg_m=opt, method=method, log=True, verbose=True
        )

        np.testing.assert_allclose(
            nx.to_numpy(log["logu"]), nx.to_numpy(log_opt["logu"]), atol=1e-05
        )
        np.testing.assert_allclose(
            nx.to_numpy(log["logv"]), nx.to_numpy(log_opt["logv"]), atol=1e-05
        )
        np.testing.assert_allclose(nx.to_numpy(loss), nx.to_numpy(loss_opt), atol=1e-05)


@pytest.mark.parametrize(
    "method, reg_m1, reg_m2",
    itertools.product(
        [
            "sinkhorn",
            "sinkhorn_stabilized",
            "sinkhorn_reg_scaling",
            "sinkhorn_translation_invariant",
        ],
        [1, float("inf")],
        [1, float("inf")],
    ),
)
def test_unbalanced_relaxation_parameters_pair(nx, method, reg_m1, reg_m2):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(50)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = rng.rand(n, 2)

    M = ot.dist(x, x)
    epsilon = 1.0

    a, b, M = nx.from_numpy(a, b, M)

    # options for reg_m
    full_list_reg_m = [reg_m1, reg_m2]
    full_tuple_reg_m = (reg_m1, reg_m2)
    list_options = [full_tuple_reg_m, full_list_reg_m]

    loss, log = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=epsilon,
        reg_m=(reg_m1, reg_m2),
        method=method,
        log=True,
        verbose=True,
    )

    for opt in list_options:
        loss_opt, log_opt = ot.unbalanced.sinkhorn_unbalanced(
            a, b, M, reg=epsilon, reg_m=opt, method=method, log=True, verbose=True
        )

        np.testing.assert_allclose(
            nx.to_numpy(log["logu"]), nx.to_numpy(log_opt["logu"]), atol=1e-05
        )
        np.testing.assert_allclose(
            nx.to_numpy(log["logv"]), nx.to_numpy(log_opt["logv"]), atol=1e-05
        )
        np.testing.assert_allclose(nx.to_numpy(loss), nx.to_numpy(loss_opt), atol=1e-05)


@pytest.mark.parametrize(
    "reg_m", [(float("inf"), 1.0), (float("inf"), 0.3), (1.0, float("inf"))]
)
def test_translation_invariant_semi_relaxed_unnormalized(nx, reg_m):
    # the semi-relaxed translation invariant solver must keep the exact
    # marginal when a and b do not sum to one
    rng = np.random.RandomState(0)
    a = 3 * rng.rand(6)
    b = 2 * rng.rand(5)
    M = rng.rand(6, 5)
    reg = 0.1

    ab, bb, Mb = nx.from_numpy(a, b, M)

    G = ot.unbalanced.sinkhorn_unbalanced(
        ab,
        bb,
        Mb,
        reg,
        reg_m,
        method="sinkhorn_translation_invariant",
        numItermax=100000,
        stopThr=1e-13,
    )
    G_ref = ot.unbalanced.sinkhorn_knopp_unbalanced(
        a, b, M, reg, reg_m, numItermax=100000, stopThr=1e-14
    )
    G = nx.to_numpy(G)
    np.testing.assert_allclose(G, G_ref, atol=1e-8)
    if reg_m[0] == float("inf"):
        np.testing.assert_allclose(G.sum(1), a, atol=1e-8)
    else:
        np.testing.assert_allclose(G.sum(0), b, atol=1e-8)


def test_translation_invariant_balanced_unnormalized(nx):
    # with reg_m = (inf, inf) and equal masses the solver must match sinkhorn
    rng = np.random.RandomState(0)
    a = 3 * rng.rand(6)
    b = 2 * rng.rand(5)
    b *= a.sum() / b.sum()
    M = rng.rand(6, 5)
    reg = 0.1

    ab, bb, Mb = nx.from_numpy(a, b, M)

    G = ot.unbalanced.sinkhorn_unbalanced(
        ab,
        bb,
        Mb,
        reg,
        (float("inf"), float("inf")),
        method="sinkhorn_translation_invariant",
        numItermax=100000,
        stopThr=1e-13,
    )
    G_ref = ot.sinkhorn(a, b, M, reg, numItermax=100000, stopThr=1e-14)
    G = nx.to_numpy(G)
    np.testing.assert_allclose(G, G_ref, atol=1e-8)
    np.testing.assert_allclose(G.sum(1), a, atol=1e-8)
    np.testing.assert_allclose(G.sum(0), b, atol=1e-8)


@pytest.mark.parametrize(
    "method",
    [
        "sinkhorn",
        "sinkhorn_stabilized",
        "sinkhorn_reg_scaling",
        "sinkhorn_translation_invariant",
    ],
)
def test_unbalanced_multiple_inputs(nx, method):
    # test generalized sinkhorn for unbalanced OT
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = rng.rand(n, 2)

    M = ot.dist(x, x)
    epsilon = 1.0
    reg_m = 1.0

    a, b, M = nx.from_numpy(a, b, M)

    G, log = ot.unbalanced.sinkhorn_unbalanced(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, log=True, verbose=True
    )

    # check fixed point equations
    # in log-domain
    fi = reg_m / (reg_m + epsilon)
    logb = nx.log(b + 1e-16)
    loga = nx.log(a + 1e-16)[:, None]
    logKtu = nx.logsumexp(log["logu"][:, None, :] - M[:, :, None] / epsilon, axis=0)
    logKv = nx.logsumexp(log["logv"][None, :] - M[:, :, None] / epsilon, axis=1)
    v_final = fi * (logb - logKtu)
    u_final = fi * (loga - logKv)

    print("u_final shape = {}".format(u_final.shape))
    print("v_final shape = {}".format(v_final.shape))
    print("logu shape = {}".format(log["logu"].shape))
    print("logv shape = {}".format(log["logv"].shape))

    np.testing.assert_allclose(
        nx.to_numpy(u_final), nx.to_numpy(log["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(v_final), nx.to_numpy(log["logv"]), atol=1e-05
    )

    # reg_type="entropy" as multiple inputs does not work for KL yet
    losses = ot.unbalanced.sinkhorn_unbalanced2(
        a, b, M, reg=epsilon, reg_m=reg_m, method=method, reg_type="entropy"
    )

    loss1 = ot.unbalanced.sinkhorn_unbalanced2(
        a, b[:, 0], M, reg=epsilon, reg_m=reg_m, method=method, reg_type="entropy"
    )
    loss2 = ot.unbalanced.sinkhorn_unbalanced2(
        a, b[:, 1], M, reg=epsilon, reg_m=reg_m, method=method, reg_type="entropy"
    )

    np.testing.assert_allclose(nx.to_numpy(losses), np.array([loss1, loss2]), atol=1e-4)


def test_stabilized_vs_sinkhorn(nx):
    # test if stable version matches sinkhorn
    n = 100

    # Gaussian distributions
    a = ot.datasets.make_1D_gauss(n, m=20, s=5)  # m= mean, s= std
    b1 = ot.datasets.make_1D_gauss(n, m=60, s=8)
    b2 = ot.datasets.make_1D_gauss(n, m=30, s=4)

    # creating matrix A containing all distributions
    b = np.vstack((b1, b2)).T

    M = ot.utils.dist0(n)
    M /= np.median(M)
    epsilon = 1
    reg_m = 1.0
    stopThr = 1e-12

    ab, bb, Mb = nx.from_numpy(a, b, M)

    G, _ = ot.unbalanced.sinkhorn_unbalanced2(
        ab,
        bb,
        Mb,
        epsilon,
        reg_m,
        method="sinkhorn_stabilized",
        log=True,
        stopThr=stopThr,
    )
    G2, _ = ot.unbalanced.sinkhorn_unbalanced2(
        ab, bb, Mb, epsilon, reg_m, method="sinkhorn", log=True, stopThr=stopThr
    )
    G2_np, _ = ot.unbalanced.sinkhorn_unbalanced2(
        a, b, M, epsilon, reg_m, method="sinkhorn", log=True, stopThr=stopThr
    )
    G3, _ = ot.unbalanced.sinkhorn_unbalanced2(
        ab,
        bb,
        Mb,
        epsilon,
        reg_m,
        method="sinkhorn_translation_invariant",
        log=True,
        stopThr=stopThr,
    )

    G = nx.to_numpy(G)
    G2 = nx.to_numpy(G2)
    G3 = nx.to_numpy(G3)

    np.testing.assert_allclose(G, G2, atol=1e-5)
    np.testing.assert_allclose(G2, G2_np, atol=1e-5)
    np.testing.assert_allclose(G3, G, atol=1e-5)


def test_sinkhorn_wrong_returnCost(nx):
    n = 100
    rng = np.random.RandomState(42)
    x = rng.randn(n, 2)
    rng = np.random.RandomState(75)
    y = rng.randn(n, 2)
    a_np = ot.utils.unif(n)
    b_np = ot.utils.unif(n)

    M = ot.dist(x, y)
    M = M / M.max()
    a, b, M = nx.from_numpy(a_np, b_np, M)
    epsilon = 1
    reg_m = 1.0

    def sinkhorn2(returnCost):
        return ot.unbalanced.sinkhorn_unbalanced2(
            a, b, M, epsilon, reg_m, returnCost=returnCost
        )

    np.testing.assert_raises(ValueError, sinkhorn2, "invalid_returnCost")


@pytest.mark.parametrize(
    "method", ["sinkhorn", "sinkhorn_stabilized", "sinkhorn_reg_scaling"]
)
def test_unbalanced_barycenter(nx, method):
    # test generalized sinkhorn for unbalanced OT barycenter
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    A = rng.rand(n, 2)

    # make dists unbalanced
    A = A * np.array([1, 2])[None, :]
    M = ot.dist(x, x)
    epsilon = 1.0
    reg_m = 1.0

    A, M = nx.from_numpy(A, M)

    q, log = barycenter_unbalanced(
        A, M, reg=epsilon, reg_m=reg_m, method=method, log=True, verbose=True
    )
    # check fixed point equations
    fi = reg_m / (reg_m + epsilon)
    logA = nx.log(A + 1e-16)
    logq = nx.log(q + 1e-16)[:, None]
    logKtu = nx.logsumexp(log["logu"][:, None, :] - M[:, :, None] / epsilon, axis=0)
    logKv = nx.logsumexp(log["logv"][None, :] - M[:, :, None] / epsilon, axis=1)
    v_final = fi * (logq - logKtu)
    u_final = fi * (logA - logKv)

    np.testing.assert_allclose(
        nx.to_numpy(u_final), nx.to_numpy(log["logu"]), atol=1e-05
    )
    np.testing.assert_allclose(
        nx.to_numpy(v_final), nx.to_numpy(log["logv"]), atol=1e-05
    )


def test_barycenter_stabilized_vs_sinkhorn(nx):
    # test generalized sinkhorn for unbalanced OT barycenter
    n = 100
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    A = rng.rand(n, 2)

    # make dists unbalanced
    A = A * np.array([1, 4])[None, :]
    M = ot.dist(x, x)
    epsilon = 0.5
    reg_m = 10

    Ab, Mb = nx.from_numpy(A, M)

    qstable, _ = barycenter_unbalanced(
        Ab,
        Mb,
        reg=epsilon,
        reg_m=reg_m,
        log=True,
        tau=100,
        method="sinkhorn_stabilized",
        verbose=True,
    )
    q, _ = barycenter_unbalanced(
        Ab, Mb, reg=epsilon, reg_m=reg_m, method="sinkhorn", log=True
    )
    q_np, _ = barycenter_unbalanced(
        A, M, reg=epsilon, reg_m=reg_m, method="sinkhorn", log=True
    )
    q, qstable = nx.to_numpy(q, qstable)
    np.testing.assert_allclose(q, qstable, atol=1e-05)
    np.testing.assert_allclose(q, q_np, atol=1e-05)


def test_wrong_method(nx):
    n = 10
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = ot.utils.unif(n) * 1.5

    M = ot.dist(x, x)
    epsilon = 1.0
    reg_m = 1.0

    a, b, M = nx.from_numpy(a, b, M)

    with pytest.raises(ValueError):
        ot.unbalanced.sinkhorn_unbalanced(
            a,
            b,
            M,
            reg=epsilon,
            reg_m=reg_m,
            method="badmethod",
            log=True,
            verbose=True,
        )
    with pytest.raises(ValueError):
        ot.unbalanced.sinkhorn_unbalanced2(
            a, b, M, epsilon, reg_m, method="badmethod", verbose=True
        )


def test_implemented_methods(nx):
    IMPLEMENTED_METHODS = ["sinkhorn", "sinkhorn_stabilized"]
    TO_BE_IMPLEMENTED_METHODS = [
        "sinkhorn_reg_scaling",
        "sinkhorn_translation_invariant",
    ]
    NOT_VALID_TOKENS = ["foo"]
    # test generalized sinkhorn for unbalanced OT barycenter
    n = 3
    rng = np.random.RandomState(42)

    x = rng.randn(n, 2)
    a = ot.utils.unif(n)

    # make dists unbalanced
    b = ot.utils.unif(n) * 1.5
    A = rng.rand(n, 2)
    M = ot.dist(x, x)
    epsilon = 1.0
    reg_m = 1.0

    a, b, M, A = nx.from_numpy(a, b, M, A)

    for method in IMPLEMENTED_METHODS:
        ot.unbalanced.sinkhorn_unbalanced(a, b, M, epsilon, reg_m, method=method)
        ot.unbalanced.sinkhorn_unbalanced2(a, b, M, epsilon, reg_m, method=method)
        barycenter_unbalanced(A, M, reg=epsilon, reg_m=reg_m, method=method)
    with pytest.warns(UserWarning, match="not implemented"):
        for method in set(TO_BE_IMPLEMENTED_METHODS):
            ot.unbalanced.sinkhorn_unbalanced(a, b, M, epsilon, reg_m, method=method)
            ot.unbalanced.sinkhorn_unbalanced2(a, b, M, epsilon, reg_m, method=method)
            barycenter_unbalanced(A, M, reg=epsilon, reg_m=reg_m, method=method)
    with pytest.raises(ValueError):
        for method in set(NOT_VALID_TOKENS):
            ot.unbalanced.sinkhorn_unbalanced(a, b, M, epsilon, reg_m, method=method)
            ot.unbalanced.sinkhorn_unbalanced2(a, b, M, epsilon, reg_m, method=method)
            barycenter_unbalanced(A, M, reg=epsilon, reg_m=reg_m, method=method)


METHODS_UNBALANCED = [
    "sinkhorn",
    "sinkhorn_stabilized",
    "sinkhorn_translation_invariant",
]


def _unbalanced_problem(nx, n=6, m=7, seed=0):
    rng = np.random.RandomState(seed)
    a = rng.rand(n)
    a /= a.sum()
    b = rng.rand(m)
    b /= b.sum()
    M = rng.rand(n, m)
    M /= M.max()
    return nx.from_numpy(a, b, M)


def _gen_kl(P, Q):
    r"""Generalized KL divergence, computed with plain numpy.

    Deliberately independent from ``nx.kl_div`` so that the reference value does
    not reuse the implementation under test.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    return float(np.sum(P * np.log(P / Q) - P + Q))


@pytest.mark.parametrize("method", METHODS_UNBALANCED)
def test_unbalanced_total_cost_kl(nx, method):
    """Non-regression test for the generalized KL objective (PR #874).

    The penalizations of the unbalanced OT problem are generalized KL
    divergences, so the reported total cost must be at least the linear cost and
    must match the objective recomputed from the returned plan.
    """
    a, b, M = _unbalanced_problem(nx)
    reg, reg_m = 0.3, 1.0

    G, log = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=reg,
        reg_m=reg_m,
        method=method,
        reg_type="kl",
        log=True,
        numItermax=1,
        stopThr=1e-13,
    )

    G_np = nx.to_numpy(G)
    a_np = nx.to_numpy(a)
    b_np = nx.to_numpy(b)
    M_np = nx.to_numpy(M)
    c_np = a_np[:, None] * b_np[None, :]

    expected = (
        float(np.sum(G_np * M_np))
        + reg * _gen_kl(G_np, c_np)
        + reg_m * _gen_kl(G_np.sum(1), a_np)
        + reg_m * _gen_kl(G_np.sum(0), b_np)
    )

    total_cost = float(nx.to_numpy(log["total_cost"]))
    np.testing.assert_allclose(total_cost, expected, atol=1e-6)
    # with reg_type="kl" every penalization is a divergence, hence non negative
    np.testing.assert_array_less(float(nx.to_numpy(log["cost"])) - 1e-5, total_cost)


@pytest.mark.parametrize("method", METHODS_UNBALANCED)
def test_unbalanced_entropy_constant(nx, method):
    """The entropy constant is exactly ``reg * dim_a * dim_b``.

    With ``c`` set to the all-ones matrix, ``reg_type="kl"`` and
    ``reg_type="entropy"`` minimize the same objective up to that constant, so
    the plans must coincide and the two reported total costs must differ by
    exactly ``reg * dim_a * dim_b``.
    """
    a, b, M = _unbalanced_problem(nx)
    reg, reg_m = 0.3, 1.0
    n, m = nx.to_numpy(M).shape
    c_ones = nx.from_numpy(np.ones((n, m)))

    G_kl, log_kl = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=reg,
        reg_m=reg_m,
        method=method,
        reg_type="kl",
        c=c_ones,
        log=True,
        numItermax=1,
        stopThr=1e-13,
    )
    G_en, log_en = ot.unbalanced.sinkhorn_unbalanced(
        a,
        b,
        M,
        reg=reg,
        reg_m=reg_m,
        method=method,
        reg_type="entropy",
        log=True,
        numItermax=1,
        stopThr=1e-13,
    )

    # same objective up to a constant -> same plan
    np.testing.assert_allclose(nx.to_numpy(G_kl), nx.to_numpy(G_en), atol=1e-8)
    diff = float(nx.to_numpy(log_kl["total_cost"])) - float(
        nx.to_numpy(log_en["total_cost"])
    )
    np.testing.assert_allclose(diff, reg * n * m, rtol=1e-6)


@pytest.mark.parametrize("method", METHODS_UNBALANCED)
@pytest.mark.parametrize("reg_type", ["kl", "entropy"])
def test_unbalanced_reg_type_case_insensitive(nx, method, reg_type):
    """`reg_type` must be handled case insensitively by every method."""
    a, b, M = _unbalanced_problem(nx)
    reg, reg_m = 0.3, 1.0

    ref_plan, ref_cost = None, None
    for variant in [reg_type, reg_type.capitalize(), reg_type.upper()]:
        G, log = ot.unbalanced.sinkhorn_unbalanced(
            a,
            b,
            M,
            reg=reg,
            reg_m=reg_m,
            method=method,
            reg_type=variant,
            log=True,
            numItermax=1,
            stopThr=1e-13,
        )
        plan = nx.to_numpy(G)
        cost = float(nx.to_numpy(log["total_cost"]))
        if ref_plan is None:
            ref_plan, ref_cost = plan, cost
        else:
            np.testing.assert_allclose(plan, ref_plan, atol=1e-10)
            np.testing.assert_allclose(cost, ref_cost, atol=1e-10)


@pytest.mark.parametrize("method", METHODS_UNBALANCED)
def test_unbalanced_unknown_reg_type_raises(nx, method):
    """An unknown `reg_type` must be rejected instead of silently using 'kl'."""
    a, b, M = _unbalanced_problem(nx)
    with pytest.raises(ValueError, match="Unknown reg_type"):
        ot.unbalanced.sinkhorn_unbalanced(
            a, b, M, reg=0.3, reg_m=1.0, method=method, reg_type="cryptic divergence"
        )


def test_unbalanced_multiple_inputs_reg_type_warns(nx):
    """Multi histogram mode only implements the negative entropy regularization.

    `reg_type` and `c` are ignored in that mode, which must be advertised with a
    single warning. Asking for 'entropy' (the implemented regularizer) with the
    default reference measure must stay silent.
    """
    a, b, M = _unbalanced_problem(nx)
    n_hists = 3
    m = nx.to_numpy(M).shape[1]
    B = nx.from_numpy(np.random.RandomState(1).rand(m, n_hists))
    c_custom = nx.from_numpy(np.full((nx.to_numpy(M).shape[0], m), 0.7))

    def n_warnings(**kwargs):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ot.unbalanced.sinkhorn_unbalanced(
                a,
                B,
                M,
                reg=0.3,
                reg_m=1.0,
                method="sinkhorn",
                numItermax=1,
                **kwargs,
            )
        return [str(w.message) for w in rec if issubclass(w.category, UserWarning)]

    # the default reg_type is "kl", which is not implemented in that branch
    msgs = n_warnings(reg_type="kl")
    assert len(msgs) == 1, msgs
    assert "2d b" in msgs[0] and "n_hists=3" in msgs[0]

    # "entropy" is the implemented regularizer and c is not given -> silent
    assert n_warnings(reg_type="entropy") == []

    # an explicit c is ignored too, but must not be reported twice
    msgs = n_warnings(reg_type="entropy", c=c_custom)
    assert len(msgs) == 1, msgs

    # a 2d b with a single column also takes that branch: the message must be exact
    B1 = nx.from_numpy(np.random.RandomState(2).rand(m, 1))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ot.unbalanced.sinkhorn_unbalanced(
            a,
            B1,
            M,
            reg=0.3,
            reg_m=1.0,
            method="sinkhorn",
            reg_type="kl",
            numItermax=1,
        )
    msgs = [str(w.message) for w in rec if issubclass(w.category, UserWarning)]
    assert len(msgs) == 1, msgs
    assert "n_hists=1" in msgs[0]


def test_unbalanced_multiple_inputs_returnCost(nx):
    """`returnCost` must be honoured or reported, never silently ignored.

    With a 2d `b` only the linear cost is available. `sinkhorn_unbalanced2` used to
    ignore `returnCost` entirely in that branch.
    """
    a, b, M = _unbalanced_problem(nx)
    m = nx.to_numpy(M).shape[1]
    B = nx.from_numpy(np.random.RandomState(1).rand(m, 3))

    # "linear" is the only supported value and must not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss = ot.unbalanced.sinkhorn_unbalanced2(
            a,
            B,
            M,
            reg=0.3,
            reg_m=1.0,
            method="sinkhorn",
            reg_type="entropy",
            numItermax=1,
            returnCost="linear",
        )
    assert nx.to_numpy(loss).shape == (3,)

    # "total" is not available there: warn and still return the linear cost
    with pytest.warns(UserWarning, match="returnCost='total' is not available"):
        loss = ot.unbalanced.sinkhorn_unbalanced2(
            a,
            B,
            M,
            reg=0.3,
            reg_m=1.0,
            method="sinkhorn",
            reg_type="entropy",
            numItermax=1,
            returnCost="total",
        )
    assert nx.to_numpy(loss).shape == (3,)

    # an invalid value raises, as in the single histogram branch
    with pytest.raises(ValueError, match="Unknown returnCost"):
        ot.unbalanced.sinkhorn_unbalanced2(
            a,
            B,
            M,
            reg=0.3,
            reg_m=1.0,
            method="sinkhorn",
            reg_type="entropy",
            numItermax=1,
            returnCost="invalid",
        )
