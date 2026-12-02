"""Tests for module gaussian"""

# Author: Theo Gnassounou <theo.gnassounou@inria.fr>
#         Remi Flamary <remi.flamary@polytehnique.edu>
#
# License: MIT License

import warnings

import numpy as np

import pytest

import ot
from ot.datasets import make_data_classif, make_gauss_hd
from ot.utils import is_all_finite, dots


def test_bures_wasserstein_mapping(nx):
    ns = 50
    nt = 50

    Xs, ys = make_data_classif("3gauss", ns)
    Xt, yt = make_data_classif("3gauss2", nt)
    ms = np.mean(Xs, axis=0)[None, :]
    mt = np.mean(Xt, axis=0)[None, :]
    Cs = np.cov(Xs.T)
    Ct = np.cov(Xt.T)

    Xsb, msb, mtb, Csb, Ctb = nx.from_numpy(Xs, ms, mt, Cs, Ct)

    A_log, b_log, log = ot.gaussian.bures_wasserstein_mapping(
        msb, mtb, Csb, Ctb, log=True
    )
    A, b = ot.gaussian.bures_wasserstein_mapping(msb, mtb, Csb, Ctb, log=False)

    Xst = nx.to_numpy(nx.dot(Xsb, A) + b)
    Xst_log = nx.to_numpy(nx.dot(Xsb, A_log) + b_log)

    Cst = np.cov(Xst.T)
    Cst_log = np.cov(Xst_log.T)

    np.testing.assert_allclose(Cst_log, Cst, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(Ct, Cst, rtol=1e-2, atol=1e-2)


def test_bures_wasserstein_mapping_hd(nx):
    ns = 100
    nt = 100

    Xs, Xt, ll = make_gauss_hd(
        ns, nt, p=50, dim=10, m_diff=5.0, a=(7.0, 7.0), b=(1.0, 1.0)
    )

    ms = ll["ms"]
    mt = ll["mt"]
    sigma2_s = ll["sigma2_s"]
    sigma2_t = ll["sigma2_t"]
    ls = ll["ls"]
    lt = ll["lt"]
    Us = ll["Us"]
    Ut = ll["Ut"]
    Cs = ll["Cs"]
    Ct = ll["Ct"]

    ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t, Cs, Ct = nx.from_numpy(
        ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t, Cs, Ct
    )

    A_hd, b_hd = ot.gaussian.bures_wasserstein_mapping_hd(
        ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t, log=False
    )
    A, b = ot.gaussian.bures_wasserstein_mapping(ms, mt, Cs, Ct, log=False)

    np.testing.assert_allclose(A_hd, A, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(b_hd, b, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("bias", [True, False])
def test_empirical_bures_wasserstein_mapping(nx, bias):
    ns = 50
    nt = 50

    Xs, ys = make_data_classif("3gauss", ns)
    Xt, yt = make_data_classif("3gauss2", nt)

    if not bias:
        ms = np.mean(Xs, axis=0)[None, :]
        mt = np.mean(Xt, axis=0)[None, :]

        Xs = Xs - ms
        Xt = Xt - mt

    Xsb, Xtb = nx.from_numpy(Xs, Xt)

    A, b, log = ot.gaussian.empirical_bures_wasserstein_mapping(
        Xsb, Xtb, log=True, bias=bias
    )
    A_log, b_log = ot.gaussian.empirical_bures_wasserstein_mapping(
        Xsb, Xtb, log=False, bias=bias
    )

    Xst = nx.to_numpy(nx.dot(Xsb, A) + b)
    Xst_log = nx.to_numpy(nx.dot(Xsb, A_log) + b_log)

    Ct = np.cov(Xt.T)
    Cst = np.cov(Xst.T)
    Cst_log = np.cov(Xst_log.T)

    np.testing.assert_allclose(Cst_log, Cst, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(Ct, Cst, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("bias", [True, False])
def test_empirical_bures_wasserstein_mapping_hd(nx, bias):
    ns = 100
    nt = 100

    id_ = 2
    p_ = 30

    Xs, Xt, ll = ot.datasets.make_gauss_hd(
        ns, nt, p=p_, dim=id_, m_diff=5.0, a=(6.0, 6.0), b=(1.0, 1.0)
    )

    # covariance matrix of the target
    Ct = ll["Ct"]

    if not bias:
        ms = np.mean(Xs, axis=0)[None, :]
        mt = np.mean(Xt, axis=0)[None, :]

        Xs = Xs - ms
        Xt = Xt - mt

    # ds = dt = np.array([id_])
    Xs, Xt = nx.from_numpy(Xs, Xt)

    A, b, log = ot.gaussian.empirical_bures_wasserstein_mapping_hd(
        Xs, Xt, id_, log=True, bias=bias
    )

    Xst = nx.dot(Xs, A) + b

    mst = nx.mean(Xst, axis=0)[None, :]
    Xst = Xst - mst

    Cst = nx.dot(Xst.T, Xst) / ns

    eigtp = nx.eigh(Cst)
    a_tp = eigtp[0][-id_:]
    sgm2_tp = (nx.trace(Cst) - nx.sum(a_tp)) / (Cst.shape[0] - id_)
    Qtp = eigtp[1]
    Utp = Qtp[:, -id_:]
    ltp = a_tp - sgm2_tp
    Cst = nx.to_numpy(dots(Utp, nx.diag(ltp), Utp.T) + sgm2_tp * nx.eye(p_))

    np.testing.assert_allclose(Ct, Cst, rtol=1.0, atol=1.0)


def test_empirical_bures_wasserstein_mapping_numerical_error_warning():
    # 766 source samples in 800 dimensions: with reg=0 the source covariance is
    # singular and no Bures-Wasserstein map exists
    rng = np.random.RandomState(42)
    Xs = rng.rand(766, 800) * 5
    Xt = rng.rand(295, 800) * 2
    with pytest.warns(UserWarning, match="does not transport"):
        ot.gaussian.empirical_bures_wasserstein_mapping(Xs, Xt, reg=0)


def test_empirical_bures_wasserstein_mapping_ill_conditioned_is_accurate():
    # same data with reg=1e-8: the source covariance is ill-conditioned but
    # invertible, so the map exists; it used to come back NaN because rounding
    # pushed eigenvalues of a PSD matrix below zero before the square root
    rng = np.random.RandomState(42)
    Xs = rng.rand(766, 800) * 5
    Xt = rng.rand(295, 800) * 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        A, b, log = ot.gaussian.empirical_bures_wasserstein_mapping(
            Xs, Xt, reg=1e-8, log=True
        )
    assert is_all_finite(A, b)
    Cs, Ct = log["Cs"], log["Ct"]
    np.testing.assert_allclose(dots(A, Cs, A), Ct, rtol=1e-6, atol=1e-6)


def test_bures_wasserstein_mapping_warns_on_singular_source():
    rng = np.random.RandomState(0)
    Y = rng.randn(200, 10)
    Ct = np.cov(Y.T)

    Z = rng.randn(5, 10)  # 5 samples in 10 dimensions
    with pytest.warns(UserWarning, match="does not transport"):
        ot.gaussian.bures_wasserstein_mapping(
            Z.mean(0), Y.mean(0), np.cov(Z.T, bias=True), Ct
        )

    X = rng.randn(200, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ot.gaussian.bures_wasserstein_mapping(X.mean(0), Y.mean(0), np.cov(X.T), Ct)


@pytest.mark.skipif(not ot.backend.jax, reason="jax not available")
def test_bures_wasserstein_mapping_jax_transforms():
    # the accuracy check reads values back to NumPy, which traced values do not
    # allow; jit and grad through the mapping must still work
    jax = ot.backend.jax
    rng = np.random.RandomState(0)
    X, Y = rng.randn(50, 5), rng.randn(60, 5)
    nx = ot.backend.JaxBackend()
    ms, mt, Cs, Ct = nx.from_numpy(X.mean(0), Y.mean(0), np.cov(X.T), np.cov(Y.T))

    def f(Cs, Ct):
        return ot.gaussian.bures_wasserstein_mapping(ms, mt, Cs, Ct)[0]

    np.testing.assert_allclose(jax.jit(f)(Cs, Ct), f(Cs, Ct), rtol=1e-8)
    for argnums in (0, 1):
        g = jax.grad(lambda Cs, Ct: f(Cs, Ct).sum(), argnums=argnums)(Cs, Ct)
        assert np.all(np.isfinite(g))


def test_bures_distance_rank_deficient(nx):
    rng = np.random.RandomState(1)
    d = 10
    for rank in (9, 5, 2):
        F = rng.randn(d, rank)
        C = nx.from_numpy(F @ F.T / rank)
        # B(C, C) = 0 for any PSD C; this used to give NaN or LinAlgError
        np.testing.assert_allclose(
            nx.to_numpy(ot.gaussian.bures_distance(C, C)), 0, atol=1e-6
        )

    # commuting case with a shared null space: B^2 = sum (sqrt(a) - sqrt(b))^2
    a = rng.rand(d) + 0.1
    b = rng.rand(d) + 0.1
    a[:4] = b[:4] = 0.0
    expected = np.sqrt(np.sum((np.sqrt(a) - np.sqrt(b)) ** 2))
    Cs, Ct = nx.from_numpy(np.diag(a), np.diag(b))
    np.testing.assert_allclose(
        nx.to_numpy(ot.gaussian.bures_distance(Cs, Ct)), expected, rtol=1e-6
    )


def test_bures_wasserstein_distance(nx):
    ms, mt = np.array([0]).astype(np.float32), np.array([10]).astype(np.float32)
    Cs, Ct = np.array([[1]]).astype(np.float32), np.array([[1]]).astype(np.float32)
    msb, mtb, Csb, Ctb = nx.from_numpy(ms, mt, Cs, Ct)
    Wb_log, log = ot.gaussian.bures_wasserstein_distance(msb, mtb, Csb, Ctb, log=True)
    Wb = ot.gaussian.bures_wasserstein_distance(msb, mtb, Csb, Ctb, log=False)
    Wb2 = ot.gaussian.bures_distance(Csb, Ctb, log=False)

    np.testing.assert_allclose(
        nx.to_numpy(Wb_log), nx.to_numpy(Wb), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(10, nx.to_numpy(Wb), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(0, Wb2, rtol=1e-2, atol=1e-2)


def test_bures_wasserstein_distance_batch(nx):
    n = 50
    k = 2
    X = []
    y = []
    m = []
    C = []
    for _ in range(k):
        X_, y_ = make_data_classif("3gauss", n)
        m_ = np.mean(X_, axis=0)[None, :]
        C_ = np.cov(X_.T)
        X.append(X_)
        y.append(y_)
        m.append(m_)
        C.append(C_)
    m = np.array(m)
    C = np.array(C)
    X = nx.from_numpy(*X)
    m = nx.from_numpy(m)
    C = nx.from_numpy(C)

    Wb = ot.gaussian.bures_wasserstein_distance(m[0, 0], m[1, 0], C[0], C[1], log=False)

    # Test cross vs 1
    Wb2 = ot.gaussian.bures_wasserstein_distance(
        m[0, 0][None], m[1, 0][None], C[0][None], C[1][None]
    )
    np.testing.assert_allclose(nx.to_numpy(Wb), nx.to_numpy(Wb2[0, 0]), atol=1e-5)
    np.testing.assert_equal(Wb2.shape, (1, 1))

    Wb2 = ot.gaussian.bures_wasserstein_distance(m[:, 0], m[1, 0][None], C, C[1][None])
    np.testing.assert_allclose(nx.to_numpy(Wb), nx.to_numpy(Wb2[0, 0]), atol=1e-5)
    np.testing.assert_allclose(0, nx.to_numpy(Wb2[1, 0]), atol=1e-5)
    np.testing.assert_equal(Wb2.shape, (2, 1))

    Wb2 = ot.gaussian.bures_wasserstein_distance(m[:, 0], m[:, 0], C, C)
    np.testing.assert_allclose(nx.to_numpy(Wb), nx.to_numpy(Wb2[1, 0]), atol=1e-5)
    np.testing.assert_allclose(nx.to_numpy(Wb), nx.to_numpy(Wb2[0, 1]), atol=1e-5)
    np.testing.assert_allclose(0, nx.to_numpy(Wb2[0, 0]), atol=1e-5)
    np.testing.assert_allclose(0, nx.to_numpy(Wb2[1, 1]), atol=1e-5)
    np.testing.assert_equal(Wb2.shape, (2, 2))

    # Test paired
    Wb3 = ot.gaussian.bures_wasserstein_distance(m[:, 0], m[:, 0], C, C, paired=True)
    np.testing.assert_allclose(0, nx.to_numpy(Wb3[0]), atol=1e-5)
    np.testing.assert_allclose(0, nx.to_numpy(Wb3[1]), atol=1e-5)

    m_rev = np.zeros((k, 2))
    C_rev = np.zeros((k, 2, 2))
    m_rev[0] = m[1, 0]
    m_rev[1] = m[0, 0]
    C_rev[0] = C[1]
    C_rev[1] = C[0]
    m_rev = nx.from_numpy(m_rev)
    C_rev = nx.from_numpy(C_rev)

    Wb3 = ot.gaussian.bures_wasserstein_distance(m_rev, m[:, 0], C_rev, C, paired=True)
    np.testing.assert_allclose(nx.to_numpy(Wb2)[0, 1], nx.to_numpy(Wb3)[0], atol=1e-5)
    np.testing.assert_allclose(nx.to_numpy(Wb2)[0, 1], nx.to_numpy(Wb3)[0], atol=1e-5)

    with pytest.raises(AssertionError):
        Wb3 = ot.gaussian.bures_wasserstein_distance(m[0, 0], m[:, 0], C[0], C)


@pytest.mark.parametrize("sub_the_same", [True, False])
def test_bures_wasserstein_distance_hd(nx, sub_the_same):
    ns = 100
    nt = 100

    m_diff = 4.0

    if sub_the_same:
        Xs, Xt, ll = make_gauss_hd(
            ns,
            nt,
            p=50,
            dim=10,
            m_diff=m_diff,
            a=(7.0, 7.0),
            b=(1.0, 1.0),
            sub_the_same=True,
        )

        ms = ll["ms"]
        mt = ll["mt"]
        sigma2_s = ll["sigma2_s"]
        sigma2_t = ll["sigma2_t"]
        ls = ll["ls"]
        lt = ll["lt"]
        Us = ll["Us"]
        Ut = ll["Ut"]

        ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t = nx.from_numpy(
            ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t
        )

        W = ot.gaussian.bures_wasserstein_distance_hd(
            ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t
        )

        np.testing.assert_allclose(m_diff, W, rtol=1e-4, atol=1e-4)

    else:
        Xs, Xt, ll = make_gauss_hd(
            ns, nt, p=50, dim=10, m_diff=m_diff, a=(7.0, 7.0), b=(1.0, 1.0)
        )

        ms = ll["ms"]
        mt = ll["mt"]
        sigma2_s = ll["sigma2_s"]
        sigma2_t = ll["sigma2_t"]
        ls = ll["ls"]
        lt = ll["lt"]
        Us = ll["Us"]
        Ut = ll["Ut"]
        Cs = ll["Cs"]
        Ct = ll["Ct"]

        ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t, Cs, Ct = nx.from_numpy(
            ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t, Cs, Ct
        )

        W = ot.gaussian.bures_wasserstein_distance_hd(
            ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t
        )
        W_ = ot.gaussian.bures_wasserstein_distance(ms, mt, Cs, Ct)

        np.testing.assert_allclose(W, W_, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize("bias", [True, False])
def test_empirical_bures_wasserstein_distance(nx, bias):
    ns = 400
    nt = 400

    rng = np.random.RandomState(10)
    Xs = rng.normal(0, 1, ns)[:, np.newaxis]
    Xt = rng.normal(10 * bias, 1, nt)[:, np.newaxis]

    Xsb, Xtb = nx.from_numpy(Xs, Xt)
    Wb_log, log = ot.gaussian.empirical_bures_wasserstein_distance(
        Xsb, Xtb, log=True, bias=bias
    )
    Wb = ot.gaussian.empirical_bures_wasserstein_distance(
        Xsb, Xtb, log=False, bias=bias
    )

    np.testing.assert_allclose(
        nx.to_numpy(Wb_log), nx.to_numpy(Wb), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(10 * bias, nx.to_numpy(Wb), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("bias", [True, False])
def test_empirical_bures_wasserstein_distance_hd(nx, bias):
    ns = 400
    nt = 400

    id_ = 2
    p_ = 30

    if bias:
        m_diff = 5.0
    else:
        m_diff = 0.0

    Xs, Xt, ll = ot.datasets.make_gauss_hd(
        ns, nt, p=p_, dim=id_, m_diff=m_diff, a=(6.0, 6.0), b=(1.0, 1.0)
    )

    # The actual Wasserstein distance:

    ms = ll["ms"]
    mt = ll["mt"]
    sigma2_s = ll["sigma2_s"]
    sigma2_t = ll["sigma2_t"]
    ls = ll["ls"]
    lt = ll["lt"]
    Us = ll["Us"]
    Ut = ll["Ut"]

    ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t = nx.from_numpy(
        ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t
    )

    W = ot.gaussian.bures_wasserstein_distance_hd(
        ms, mt, Us, Ut, ls, lt, sigma2_s, sigma2_t
    )

    # The estimated Wasserstein distance

    if not bias:
        ms = np.mean(Xs, axis=0)[None, :]
        mt = np.mean(Xt, axis=0)[None, :]

        Xs = Xs - ms
        Xt = Xt - mt

    Xsb, Xtb = nx.from_numpy(Xs, Xt)

    W_, log = ot.gaussian.empirical_bures_wasserstein_distance_hd(
        Xsb, Xtb, id_, log=True, bias=bias
    )

    np.testing.assert_allclose(W, W_, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize(
    "method",
    [
        "fixed_point",
        "gradient_descent",
        "stochastic_gradient_descent",
        "averaged_stochastic_gradient_descent",
    ],
)
def test_bures_wasserstein_barycenter(nx, method):
    n = 30
    k = 3
    X = []
    y = []
    m = []
    C = []
    for _ in range(k):
        X_, y_ = make_data_classif("3gauss", n, random_state=42 + k)
        m_ = np.mean(X_, axis=0)[None, :]
        C_ = np.cov(X_.T)
        X.append(X_)
        y.append(y_)
        m.append(m_)
        C.append(C_)
    m = np.array(m)
    C = np.array(C)
    X = nx.from_numpy(*X)
    m = nx.from_numpy(m)[:, 0]
    C = nx.from_numpy(C)

    mblog, Cblog, log = ot.gaussian.bures_wasserstein_barycenter(
        m, C, method=method, log=True, num_iter=10
    )
    mb, Cb = ot.gaussian.bures_wasserstein_barycenter(
        m, C, method=method, log=False, num_iter=10
    )

    np.testing.assert_allclose(Cb, Cblog, rtol=1e-1, atol=1e-1)
    np.testing.assert_allclose(mb, mblog, rtol=1e-2, atol=1e-2)

    # Test weights argument
    weights = nx.ones(k) / k
    mbw, Cbw = ot.gaussian.bures_wasserstein_barycenter(
        m, C, weights=weights, method=method, log=False
    )
    np.testing.assert_allclose(Cbw, Cb, rtol=1e-1, atol=1e-1)

    # test with closed form for diagonal covariance matrices
    Cdiag = [nx.diag(nx.diag(C[i])) for i in range(k)]
    Cdiag = nx.stack(Cdiag, axis=0)
    mbdiag, Cbdiag = ot.gaussian.bures_wasserstein_barycenter(
        m, Cdiag, method=method, log=False
    )

    Cdiag_sqrt = [nx.sqrtm(C) for C in Cdiag]
    Cdiag_sqrt = nx.stack(Cdiag_sqrt, axis=0)
    Cdiag_mean = nx.mean(Cdiag_sqrt, axis=0)
    Cdiag_cf = Cdiag_mean @ Cdiag_mean

    np.testing.assert_allclose(Cbdiag, Cdiag_cf, rtol=1e-2, atol=1e-2)


def test_fixedpoint_vs_gradientdescent_bures_wasserstein_barycenter(nx):
    n = 30
    k = 3
    X = []
    y = []
    m = []
    C = []
    for _ in range(k):
        X_, y_ = make_data_classif("3gauss", n, random_state=42 + k)
        m_ = np.mean(X_, axis=0)[None, :]
        C_ = np.cov(X_.T)
        X.append(X_)
        y.append(y_)
        m.append(m_)
        C.append(C_)
    m = np.array(m)
    C = np.array(C)
    X = nx.from_numpy(*X)
    m = nx.from_numpy(m)[:, 0]
    C = nx.from_numpy(C)

    mb, Cb = ot.gaussian.bures_wasserstein_barycenter(
        m, C, method="fixed_point", log=False
    )
    mb2, Cb2 = ot.gaussian.bures_wasserstein_barycenter(
        m, C, method="gradient_descent", log=False
    )

    np.testing.assert_allclose(mb, mb2, atol=1e-5)
    np.testing.assert_allclose(Cb, Cb2, atol=1e-5)

    # Test weights argument
    Cbw = ot.gaussian.bures_barycenter_fixpoint(C, weights=None)
    Cbw2 = ot.gaussian.bures_barycenter_gradient_descent(C, weights=None)
    np.testing.assert_allclose(Cbw, Cb, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(Cbw2, Cb2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "method", ["stochastic_gradient_descent", "averaged_stochastic_gradient_descent"]
)
def test_stochastic_gd_bures_wasserstein_barycenter(nx, method):
    n = 30
    k = 30
    X = []
    y = []
    m = []
    C = []
    for _ in range(k):
        X_, y_ = make_data_classif("3gauss", n)
        m_ = np.mean(X_, axis=0)[None, :]
        C_ = np.cov(X_.T)
        X.append(X_)
        y.append(y_)
        m.append(m_)
        C.append(C_)
    m = np.array(m)
    C = np.array(C)
    X = nx.from_numpy(*X)
    m = nx.from_numpy(m)[:, 0]
    C = nx.from_numpy(C)

    mb, Cb = ot.gaussian.bures_wasserstein_barycenter(
        m, C, method="fixed_point", log=False, num_iter=100
    )

    loss = nx.mean(ot.gaussian.bures_wasserstein_distance(mb[None], m, Cb[None], C))

    mb2, Cb2 = ot.gaussian.bures_wasserstein_barycenter(
        m, C, method=method, log=False, batch_size=n, num_iter=100
    )

    loss2 = nx.mean(ot.gaussian.bures_wasserstein_distance(mb2[None], m, Cb2[None], C))

    np.testing.assert_allclose(mb, mb2, atol=1e-5)
    # atol big for now because too slow, need to see if
    # it can be improved...
    np.testing.assert_allclose(Cb, Cb2, atol=1e-0)
    np.testing.assert_allclose(loss, loss2, atol=1e-2)

    with pytest.raises(ValueError):
        mb2, Cb2 = ot.gaussian.bures_wasserstein_barycenter(
            m, C, method=method, log=False, batch_size=-5
        )


def test_not_implemented_method(nx):
    n = 50
    k = 10
    X = []
    y = []
    m = []
    C = []
    for _ in range(k):
        X_, y_ = make_data_classif("3gauss", n)
        m_ = np.mean(X_, axis=0)[None, :]
        C_ = np.cov(X_.T)
        X.append(X_)
        y.append(y_)
        m.append(m_)
        C.append(C_)
    m = np.array(m)
    C = np.array(C)
    X = nx.from_numpy(*X)
    m = nx.from_numpy(m)[:, 0]
    C = nx.from_numpy(C)

    not_implemented = "new_method"
    with pytest.raises(ValueError):
        mb, Cb = ot.gaussian.bures_wasserstein_barycenter(
            m, C, method=not_implemented, log=False
        )


@pytest.mark.parametrize("bias", [True, False])
def test_empirical_bures_wasserstein_barycenter(nx, bias):
    n = 50
    k = 10
    X = []
    y = []
    for _ in range(k):
        X_, y_ = make_data_classif("3gauss", n)
        X.append(X_)
        y.append(y_)

    X = nx.from_numpy(*X)

    mblog, Cblog, log = ot.gaussian.empirical_bures_wasserstein_barycenter(
        X, log=True, bias=bias
    )
    mb, Cb = ot.gaussian.empirical_bures_wasserstein_barycenter(X, log=False, bias=bias)

    np.testing.assert_allclose(Cb, Cblog, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(mb, mblog, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("d_target", [1, 2, 3, 10])
def test_gaussian_gromov_wasserstein_distance(nx, d_target):
    ns = 400
    nt = 400

    rng = np.random.RandomState(10)
    Xs, ys = make_data_classif("3gauss", ns, random_state=rng)
    Xt, yt = make_data_classif("3gauss2", nt, random_state=rng)
    Xt = np.concatenate((Xt, rng.normal(0, 1, (nt, 8))), axis=1)
    Xt = Xt[:, 0:d_target].reshape((nt, d_target))

    ms = np.mean(Xs, axis=0)[None, :]
    mt = np.mean(Xt, axis=0)[None, :]
    Cs = np.cov(Xs.T)
    Ct = np.cov(Xt.T).reshape((d_target, d_target))

    Xsb, Xtb, msb, mtb, Csb, Ctb = nx.from_numpy(Xs, Xt, ms, mt, Cs, Ct)

    Gb, log = ot.gaussian.gaussian_gromov_wasserstein_distance(Csb, Ctb, log=True)
    Ge, log = ot.gaussian.empirical_gaussian_gromov_wasserstein_distance(
        Xsb, Xtb, log=True
    )

    # no log
    Ge0 = ot.gaussian.empirical_gaussian_gromov_wasserstein_distance(
        Xsb, Xtb, log=False
    )

    np.testing.assert_allclose(nx.to_numpy(Gb), nx.to_numpy(Ge), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(nx.to_numpy(Ge), nx.to_numpy(Ge0), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("d_target", [1, 2, 3, 10])
def test_gaussian_gromov_wasserstein_mapping(nx, d_target):
    ns = 400
    nt = 400

    rng = np.random.RandomState(10)
    Xs, ys = make_data_classif("3gauss", ns, random_state=rng)
    Xt, yt = make_data_classif("3gauss2", nt, random_state=rng)
    Xt = np.concatenate((Xt, rng.normal(0, 1, (nt, 8))), axis=1)
    Xt = Xt[:, 0:d_target].reshape((nt, d_target))

    ms = np.mean(Xs, axis=0)[None, :]
    mt = np.mean(Xt, axis=0)[None, :]
    Cs = np.cov(Xs.T)
    Ct = np.cov(Xt.T).reshape((d_target, d_target))

    Xsb, Xtb, msb, mtb, Csb, Ctb = nx.from_numpy(Xs, Xt, ms, mt, Cs, Ct)

    A, b, log = ot.gaussian.gaussian_gromov_wasserstein_mapping(
        msb, mtb, Csb, Ctb, log=True
    )
    Ae, be, loge = ot.gaussian.empirical_gaussian_gromov_wasserstein_mapping(
        Xsb, Xtb, log=True
    )

    # no log + skewness
    Ae0, be0 = ot.gaussian.empirical_gaussian_gromov_wasserstein_mapping(
        Xsb, Xtb, log=False, sign_eigs="skewness"
    )

    Xst = nx.to_numpy(nx.dot(Xsb, A) + b)
    Cst = np.cov(Xst.T)

    np.testing.assert_allclose(nx.to_numpy(A), nx.to_numpy(Ae))
    if d_target <= 2:
        np.testing.assert_allclose(Ct, Cst)

    # test the other way around (target to source)
    Ai, bi, logi = ot.gaussian.gaussian_gromov_wasserstein_mapping(
        mtb, msb, Ctb, Csb, log=True
    )

    Xtt = nx.to_numpy(nx.dot(Xtb, Ai) + bi)
    Ctt = np.cov(Xtt.T)

    if d_target >= 2:
        np.testing.assert_allclose(Cs, Ctt)


def test_bures_barycenter_fixpoint_no_convergence_warning():
    rng = np.random.RandomState(0)
    A = rng.randn(3, 4, 4)
    C = A @ A.transpose(0, 2, 1) + np.eye(4)[None]
    with pytest.warns(UserWarning, match="did not converge"):
        ot.gaussian.bures_barycenter_fixpoint(C, num_iter=1)


@pytest.mark.parametrize("batch_sizes", [(2, 1), (1, 3), (2, 3), (3, 2), (2, 2)])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bures_wasserstein_distance_unequal_batches(
    nx, batch_sizes, paired, log, dtype
):
    ns, nt = batch_sizes
    ms = np.array([[0, 0], [3, 4], [-2, 1]], dtype=dtype)[:ns]
    mt = np.array([[1, -1], [2, 5], [-3, 2]], dtype=dtype)[:nt]
    stds = np.array([[1, 2], [4, 5], [2, 3]], dtype=dtype)[:ns]
    stdt = np.array([[2, 3], [1, 4], [3, 1]], dtype=dtype)[:nt]
    Cs = np.array([np.diag(std**2) for std in stds])
    Ct = np.array([np.diag(std**2) for std in stdt])

    # For diagonal covariances, W2 is the Euclidean distance between the
    # concatenated means and standard deviations.
    reference = np.sqrt(
        np.sum((ms[:, None] - mt[None]) ** 2, axis=-1)
        + np.sum((stds[:, None] - stdt[None]) ** 2, axis=-1)
    )
    if paired and ns == nt:
        reference = reference.diagonal()

    inputs = nx.from_numpy(ms, mt, Cs, Ct)
    snapshots = [nx.to_numpy(value).copy() for value in inputs]
    result = ot.gaussian.bures_wasserstein_distance(*inputs, paired=paired, log=log)
    if log:
        result, info = result
        assert info["Cs12"].shape == Cs.shape

    assert result.shape == reference.shape
    np.testing.assert_allclose(nx.to_numpy(result), reference, rtol=1e-6, atol=1e-6)
    nx.assert_same_dtype_device(inputs[0], result)
    assert nx.to_numpy(result).dtype == dtype
    for value, snapshot in zip(inputs, snapshots):
        np.testing.assert_array_equal(nx.to_numpy(value), snapshot)
