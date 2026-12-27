"""Tests for module datasets"""

# License: MIT License

import numpy as np
import pytest

from ot.datasets import (
    get_2D_samples_gauss,
    get_data_classif,
    make_2D_samples_gauss,
    make_data_classif,
    make_gauss_hd,
)


def test_make_data_classif_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown dataset"):
        make_data_classif("not_a_dataset", 10)


def test_make_gauss_hd_sample_sizes():
    ns, nt, p = 7, 11, 6

    Xs, Xt, _ = make_gauss_hd(ns, nt, p=p, dim=2)

    assert Xs.shape == (ns, p)
    assert Xt.shape == (nt, p)


@pytest.mark.parametrize("n, p", [(5, 0.5), (7, 0.3), (100, 0.29), (10, 0.5)])
def test_make_data_classif_2gauss_prop_sample_size(n, p):
    X, y = make_data_classif("2gauss_prop", n, p=p, random_state=0)

    assert X.shape == (n, 2)
    assert y.shape == (n,)
    assert np.sum(y == 1) == int(p * n)


def test_deprecated_generators_pass_arguments():
    with pytest.warns(DeprecationWarning):
        X, y = get_data_classif("gaussrot", 20, nz=0.1, theta=1.0, random_state=42)
    X2, y2 = make_data_classif("gaussrot", 20, nz=0.1, theta=1.0, random_state=42)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, y2)

    m, sigma = np.array([1.0, -1.0]), np.array([[2.0, 0.5], [0.5, 1.0]])
    with pytest.warns(DeprecationWarning):
        X = get_2D_samples_gauss(10, m, sigma, random_state=42)
    np.testing.assert_array_equal(
        X, make_2D_samples_gauss(10, m, sigma, random_state=42)
    )
