import numpy as onp
import jax
import jax.numpy as np
from jax.scipy.stats import norm, multivariate_normal

from encoding_information.models.gaussian_process import _compute_stationary_log_likelihood


def _separable_ar1_cov(n, rho, sigma):
    idx = onp.arange(n)
    c = rho ** onp.abs(idx[:, None] - idx[None, :])
    return sigma**2 * onp.kron(c, c)


def test_white_noise_images_larger_than_patch():
    # i.i.d. pixels: the exact answer is the mean of the 1D Gaussian log pdfs
    patch_size, image_size, mean, sigma = 3, 5, 10.0, 2.0
    cov_mat = np.eye(patch_size**2) * sigma**2
    samples = mean + sigma * jax.random.normal(jax.random.PRNGKey(0), (4, image_size, image_size))
    expected = norm.logpdf(samples, loc=mean, scale=sigma).mean(axis=(1, 2))

    ll = _compute_stationary_log_likelihood(samples, cov_mat, mean)
    assert np.allclose(ll, expected.mean(), rtol=1e-4)

    ll_per_example = _compute_stationary_log_likelihood(samples, cov_mat, mean, average=False)
    assert ll_per_example.shape == (4,)
    assert np.allclose(ll_per_example, expected, rtol=1e-4)


def test_correlated_images_larger_than_patch():
    # separable AR(1) field: a 3x3 causal window gives the exact raster-scan conditionals,
    # so the result must match the full multivariate Gaussian log pdf of the whole image
    patch_size, image_size, mean, sigma, rho = 3, 5, 10.0, 2.0, 0.6
    full_cov = _separable_ar1_cov(image_size, rho, sigma)
    cov_mat = np.array(_separable_ar1_cov(patch_size, rho, sigma))
    samples = jax.random.multivariate_normal(jax.random.PRNGKey(1), mean * np.ones(image_size**2),
                                             np.array(full_cov), (4,)).reshape(4, image_size, image_size)
    expected = np.array([multivariate_normal.logpdf(s.reshape(-1), mean * np.ones(image_size**2), full_cov)
                         for s in samples]) / image_size**2

    ll = _compute_stationary_log_likelihood(samples, cov_mat, mean)
    assert np.allclose(ll, expected.mean(), rtol=1e-4)


def _same_size_case():
    patch_size, mean, sigma, rho = 3, 10.0, 2.0, 0.6
    cov_mat = np.array(_separable_ar1_cov(patch_size, rho, sigma))
    samples = jax.random.multivariate_normal(jax.random.PRNGKey(2), mean * np.ones(patch_size**2),
                                             cov_mat, (4,)).reshape(4, patch_size, patch_size)
    expected = np.array([multivariate_normal.logpdf(s.reshape(-1), mean * np.ones(patch_size**2), cov_mat)
                         for s in samples]) / patch_size**2

    return samples, cov_mat, mean, expected


def test_images_same_size_as_patch_direct():
    samples, cov_mat, mean, expected = _same_size_case()
    assert np.allclose(_compute_stationary_log_likelihood(samples, cov_mat, mean), expected.mean(), rtol=1e-4)


def test_images_same_size_as_patch_iterative():
    samples, cov_mat, mean, expected = _same_size_case()
    ll = _compute_stationary_log_likelihood(samples, cov_mat, mean, prefer_iterative=True)
    assert np.allclose(ll, expected.mean(), rtol=1e-4)
