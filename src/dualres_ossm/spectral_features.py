import numpy as np
from scipy.fft import fft

from numba import njit

NFFT = 1024
WINDOW = np.hanning(NFFT + 1)[:-1]
FIRST, SECOND = np.where(np.fromfunction(
    lambda i, j: (j <= i) & (j <= NFFT - 2*i), (NFFT//2+1, NFFT//2+1)))
DIAGONAL = FIRST == SECOND


@njit(cache=True, nogil=True)
def triple_mean(spectra, first, second):
    result = np.empty(len(first), dtype=np.complex128)
    for index in range(len(first)):
        i, j = first[index], second[index]
        value = 0.0j
        for segment in range(spectra.shape[0]):
            value += spectra[segment, i] * spectra[segment, j] * np.conj(spectra[segment, i+j])
        result[index] = value / spectra.shape[0]
    return result


def segment_fft(x):
    frames = np.asarray(x, dtype=np.float64).reshape(-1, NFFT)
    frames = frames - frames.mean(axis=1, keepdims=True)
    return fft(frames * WINDOW, axis=1, workers=1) / NFFT


def entropy(probabilities):
    positive = probabilities[probabilities > 0]
    return -float(np.sum(positive * np.log(positive)))


def extract(window):
    x = np.asarray(window, dtype=np.float64)
    assert x.shape == (32768,) and np.isfinite(x).all()
    x = x - x.mean()
    rms = np.sqrt(np.mean(x*x))
    if rms < 1e-10:
        return np.zeros(8)
    spectra = segment_fft(x / rms)
    bispectrum = triple_mean(spectra, FIRST, SECOND)
    magnitude = np.abs(bispectrum)
    total = magnitude.sum()
    if total < 1e-30:
        return np.zeros(8)
    floor = max(1e-30, 1e-12*magnitude.max())
    logs = np.log(np.maximum(magnitude, floor))
    squared = magnitude*magnitude
    bins, _ = np.histogram(np.angle(bispectrum), bins=16, range=(-np.pi, np.pi))
    denominator = bispectrum.sum()
    centers = (0., 0.)
    if abs(denominator) >= 1e-12*total:
        centers = (float(np.real(np.sum(FIRST*bispectrum)/denominator)),
                   float(np.real(np.sum(SECOND*bispectrum)/denominator)))
    values = np.array([logs.sum(), logs[DIAGONAL].sum(),
                       np.sum(FIRST[DIAGONAL]*logs[DIAGONAL]), entropy(magnitude/total),
                       entropy(squared/squared.sum()), -entropy(bins/bins.sum()), *centers])
    assert np.isfinite(values).all()
    return values
