import numpy as np
import scipy.linalg as splin


def _vca(data, n_endmembers, *, snr_input=0, seed=None):
    """
    Copyright 2018 Adrien Lagrange

    Licensed under the Apache License, Version 2.0.

    Source code available at: https://github.com/Laadr/VCA

    Changes:
    - sp -> np;
    - removed comments;
    - removed semicolons at the end of lines;
    - removed verbose option and print statements;
    - renamed some variables;
    - only return endmembers;
    """
    if n_endmembers == 1:
        return data[[np.argmax(np.linalg.norm(data, axis=1))]]
    rng = np.random.default_rng(seed) if seed is not None else np.random

    # Transpose data to comply with code
    data = data.T

    N = data.shape[1]

    # Estimate SNR
    # ------------
    if snr_input == 0:
        data_mean = np.mean(data, axis=1, keepdims=True)
        data_centered = data - data_mean  # data with zero-mean
        Ud = splin.svd(np.dot(data_centered, data_centered.T) / float(N))[0][:, :n_endmembers]
        x_p = np.dot(Ud.T, data_centered)

        P_y = np.sum(data ** 2) / float(N)
        P_x = np.sum(x_p ** 2) / float(N) + np.sum(data_mean ** 2)
        signal_power = P_x - n_endmembers / data.shape[0] * P_y
        noise_power = P_y - P_x
        # Exact low-rank mixtures can have zero or slightly negative noise
        # power from rounding; they belong to the high-SNR branch.
        if signal_power <= 0:
            SNR = -np.inf
        elif noise_power <= 0:
            SNR = np.inf
        else:
            SNR = 10 * np.log10(signal_power / noise_power)
    else:
        SNR = snr_input

    SNR_th = 15 + 10 * np.log10(n_endmembers)

    # Projection to n_endmembers-1 subspace if SNR < SNR_th; else, no projective projection
    # -------------------------------------------------------------------------------------
    if SNR < SNR_th:
        d = n_endmembers - 1
        if snr_input == 0:
            Ud = Ud[:, :d]
        else:
            data_mean = np.mean(data, axis=1, keepdims=True)
            data_centered = data - data_mean

            Ud = splin.svd(np.dot(data_centered, data_centered.T) / float(N))[0][:, :d]  # computes the p-projection matrix
            x_p = np.dot(Ud.T, data_centered)

        Yp = np.dot(Ud, x_p[:d, :]) + data_mean

        x = x_p[:d, :]
        c = np.amax(np.sum(x ** 2, axis=0)) ** 0.5
        y = np.vstack((x, c * np.ones((1, N))))
    else:
        d = n_endmembers
        Ud = splin.svd(np.dot(data, data.T) / float(N))[0][:, :d]

        x_p = np.dot(Ud.T, data)
        Yp = np.dot(Ud, x_p[:d, :])

        x = np.dot(Ud.T, data)
        u = np.mean(x, axis=1, keepdims=True)
        y = x / np.dot(u.T, x)

    # VCA algorithm
    # -------------
    indice = np.zeros((n_endmembers), dtype=int)
    A = np.zeros((n_endmembers, n_endmembers))
    A[-1, 0] = 1

    for i in range(n_endmembers):
        w = rng.random((n_endmembers, 1))
        f = w - np.dot(A, np.dot(splin.pinv(A), w))
        f = f / splin.norm(f)

        v = np.dot(f.T, y)

        indice[i] = np.argmax(np.absolute(v))
        A[:, i] = y[:, indice[i]]

    Ae = Yp[:, indice]

    return Ae.T
