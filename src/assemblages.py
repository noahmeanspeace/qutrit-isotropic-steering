"""Alice effects and Bob's unnormalized states in computational bases."""
import numpy as np


def mub_effects():
    eye = np.eye(3, dtype=complex)
    settings = [[np.outer(e, e) for e in eye]]
    j = np.arange(3)
    for b in range(3):
        vectors = [np.exp(2j * np.pi * ((b*j*j + a*j) % 3) / 3) / np.sqrt(3)
                   for a in range(3)]
        settings.append([np.outer(u, u.conj()) for u in vectors])
    return np.array(settings)


def assemblage(effect, visibility, model="isotropic"):
    trace = np.trace(effect)
    white = trace * np.eye(3) / 9
    if model == "isotropic":
        pure = effect.T / 3
    elif model == "werner":
        pure = (trace * np.eye(3) - effect) / 6
    else:
        raise ValueError(model)
    return (1-visibility)*white + visibility*pure


def direct_trace(effect, visibility, model="isotropic"):
    if model == "isotropic":
        ket = np.eye(3).reshape(9)
        endpoint = np.outer(ket, ket) / 3
    elif model == "werner":
        swap = np.eye(9).reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
        endpoint = (np.eye(9)-swap) / 6
    else:
        raise ValueError(model)
    rho = visibility*endpoint + (1-visibility)*np.eye(9)/9
    action = np.kron(effect, np.eye(3)) @ rho
    return np.trace(action.reshape(3, 3, 3, 3), axis1=0, axis2=2)

