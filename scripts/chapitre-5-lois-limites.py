"""Quantiles et densités des lois limites des tests de racine unitaire.

Ce script produit les valeurs critiques et les courbes de densité du
chapitre 5 (cours/chapitre-5.tex). Les lois limites des statistiques de
Dickey-Fuller, de KPSS et de Schmidt-Phillips sont des fonctionnelles du
mouvement brownien qui n'ont pas d'expression simple : on les approche en
simulant les statistiques sur des échantillons de grande taille (T = 1000)
sous l'hypothèse nulle.

Statistiques simulées (N = 20 000 tirages, e_t ~ N(0, 1)) :

* Dickey-Fuller, sous H0 : Y_t = Y_{t-1} + e_t, Y_0 = 0. On régresse
  Delta Y_t sur Y_{t-1} (cas « sans constante »), sur 1 et Y_{t-1} (cas
  « constante »), ou sur 1, t et Y_{t-1} (cas « tendance »), et l'on
  calcule T (phi_hat - 1) et la statistique de Student t.
* KPSS, sous H0 : Y_t = u_t, u_t ~ N(0, 1) indépendants. On calcule les
  résidus e_t de la régression de Y_t sur 1 (cas « niveau ») ou sur 1 et t
  (cas « tendance »), leurs sommes partielles S_t, et la statistique
  T^{-2} sum S_t^2 / sigma_hat^2, avec sigma_hat^2 = (1/T) sum e_t^2 (les
  u_t sont indépendants : la variance de long terme est la variance).
* Schmidt-Phillips, sous H0 : Y_t = Y_{t-1} + e_t. On calcule
  xi_tilde = (Y_T - Y_1)/(T - 1), la série sans tendance
  S_t = Y_t - Y_1 - xi_tilde (t - 1), puis la régression de Delta Y_t sur 1
  et S_{t-1} : rho_tilde = T phi_tilde et tau_tilde est la statistique de
  Student de phi_tilde.
* Engle-Granger, sous H0 (pas de cointégration) : X_t et Y_t sont deux
  marches aléatoires indépendantes. On régresse Y_t sur 1 et X_t par les
  MCO, puis on calcule la statistique t de Dickey-Fuller sur les résidus
  z_t (régression de Delta z_t sur z_{t-1}, sans constante : les résidus
  sont de moyenne nulle). Générateur distinct : les autres résultats ne
  dépendent pas de cette partie.

Le script affiche les quantiles à 1 %, 5 % et 10 % de chaque statistique
(et la moyenne de la statistique KPSS, à comparer à 1/6 et 1/15), puis les
coordonnées pgfplots des densités de la statistique t de Dickey-Fuller dans
les cas « sans constante » et « constante », estimées par noyau gaussien sur
une grille de pas 0,1 entre -5 et 3.

Usage : python3 chapitre-5-lois-limites.py
Dépendances : numpy, scipy. Durée : une à deux minutes.
"""

import numpy as np
from scipy.stats import gaussian_kde

SEED = 5
N = 20000       # nombre de tirages
T = 1000        # taille des échantillons
CHUNK = 1000    # tirages traités simultanément
LEVELS = (0.01, 0.05, 0.10)
GRID = np.round(np.arange(-5, 3.01, 0.1), 1)


def residual_maker(z):
    """Matrice M = I - Z (Z'Z)^{-1} Z' qui retire la projection sur Z."""
    return np.eye(z.shape[0]) - z @ np.linalg.solve(z.T @ z, z.T)


def dickey_fuller(y, m):
    """T (phi_hat - 1) et t de Dickey-Fuller pour des marches aléatoires.

    y : tableau (n, T + 1) de trajectoires commençant à Y_0 = 0 ;
    m : matrice qui retire les termes déterministes (None si aucun), de
        sorte que la régression de Delta Y_t sur Y_{t-1} après passage par m
        donne le coefficient de Y_{t-1} de la régression complète (théorème
        de Frisch-Waugh-Lovell).
    """
    dy = np.diff(y, axis=1)
    lag = y[:, :-1]
    k = 1
    if m is not None:
        dy, lag = dy @ m, lag @ m
        k += np.linalg.matrix_rank(np.eye(T) - m)
    rho = np.sum(lag * dy, axis=1) / np.sum(lag ** 2, axis=1)
    u = dy - rho[:, None] * lag
    s2 = np.sum(u ** 2, axis=1) / (T - k)
    t = rho / np.sqrt(s2 / np.sum(lag ** 2, axis=1))
    return T * rho, t


def kpss(u, m):
    """Statistique KPSS (variance de long terme = variance) sous H0."""
    e = u @ m
    s = np.cumsum(e, axis=1)
    sigma2 = np.mean(e ** 2, axis=1)
    return np.sum(s ** 2, axis=1) / (T ** 2 * sigma2)


def schmidt_phillips(y):
    """rho_tilde et tau_tilde de Schmidt-Phillips sous H0.

    y : tableau (n, T) de marches aléatoires Y_1, ..., Y_T.
    """
    t = np.arange(T)
    xi = (y[:, -1] - y[:, 0]) / (T - 1)
    s = y - y[:, :1] - xi[:, None] * t
    dy = np.diff(y, axis=1)                 # Delta Y_t, t = 2..T
    lag = s[:, :-1]                         # S_{t-1}
    dy_c = dy - dy.mean(axis=1, keepdims=True)
    lag_c = lag - lag.mean(axis=1, keepdims=True)
    phi = np.sum(lag_c * dy_c, axis=1) / np.sum(lag_c ** 2, axis=1)
    u = dy_c - phi[:, None] * lag_c
    s2 = np.sum(u ** 2, axis=1) / (T - 1 - 2)
    tau = phi / np.sqrt(s2 / np.sum(lag_c ** 2, axis=1))
    return T * phi, tau


def engle_granger(x, y):
    """t de Dickey-Fuller sur les résidus de la régression de y sur 1 et x."""
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    beta = np.sum(xc * yc, axis=1) / np.sum(xc ** 2, axis=1)
    z = yc - beta[:, None] * xc
    dz = np.diff(z, axis=1)
    lag = z[:, :-1]
    rho = np.sum(lag * dz, axis=1) / np.sum(lag ** 2, axis=1)
    u = dz - rho[:, None] * lag
    s2 = np.sum(u ** 2, axis=1) / (dz.shape[1] - 1)
    return rho / np.sqrt(s2 / np.sum(lag ** 2, axis=1))


def quantiles(name, x):
    q = ", ".join(f"{lv:.0%} : {np.quantile(x, lv):7.3f}" for lv in LEVELS)
    print(f"{name:32s} {q}")


def upper_quantiles(name, x):
    q = ", ".join(f"{lv:.0%} : {np.quantile(x, 1 - lv):6.3f}" for lv in LEVELS)
    print(f"{name:32s} {q}  (moyenne {x.mean():.4f})")


def density(x):
    d = gaussian_kde(x)(GRID)
    return " ".join(f"({g:.1f},{v:.4f})" for g, v in zip(GRID, d)).replace("(-0.0,", "(0.0,")


def main():
    rng = np.random.default_rng(SEED)
    time = np.arange(1, T + 1, dtype=float)
    m_const = residual_maker(np.ones((T, 1)))
    m_trend = residual_maker(np.column_stack([np.ones(T), time]))
    res = {key: [] for key in ("df1", "df2", "df3", "kpss_mu", "kpss_tau", "sp")}
    for _ in range(N // CHUNK):
        e = rng.standard_normal((CHUNK, T))
        y = np.column_stack([np.zeros(CHUNK), np.cumsum(e, axis=1)])
        res["df1"].append(dickey_fuller(y, None))
        res["df2"].append(dickey_fuller(y, m_const))
        res["df3"].append(dickey_fuller(y, m_trend))
        res["sp"].append(schmidt_phillips(y[:, 1:]))
        u = rng.standard_normal((CHUNK, T))
        res["kpss_mu"].append(kpss(u, m_const))
        res["kpss_tau"].append(kpss(u, m_trend))
    cat = lambda key, i: np.concatenate([r[i] for r in res[key]])
    for key, label in (("df1", "sans constante"), ("df2", "constante"),
                       ("df3", "tendance")):
        quantiles(f"DF {label} : T(phi-1)", cat(key, 0))
        quantiles(f"DF {label} : t", cat(key, 1))
    quantiles("SP : rho_tilde", cat("sp", 0))
    quantiles("SP : tau_tilde", cat("sp", 1))
    upper_quantiles("KPSS niveau", np.concatenate(res["kpss_mu"]))
    upper_quantiles("KPSS tendance", np.concatenate(res["kpss_tau"]))
    print("P(T(phi-1) < 0), sans constante :", f"{np.mean(cat('df1', 0) < 0):.3f}")
    rng_eg = np.random.default_rng([SEED, 1])
    eg = []
    for _ in range(N // CHUNK):
        x = np.cumsum(rng_eg.standard_normal((CHUNK, T)), axis=1)
        y = np.cumsum(rng_eg.standard_normal((CHUNK, T)), axis=1)
        eg.append(engle_granger(x, y))
    quantiles("Engle-Granger : t", np.concatenate(eg))
    print("densite-df1:", density(cat("df1", 1)))
    print("densite-df2:", density(cat("df2", 1)))


if __name__ == "__main__":
    main()
