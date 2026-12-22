"""Figures et tableaux simulés du chapitre 5 (hors valeurs critiques).

Ce script produit les données de sept transparents de
cours/chapitre-5.tex :

1. « Régression fallacieuse » : on régresse Y_t sur une constante et X_t, où
   X et Y sont deux marches aléatoires indépendantes (innovations N(0, 1)),
   et l'on compte la fréquence de rejet de H0 : beta = 0 par le test de
   Student à 5 % (|t| > 1,96), pour plusieurs tailles d'échantillon T
   (N = 5000 tirages par taille). Le script affiche aussi la médiane du R^2.

2. « Du bruit blanc au mouvement brownien » : une même trajectoire du
   processus X_T(r) = T^{-1/2} (e_1 + ... + e_[Tr]) pour T = 10, 100 et
   1000. Les trois trajectoires sont extraites d'un seul mouvement brownien
   simulé sur une grille fine (1000 pas) : X_T(r) est la valeur de ce
   mouvement brownien en [Tr]/T. Les accroissements sur des blocs de
   longueur 1/T sont gaussiens de variance 1/T : chaque X_T a bien la loi de
   la marche aléatoire renormalisée. Coordonnées pour « const plot ».

3. « Puissance du test de Dickey-Fuller » : fréquence de rejet à 5 % du
   test t de Dickey-Fuller avec constante (valeur critique asymptotique
   -2,86) quand Y_t = phi Y_{t-1} + e_t est stationnaire, pour plusieurs
   phi et T (N = 5000 tirages, Y_0 tiré dans la loi stationnaire).

4. « Exemple : ADF et KPSS sur trois séries simulées » : statistiques ADF
   (régression avec constante, nombre de retards choisi par AIC) et KPSS
   (niveau, fenêtre de Newey-West automatique), calculées par statsmodels
   sur une marche aléatoire et deux AR(1), T = 200.

5. « La puissance dépend de T(1 - phi) » : même test, contre des AR(1)
   avec phi = 1 - c / T, pour c = 5, 10, 20 et T = 100, 200, 500, 1000
   (N = 5000 tirages). À c fixé, la puissance varie peu avec T : c'est la
   théorie des alternatives locales. Générateur distinct : les sorties 1 à 4
   ne dépendent pas de cette partie.

6. « Superconvergence de l'estimateur de cointégration » : dispersion
   (écart type sur N = 2000 tirages) de beta_hat dans la régression de Y_t
   sur 1 et X_t, pour plusieurs T, dans deux cas : X_t marche aléatoire et
   Y_t = 0,5 X_t + z_t avec z_t un AR(1) (phi = 0,7) indépendant de X
   (cointégration), et Y_t marche aléatoire indépendante de X_t (régression
   fallacieuse). Le script affiche aussi T fois l'écart type dans le cas
   cointégré, à peu près constant si beta_hat converge à la vitesse T.

7. « Exemple : la méthode d'Engle et Granger » : sur deux couples de séries
   de T = 200 observations, l'un cointégré (Y_t = 2 + 0,5 X_t + z_t, z_t
   AR(1) avec phi = 0,7), l'autre formé de deux marches aléatoires
   indépendantes : beta_hat et R^2 de la régression en niveaux, statistique
   t de Dickey-Fuller sur les résidus (sans constante ni retard), puis
   modèle à correction d'erreur Delta Y_t = c + alpha z_{t-1} + delta
   Delta X_t + e_t estimé par les MCO (coefficients et statistiques t).

Les parties 5 à 7 utilisent chacune leur propre générateur : les sorties
précédentes ne dépendent pas d'elles.

Usage : python3 chapitre-5-illustrations.py
Dépendances : numpy, statsmodels. Durée : environ une minute.
"""

import warnings

import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

N_SPURIOUS = 5000
T_SPURIOUS = (25, 50, 100, 200, 500, 1000)
N_POWER = 5000
PHI_POWER = (0.5, 0.8, 0.9, 0.95, 0.99)
T_POWER = (100, 200, 500)
C_LOCAL = (5, 10, 20)
T_LOCAL = (100, 200, 500, 1000)
DF_CRITICAL = -2.86      # quantile asymptotique à 5 %, cas « constante »
T_EXAMPLE = 200


def spurious(rng):
    """Fréquence de rejet de beta = 0 et médiane du R^2 (régression fallacieuse)."""
    print("Régression fallacieuse : T, rejet à 5 %, médiane du R2")
    for T in T_SPURIOUS:
        x = np.cumsum(rng.standard_normal((N_SPURIOUS, T)), axis=1)
        y = np.cumsum(rng.standard_normal((N_SPURIOUS, T)), axis=1)
        xc = x - x.mean(axis=1, keepdims=True)
        yc = y - y.mean(axis=1, keepdims=True)
        sxx = np.sum(xc ** 2, axis=1)
        beta = np.sum(xc * yc, axis=1) / sxx
        u = yc - beta[:, None] * xc
        s2 = np.sum(u ** 2, axis=1) / (T - 2)
        t = beta / np.sqrt(s2 / sxx)
        r2 = 1 - np.sum(u ** 2, axis=1) / np.sum(yc ** 2, axis=1)
        print(f"  {T:5d}  {np.mean(np.abs(t) > 1.96):.3f}  {np.median(r2):.3f}")


def brownian_paths(rng):
    """Coordonnées de X_T sur [0, 1] pour T = 10, 100, 1000."""
    fine = 1000
    w = np.concatenate([[0.0], np.cumsum(rng.standard_normal(fine)) / np.sqrt(fine)])
    for T in (10, 100, 1000):
        step = fine // T
        pts = [(k / T, w[k * step]) for k in range(T + 1)]
        print(f"X_{T}:", " ".join(f"({r:.3f},{v:.3f})" for r, v in pts))


def df_t_constant(y):
    """Statistique t de Dickey-Fuller avec constante, pour chaque ligne de y."""
    dy = np.diff(y, axis=1)
    lag = y[:, :-1]
    dy = dy - dy.mean(axis=1, keepdims=True)
    lag = lag - lag.mean(axis=1, keepdims=True)
    sll = np.sum(lag ** 2, axis=1)
    rho = np.sum(lag * dy, axis=1) / sll
    u = dy - rho[:, None] * lag
    s2 = np.sum(u ** 2, axis=1) / (dy.shape[1] - 2)
    return rho / np.sqrt(s2 / sll)


def rejection(rng, phi, T):
    """Fréquence de rejet du test DF avec constante contre un AR(1) stationnaire."""
    e = rng.standard_normal((N_POWER, T + 1))
    y = np.empty_like(e)
    y[:, 0] = e[:, 0] / np.sqrt(1 - phi ** 2)
    for t in range(1, T + 1):
        y[:, t] = phi * y[:, t - 1] + e[:, t]
    return np.mean(df_t_constant(y) < DF_CRITICAL)


def power(rng):
    """Fréquence de rejet du test de Dickey-Fuller contre des AR(1) stationnaires."""
    print("Puissance du test DF avec constante (rejet à 5 %) : phi en ligne, T en colonne")
    print("  phi  " + "  ".join(f"T={T}" for T in T_POWER))
    for phi in PHI_POWER:
        row = [rejection(rng, phi, T) for T in T_POWER]
        print(f"  {phi:.2f} " + "  ".join(f"{p:.3f}" for p in row))


def local_power(rng):
    """Puissance contre phi = 1 - c/T : c en ligne, T en colonne."""
    print("Puissance à c = T(1 - phi) fixé : c en ligne, T en colonne")
    print("   c  " + "  ".join(f"T={T}" for T in T_LOCAL))
    for c in C_LOCAL:
        row = [rejection(rng, 1 - c / T, T) for T in T_LOCAL]
        print(f"  {c:2d}  " + "  ".join(f"{p:.3f}" for p in row))


def example(rng):
    """ADF et KPSS sur une marche aléatoire et deux AR(1)."""
    e = rng.standard_normal((3, T_EXAMPLE + 200))
    series = {}
    for name, phi in (("marche aléatoire", 1.0), ("AR(1), phi = 0,5", 0.5),
                      ("AR(1), phi = 0,95", 0.95)):
        i = len(series)
        y = np.zeros(T_EXAMPLE + 200)
        for t in range(1, T_EXAMPLE + 200):
            y[t] = phi * y[t - 1] + e[i, t]
        series[name] = y[200:]
    print("Exemple (T = 200) : ADF t, retards, p-value ; KPSS, fenêtre, p-value")
    for name, y in series.items():
        adf = adfuller(y, regression="c", autolag="AIC")
        k = kpss(y, regression="c", nlags="auto")
        print(f"  {name:20s} ADF = {adf[0]:6.2f} ({adf[2]} retards, p = {adf[1]:.3f})"
              f"   KPSS = {k[0]:.3f} (fenêtre {k[2]}, p = {k[1]:.3f})")


def ols(y, x):
    """MCO de y sur les colonnes de x : coefficients, statistiques t, R^2."""
    b, *_ = np.linalg.lstsq(x, y, rcond=None)
    u = y - x @ b
    s2 = u @ u / (len(y) - x.shape[1])
    se = np.sqrt(s2 * np.diag(np.linalg.inv(x.T @ x)))
    r2 = 1 - u @ u / np.sum((y - y.mean()) ** 2)
    return b, b / se, r2, u


def ar1(rng, phi, shape):
    """AR(1) stationnaires de variance d'innovation 1, en lignes."""
    e = rng.standard_normal(shape)
    z = np.empty(shape)
    z[..., 0] = e[..., 0] / np.sqrt(1 - phi ** 2)
    for t in range(1, shape[-1]):
        z[..., t] = phi * z[..., t - 1] + e[..., t]
    return z


def superconsistency(rng, n=2000):
    """Écart type de beta_hat : cas cointégré et cas fallacieux."""
    print("Superconvergence : T, écart type de beta_hat (cointégré, fallacieux), T x écart type")
    for T in (50, 100, 200, 500, 1000):
        x = np.cumsum(rng.standard_normal((n, T)), axis=1)
        y_coint = 0.5 * x + ar1(rng, 0.7, (n, T))
        y_spur = np.cumsum(rng.standard_normal((n, T)), axis=1)
        xc = x - x.mean(axis=1, keepdims=True)
        sd = []
        for y in (y_coint, y_spur):
            yc = y - y.mean(axis=1, keepdims=True)
            sd.append(np.std(np.sum(xc * yc, axis=1) / np.sum(xc ** 2, axis=1)))
        print(f"  {T:5d}  {sd[0]:.4f}  {sd[1]:.3f}  {T * sd[0]:.2f}")


def engle_granger_example(rng, T=200):
    """Méthode en deux étapes sur un couple cointégré et un couple fallacieux."""
    x = np.cumsum(rng.standard_normal(T))
    pairs = {
        "cointégré": (x, 2 + 0.5 * x + ar1(rng, 0.7, (T,))),
        "fallacieux": (np.cumsum(rng.standard_normal(T)), np.cumsum(rng.standard_normal(T))),
    }
    print("Exemple Engle-Granger (T = 200)")
    for name, (x, y) in pairs.items():
        b, _, r2, z = ols(y, np.column_stack([np.ones(T), x]))
        dz, lag = np.diff(z), z[:-1]
        rho, trho, _, _ = ols(dz, lag[:, None])
        e, te, _, _ = ols(np.diff(y), np.column_stack([np.ones(T - 1), lag, np.diff(x)]))
        print(f"  {name:10s} beta = {b[1]:.3f}, R2 = {r2:.2f}, t DF résidus = {trho[0]:.2f}")
        print(f"  {'':10s} ECM : alpha = {e[1]:.3f} (t = {te[1]:.2f}),"
              f" delta = {e[2]:.3f} (t = {te[2]:.2f})")


def main():
    warnings.filterwarnings("ignore")   # p-values KPSS hors de la table
    rng = np.random.default_rng(2027)
    spurious(rng)
    brownian_paths(np.random.default_rng(7))
    power(rng)
    example(np.random.default_rng(11))
    local_power(np.random.default_rng(12))
    superconsistency(np.random.default_rng(13))
    engle_granger_example(np.random.default_rng(14))


if __name__ == "__main__":
    main()
