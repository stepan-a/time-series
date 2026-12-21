"""Données des figures de la section « Prévision » du chapitre 2.

Ce script produit les coordonnées pgfplots de deux transparents de
cours/chapitre-2.tex :

* « Exemple : prévision d'un AR(2) à racines complexes » :
  Y_t = 1,2 Y_{t-1} - 0,7 Y_{t-2} + e_t, e_t ~ N(0, 1), T = 30 observations,
  prévisions et intervalles de prévision à 95 % sur H = 16 périodes ;
* « Marche aléatoire : illustration » :
  Y_t = Y_{t-1} + e_t, e_t ~ N(0, 1), T = 30 observations, même horizon.

Les prévisions sont calculées comme dans le cours :

* AR(2) : récurrence Y_{T+h|T} = phi1 Y_{T+h-1|T} + phi2 Y_{T+h-2|T}, et
  variance de l'erreur de prévision sigma^2 (psi_0^2 + ... + psi_{h-1}^2),
  où les psi_j sont les coefficients de la représentation MA(infini) ;
* marche aléatoire : prévision plate Y_{T+h|T} = Y_T et variance h sigma^2.

Chaque ligne affichée commence par le nom de la courbe ; le reste est à copier
tel quel après « coordinates » dans l'\\addplot correspondant :

* obs : observations (trait bleu) ;
* fc : prévisions (trait rouge tireté) ;
* up, lo : bornes de l'intervalle à 95 % (tiretés fins) ;
* band : contour de la zone colorée (up, puis lo parcouru à l'envers) ;
* rw-... : mêmes courbes pour la marche aléatoire.

La graine de l'AR(2) (158) a été choisie parmi les 500 premières pour que la
dernière observation soit positive, élevée et en hausse : la prévision part
alors loin de la moyenne et ses oscillations amorties sont bien visibles
(critère : parmi les graines dont la dernière observation est positive et en
hausse de plus de 0,5, celle dont la dernière observation est la plus grande).

Usage : python3 chapitre-2-prevision.py
Dépendances : numpy.
"""

import numpy as np

T = 30          # nombre d'observations affichées
H = 16          # horizon de prévision
BURN = 200      # observations écartées pour oublier la condition initiale
Z = 1.96        # quantile de la loi normale pour un intervalle à 95 %

PHI1, PHI2 = 1.2, -0.7
SEED_AR2 = 158
SEED_RW = 3
RW_LEVEL = 2    # décalage vertical de la marche aléatoire, pour la lisibilité


def fmt(points):
    """Formate une suite de couples (x, y) en coordonnées pgfplots."""
    return " ".join(f"({x},{y:.2f})" for x, y in points)


def simulate_ar2(seed):
    """Simule T observations de l'AR(2) après une période de chauffe."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T + BURN)
    y = np.zeros(T + BURN)
    for t in range(2, T + BURN):
        y[t] = PHI1 * y[t - 1] + PHI2 * y[t - 2] + e[t]
    return y[BURN:]


def forecast_ar2(y):
    """Prévisions et variances des erreurs de prévision aux horizons 1..H.

    Les prévisions suivent la récurrence de l'AR(2) à partir des deux
    dernières observations ; les variances (sigma^2 = 1) cumulent les carrés
    des coefficients psi_j de la représentation MA(infini), qui vérifient la
    même récurrence avec psi_0 = 1 et psi_1 = phi1.
    """
    f = list(y[-2:])
    for _ in range(H):
        f.append(PHI1 * f[-1] + PHI2 * f[-2])
    f = f[2:]
    psi = [1.0, PHI1]
    for _ in range(2, H):
        psi.append(PHI1 * psi[-1] + PHI2 * psi[-2])
    v = np.cumsum(np.array(psi) ** 2)
    return np.array(f), v


def gamma0_ar2():
    """Variance stationnaire de l'AR(2) (sigma^2 = 1)."""
    return (1 - PHI2) / ((1 + PHI2) * ((1 - PHI2) ** 2 - PHI1 ** 2))


def main():
    # AR(2) à racines complexes
    r = np.sqrt(-PHI2)
    omega = np.arccos(PHI1 / (2 * r))
    print(f"% AR(2) : module des racines inverses {r:.3f}, "
          f"pulsation {omega:.3f}, période {2 * np.pi / omega:.2f}")
    print(f"% limite de l'intervalle : {Z} sqrt(gamma(0)) = "
          f"{Z * np.sqrt(gamma0_ar2()):.2f}")
    y = simulate_ar2(SEED_AR2)
    f, v = forecast_ar2(y)
    start = [(T, y[-1])]
    horizons = range(T + 1, T + H + 1)
    up = start + [(x, f[h] + Z * np.sqrt(v[h])) for h, x in enumerate(horizons)]
    lo = start + [(x, f[h] - Z * np.sqrt(v[h])) for h, x in enumerate(horizons)]
    print("obs:", fmt(zip(range(1, T + 1), y)))
    print("fc:", fmt(start + list(zip(horizons, f))))
    print("up:", fmt(up))
    print("lo:", fmt(lo))
    print("band:", fmt(up + lo[::-1]))

    # Marche aléatoire
    rng = np.random.default_rng(SEED_RW)
    x = np.cumsum(rng.standard_normal(T)) + RW_LEVEL
    yT = round(x[-1], 2)
    rw_up = [(T + h, yT + Z * np.sqrt(h)) for h in range(H + 1)]
    rw_lo = [(T + h, yT - Z * np.sqrt(h)) for h in range(H + 1)]
    print("rw-obs:", fmt(zip(range(1, T + 1), x)))
    print("rw-fc:", fmt([(T, yT), (T + H, yT)]))
    print("rw-up:", fmt(rw_up))
    print("rw-lo:", fmt(rw_lo))
    print("rw-band:", fmt(rw_up + rw_lo[::-1]))


if __name__ == "__main__":
    main()
