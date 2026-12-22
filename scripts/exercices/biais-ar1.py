"""Biais de l'estimateur des MCO dans un AR(1) stationnaire.

Ce script accompagne l'exercice « Le biais de l'estimateur de l'AR(1) »
(label ex:biais-ar1) du chapitre III de td/fiche-exercices.tex, et sa
correction.

Pour phi dans {0 ; 0,5 ; 0,9} et T dans {25, 50, 100, 200}, on simule
N = 10 000 trajectoires de l'AR(1) gaussien stationnaire
    X_t = phi X_{t-1} + e_t,  e_t ~ N(0, 1),
en tirant X_1 dans la loi stationnaire N(0, 1/(1 - phi^2)), de sorte que les
T observations X_1, ..., X_T sont celles du processus stationnaire. Pour
chaque trajectoire, on estime phi par les MCO dans la régression de X_t sur
une constante et X_{t-1} (t = 2, ..., T), c'est-à-dire par maximum de
vraisemblance conditionnelle.

Le script affiche, pour chaque couple (phi, T) :
* le biais moyen simulé, moyenne de phi_hat - phi sur les N trajectoires,
  et son erreur type de Monte-Carlo (écart type de phi_hat divisé par
  racine de N) ;
* l'approximation -(1 + 3 phi)/T (Kendall, 1954 ; Marriott et Pope, 1954) ;
* l'écart type simulé de phi_hat et le rapport biais/écart type, qui mesure
  l'importance du biais relativement à l'incertitude d'échantillonnage.

Usage : python3 scripts/exercices/biais-ar1.py
Dépendances : numpy.
"""

import numpy as np

SEED = 20261222
N = 10_000                  # nombre de trajectoires simulées
PHIS = (0.0, 0.5, 0.9)      # valeurs du paramètre autorégressif
TS = (25, 50, 100, 200)     # tailles d'échantillon


def simulate_ar1(rng, phi, T):
    """Renvoie un tableau (N, T) de trajectoires stationnaires de l'AR(1)."""
    x = np.empty((N, T))
    x[:, 0] = rng.standard_normal(N) / np.sqrt(1 - phi**2)
    e = rng.standard_normal((N, T))
    for t in range(1, T):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def ols_slope(x):
    """Pente des MCO de X_t sur (1, X_{t-1}), pour chaque ligne de x."""
    y, z = x[:, 1:], x[:, :-1]
    yc = y - y.mean(axis=1, keepdims=True)
    zc = z - z.mean(axis=1, keepdims=True)
    return (yc * zc).sum(axis=1) / (zc * zc).sum(axis=1)


def main():
    rng = np.random.default_rng(SEED)
    print(f"N = {N} trajectoires par couple (phi, T)\n")
    print(f"{'phi':>4} {'T':>4} {'biais simulé':>13} {'(e.t. MC)':>10}"
          f" {'-(1+3phi)/T':>12} {'é.t. phi_hat':>13} {'biais/é.t.':>11}")
    for phi in PHIS:
        for T in TS:
            phi_hat = ols_slope(simulate_ar1(rng, phi, T))
            bias = phi_hat.mean() - phi
            sd = phi_hat.std(ddof=1)
            approx = -(1 + 3 * phi) / T
            print(f"{phi:4.1f} {T:4d} {bias:13.4f} {sd / np.sqrt(N):10.4f}"
                  f" {approx:12.4f} {sd:13.4f} {bias / sd:11.2f}")
        print()


if __name__ == "__main__":
    main()
