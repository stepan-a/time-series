"""Corrélogramme d'un bruit blanc gaussien et bandes de confiance.

Ce script accompagne l'exercice « acf-bb » (chapitre I) de la fiche
td/fiche-exercices.tex et sa correction.

Question 1. On simule T = 200 réalisations d'un bruit blanc gaussien
N(0, 1) et l'on calcule les autocorrélations empiriques rho_hat(h),
h = 1, ..., 20, avec l'estimateur du cours (chapitre 3) :

    gamma_hat(h) = (1/T) sum_{t=h+1}^{T} (y_t - ybar)(y_{t-h} - ybar),
    rho_hat(h)   = gamma_hat(h) / gamma_hat(0).

Le script affiche les vingt autocorrélations, la demi-largeur des bandes
1,96 / sqrt(T) et les retards dont l'autocorrélation sort des bandes. Il
trace le corrélogramme avec les bandes.

Question 2. On répète l'expérience N = 1 000 fois (avec le même
générateur, à la suite de la première simulation) et l'on affiche :

* la proportion des 20 000 autocorrélations qui sortent des bandes, et
  cette proportion retard par retard (minimum et maximum sur h) ;
* la proportion des expériences où au moins une des vingt autocorrélations
  sort des bandes, à comparer à 1 - 0,95^20 ;
* la distribution du nombre d'autocorrélations hors des bandes par
  expérience, à comparer à la loi binomiale B(20 ; 0,05) ;
* la moyenne et la variance empiriques de rho_hat(1), à comparer aux
  approximations -1/T et (T - 1)/(T (T + 2)).

Usage : python3 acf-bb.py [figure.pdf]
Par défaut, la figure est écrite dans /tmp/acf-bb.pdf (rien n'est écrit
dans le dépôt).
Dépendances : numpy, scipy, matplotlib.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SEED = 20261222      # graine du générateur
T = 200              # nombre d'observations
H = 20               # nombre d'autocorrélations
N = 1_000            # nombre de répétitions de l'expérience
Z = 1.96             # quantile à 97,5 % de la loi normale (arrondi)


def autocorrelations(y, nlags):
    """Autocorrélations empiriques rho_hat(1), ..., rho_hat(nlags).

    L'estimateur divise par T (et non par T - h) et centre la série par sa
    moyenne empirique, comme dans le cours.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    u = y - y.mean()
    gamma0 = np.dot(u, u) / n
    return np.array([np.dot(u[h:], u[:-h]) / n for h in range(1, nlags + 1)]) / gamma0


def main():
    figure = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/acf-bb.pdf")
    rng = np.random.default_rng(SEED)
    bande = Z / np.sqrt(T)

    # Question 1 : une seule simulation.
    y = rng.standard_normal(T)
    rho = autocorrelations(y, H)
    print("Question 1")
    print(f"  T = {T}, bandes : +/- 1,96/sqrt(T) = +/- {bande:.4f}")
    for h, r in enumerate(rho, start=1):
        marque = "  <- hors des bandes" if abs(r) > bande else ""
        print(f"  rho_hat({h:2d}) = {r:+.4f}{marque}")
    hors = [h for h in range(1, H + 1) if abs(rho[h - 1]) > bande]
    print(f"  retards hors des bandes : {hors if hors else 'aucun'}")
    print(f"  plus grande valeur absolue : {np.abs(rho).max():.4f} "
          f"(retard {np.abs(rho).argmax() + 1})")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.vlines(np.arange(1, H + 1), 0, rho, color="tab:blue")
    ax.plot(np.arange(1, H + 1), rho, "o", color="tab:blue", markersize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(bande, color="gray", linestyle="--")
    ax.axhline(-bande, color="gray", linestyle="--")
    ax.set_xlabel("retard $h$")
    ax.set_ylabel(r"$\hat\rho(h)$")
    ax.set_xticks(range(1, H + 1))
    ax.set_title(f"Bruit blanc gaussien, T = {T}")
    fig.tight_layout()
    fig.savefig(figure)
    print(f"  figure écrite dans {figure}")

    # Question 2 : N répétitions.
    rhos = np.array([autocorrelations(rng.standard_normal(T), H) for _ in range(N)])
    dehors = np.abs(rhos) > bande
    par_retard = dehors.mean(axis=0)
    nombre = dehors.sum(axis=1)
    print()
    print(f"Question 2 ({N} répétitions)")
    print(f"  proportion des rho_hat(h) hors des bandes : {dehors.mean():.4f}")
    print(f"  par retard : de {par_retard.min():.3f} (h = {par_retard.argmin() + 1}) "
          f"à {par_retard.max():.3f} (h = {par_retard.argmax() + 1})")
    print(f"  au moins une hors des bandes : {(nombre > 0).mean():.3f} "
          f"(1 - 0,95^20 = {1 - 0.95**H:.3f})")
    print(f"  nombre moyen hors des bandes par expérience : {nombre.mean():.3f}")
    binom = stats.binom(H, 0.05)
    print("  distribution du nombre hors des bandes (simulation / B(20 ; 0,05)) :")
    for k in range(4):
        print(f"    {k}   : {(nombre == k).mean():.3f} / {binom.pmf(k):.3f}")
    print(f"    >=4 : {(nombre >= 4).mean():.3f} / {binom.sf(3):.3f}")
    print(f"  moyenne de rho_hat(1) : {rhos[:, 0].mean():+.4f} (-1/T = {-1 / T:+.4f})")
    print(f"  variance de rho_hat(1) x T : {T * rhos[:, 0].var():.3f} "
          f"((T-1)/(T+2) = {(T - 1) / (T + 2):.3f})")


if __name__ == "__main__":
    main()
