"""Figure et chiffres du transparent « Le test de Student échoue en phi = 1 ».

Ce script produit les données du second transparent de la section « Racine
unitaire : un avertissement » de cours/chapitre-3.tex.

Sous l'hypothèse nulle d'une racine unitaire, on simule N = 20 000 marches
aléatoires
    Y_t = Y_{t-1} + e_t,  e_t ~ N(0, 1),  Y_0 = 0,  t = 1, ..., T = 100,
et, pour chacune, on estime par moindres carrés (c'est-à-dire par maximum de
vraisemblance conditionnelle) le modèle AR(1) avec constante
    Y_t = c + phi Y_{t-1} + e_t.
On calcule la statistique de Student t = (phi_hat - 1) / sigma_hat(phi_hat)
du test de H0 : phi = 1 contre H1 : phi < 1.

Le script affiche :
* la moyenne et les quantiles de t (le quantile à 5 % remplace la valeur
  critique -1,645 de la loi normale) ;
* la fréquence de rejet de H0 quand on utilise à tort la valeur critique
  -1,645 ;
* la moyenne de phi_hat et de T (phi_hat - 1), qui illustrent le biais vers
  le bas de l'estimateur et sa convergence à la vitesse T ;
* les coordonnées pgfplots de la densité de t, estimée par noyau gaussien
  sur une grille de pas 0,1 entre -4,5 et 2, à copier après « coordinates »
  dans l'\\addplot de la courbe « simulée ».

Usage : python3 chapitre-3-racine-unitaire.py
Dépendances : numpy, scipy.
"""

import numpy as np
from scipy.stats import gaussian_kde

SEED = 20261221
N = 20000       # nombre de simulations
T = 100         # taille de l'échantillon
GRID = np.arange(-5, 3.01, 0.1)
XMIN, XMAX = -4.5, 2.0   # partie de la grille affichée sur la figure


def student_statistics(rng):
    """Simule N marches aléatoires et renvoie (phi_hat, t) pour chacune."""
    phi_hat = np.empty(N)
    t_stat = np.empty(N)
    for i in range(N):
        y = np.cumsum(rng.standard_normal(T + 1))
        y_t, y_lag = y[1:], y[:-1]
        x = np.column_stack([np.ones(T), y_lag])
        beta = np.linalg.lstsq(x, y_t, rcond=None)[0]
        u = y_t - x @ beta
        s2 = u @ u / (T - 2)
        var_beta = s2 * np.linalg.inv(x.T @ x)
        phi_hat[i] = beta[1]
        t_stat[i] = (beta[1] - 1) / np.sqrt(var_beta[1, 1])
    return phi_hat, t_stat


def main():
    rng = np.random.default_rng(SEED)
    phi_hat, t_stat = student_statistics(rng)
    print(f"moyenne de t : {t_stat.mean():.2f}")
    for q in (0.01, 0.05):
        print(f"quantile à {q:.0%} de t : {np.quantile(t_stat, q):.2f}")
    print(f"rejet de H0 avec la valeur critique -1,645 : "
          f"{(t_stat < -1.645).mean():.1%}")
    print(f"moyenne de phi_hat : {phi_hat.mean():.3f}")
    print(f"moyenne de T (phi_hat - 1) : {(T * (phi_hat - 1)).mean():.2f}")
    density = gaussian_kde(t_stat)(GRID)
    points = [(x, d) for x, d in zip(GRID, density) if XMIN - 1e-9 <= x <= XMAX + 1e-9]
    coords = " ".join(f"({x:.1f},{d:.4f})" for x, d in points)
    print("densite:", coords.replace("(-0.0,", "(0.0,"))


if __name__ == "__main__":
    main()
