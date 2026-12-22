"""Distribution du R^2 d'une régression fallacieuse.

Ce script accompagne l'exercice « La distribution du R^2 d'une régression
fallacieuse » (label ex:r2-fallacieux) du chapitre V de
td/fiche-exercices.tex. On régresse Y_t sur une constante et X_t par les MCO
et l'on étudie la loi du coefficient de détermination R^2, qui est le carré
du coefficient de corrélation empirique entre X et Y (question 1).

Le script produit :

1. Question 6 : N = 10 000 réalisations du R^2 quand X et Y sont deux marches
   aléatoires gaussiennes indépendantes (X_0 = Y_0 = 0, innovations N(0, 1)),
   pour T = 100 et T = 1 000. Il affiche la moyenne, la médiane, les quantiles
   à 90 % et 95 % et la fréquence de {R^2 > 0,5}.

2. La loi limite zeta, simulée directement : deux browniens indépendants sont
   discrétisés sur une grille de pas 1/n, n = 10 000, et les intégrales sont
   remplacées par des sommes de Riemann. Avec des accroissements gaussiens,
   cette discrétisation coïncide avec le R^2 de deux marches aléatoires de
   longueur n (c'est le TCL fonctionnel lu à l'envers).

3. Question 5 (contrôle) : X et Y sont deux bruits blancs gaussiens
   indépendants ; le script compare les quantiles de T R^2 à ceux de la loi
   du chi^2(1).

4. Question 7 : X et Y sont deux AR(1) stationnaires indépendants de
   paramètre phi = 0,95 (valeur initiale tirée dans la loi stationnaire),
   pour T = 100, 1 000 et 10 000 (N = 10 000). Le script affiche les mêmes
   statistiques, ainsi que T fois la moyenne du R^2, à comparer à
   (1 + phi^2) / (1 - phi^2) = 19,5 (formule de Bartlett).

5. Les densités empiriques (histogrammes à 20 classes de largeur 0,05 sur
   [0, 1]) du R^2 pour T = 100, T = 1 000 et de zeta, recopiées dans la
   figure pgfplots des éléments de correction.

Une figure matplotlib (les histogrammes de la question 6 et de zeta) est
affichée à l'écran, ou écrite dans le fichier donné par l'option --figure.

Usage :
    python3 r2-fallacieux.py
    python3 r2-fallacieux.py --figure /tmp/r2-fallacieux.png
Dépendances : numpy, scipy, matplotlib. Durée : environ une minute.
"""

import argparse

import numpy as np
from scipy import signal, stats

N = 10_000          # nombre de réplications
LOT = 500           # réplications simulées à la fois (mémoire)
CLASSES = np.linspace(0.0, 1.0, 21)


def r2_lot(x, y):
    """R^2 de la régression de y sur une constante et x, ligne par ligne.

    x et y sont des tableaux (réplications, T). Le R^2 est le carré de la
    corrélation empirique : S_XY^2 / (S_XX S_YY).
    """
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    sxy = (xc * yc).sum(axis=1)
    return sxy**2 / ((xc**2).sum(axis=1) * (yc**2).sum(axis=1))


def simule(rng, T, generateur):
    """N réalisations du R^2 pour des séries de longueur T.

    generateur(rng, taille) renvoie un tableau (taille, T) de trajectoires.
    """
    r2 = np.empty(N)
    for debut in range(0, N, LOT):
        taille = min(LOT, N - debut)
        x = generateur(rng, (taille, T))
        y = generateur(rng, (taille, T))
        r2[debut:debut + taille] = r2_lot(x, y)
    return r2


def marche(rng, forme):
    """Marches aléatoires X_t = X_{t-1} + u_t, X_0 = 0, u_t ~ N(0, 1)."""
    return np.cumsum(rng.standard_normal(forme), axis=1)


def bruit(rng, forme):
    """Bruits blancs gaussiens N(0, 1)."""
    return rng.standard_normal(forme)


def ar1(phi):
    """Générateur d'AR(1) stationnaires X_t = phi X_{t-1} + e_t."""
    def generateur(rng, forme):
        taille, T = forme
        e = rng.standard_normal(forme)
        x0 = rng.standard_normal(taille) / np.sqrt(1.0 - phi**2)
        # Condition initiale du filtre : X_1 = phi X_0 + e_1.
        return signal.lfilter([1.0], [1.0, -phi], e, axis=1,
                              zi=(phi * x0)[:, None])[0]
    return generateur


def brownien(n):
    """Browniens discrétisés : W(k/n), k = 1, ..., n (accroissements N(0, 1/n))."""
    def generateur(rng, forme):
        return np.cumsum(rng.standard_normal(forme), axis=1) / np.sqrt(n)
    return generateur


def resume(nom, r2):
    """Affiche moyenne, médiane, quantiles à 90 % et 95 % et P(R^2 > 0,5)."""
    q90, q95 = np.quantile(r2, [0.90, 0.95])
    print(f"{nom:<24} {r2.mean():8.3f} {np.median(r2):8.3f} {q90:8.3f}"
          f" {q95:8.3f} {(r2 > 0.5).mean():9.3f}")


def entete():
    print(f"{'':<24} {'moyenne':>8} {'médiane':>8} {'q90':>8} {'q95':>8}"
          f" {'P(>0,5)':>9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", help="fichier où écrire la figure")
    args = parser.parse_args()

    rng = np.random.default_rng(20_261_222)

    # 1 et 2. Marches aléatoires indépendantes, puis loi limite zeta.
    print("Question 6 : deux marches aléatoires indépendantes"
          f" (N = {N} réplications)")
    entete()
    r2 = {}
    for T in (100, 1_000):
        r2[T] = simule(rng, T, marche)
        resume(f"T = {T}", r2[T])
    n = 10_000
    zeta = simule(rng, n, brownien(n))
    resume(f"zeta (grille n = {n})", zeta)

    # 3. Bruits blancs indépendants : T R^2 et chi^2(1).
    print("\nQuestion 5 : deux bruits blancs indépendants, quantiles de T R^2")
    print(f"{'':<24} {'moyenne':>8} {'médiane':>8} {'q90':>8} {'q95':>8}")
    for T in (100, 1_000):
        tr2 = T * simule(rng, T, bruit)
        q50, q90, q95 = np.quantile(tr2, [0.5, 0.9, 0.95])
        print(f"{'T = ' + str(T):<24} {tr2.mean():8.3f} {q50:8.3f}"
              f" {q90:8.3f} {q95:8.3f}")
    q50, q90, q95 = stats.chi2.ppf([0.5, 0.9, 0.95], 1)
    print(f"{'chi2(1)':<24} {1.0:8.3f} {q50:8.3f} {q90:8.3f} {q95:8.3f}")

    # 4. AR(1) stationnaires indépendants, phi = 0,95.
    phi = 0.95
    bartlett = (1 + phi**2) / (1 - phi**2)
    print(f"\nQuestion 7 : deux AR(1) indépendants, phi = {phi}"
          f" ((1 + phi^2)/(1 - phi^2) = {bartlett:.2f})")
    print(f"{'':<24} {'moyenne':>8} {'médiane':>8} {'q90':>8} {'q95':>8}"
          f" {'P(>0,5)':>9} {'T x moy.':>9}")
    for T in (100, 1_000, 10_000):
        r2ar = simule(rng, T, ar1(phi))
        q90, q95 = np.quantile(r2ar, [0.90, 0.95])
        print(f"{'T = ' + str(T):<24} {r2ar.mean():8.4f} {np.median(r2ar):8.4f}"
              f" {q90:8.4f} {q95:8.4f} {(r2ar > 0.5).mean():9.4f}"
              f" {T * r2ar.mean():9.2f}")

    # 5. Densités des histogrammes (classes de largeur 0,05).
    print("\nDensités par classe [a, a + 0,05[ (pour pgfplots)")
    print(f"{'a':>5} {'T = 100':>8} {'T = 1000':>9} {'zeta':>8}")
    dens = {nom: np.histogram(x, bins=CLASSES, density=True)[0]
            for nom, x in (("100", r2[100]), ("1000", r2[1_000]),
                           ("zeta", zeta))}
    for i, a in enumerate(CLASSES[:-1]):
        print(f"{a:5.2f} {dens['100'][i]:8.3f} {dens['1000'][i]:9.3f}"
              f" {dens['zeta'][i]:8.3f}")

    import matplotlib
    if args.figure:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(r2[100], bins=CLASSES, density=True, histtype="step",
            linewidth=1.5, label="$T = 100$")
    ax.hist(r2[1_000], bins=CLASSES, density=True, histtype="step",
            linewidth=1.5, label="$T = 1000$")
    ax.hist(zeta, bins=CLASSES, density=True, histtype="step",
            linestyle="--", color="black", label=r"$\zeta$")
    ax.set_xlabel("$R^2$")
    ax.set_ylabel("densité")
    ax.set_title("Régression fallacieuse : distribution du $R^2$")
    ax.legend()
    fig.tight_layout()
    if args.figure:
        fig.savefig(args.figure, dpi=150)
        print(f"\nFigure écrite dans {args.figure}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
