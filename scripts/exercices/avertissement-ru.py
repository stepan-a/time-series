"""Estimation d'un AR(1) sur une marche aléatoire : un avertissement.

Ce script accompagne l'exercice « Un avertissement » (label
ex:avertissement-ru) du chapitre III de td/fiche-exercices.tex, et sa
correction. Il reprend, avec T = 200, l'expérience du transparent « Le test
de Student échoue en phi = 1 » du chapitre 3 (voir aussi
scripts/chapitre-3-racine-unitaire.py, où T = 100).

On simule N = 10 000 marches aléatoires
    X_t = X_{t-1} + e_t,  e_t ~ N(0, 1),  X_0 = 0,  t = 1, ..., T = 200,
et, pour chacune, on estime par les MCO le modèle
    X_t = c + phi X_{t-1} + e_t       (t = 1, ..., T),
puis la statistique de Student t = (phi_hat - 1) / se(phi_hat), où se est
l'écart type usuel des MCO (variance résiduelle divisée par T - 2).

Le script affiche :
* la moyenne, la médiane et quelques quantiles de phi_hat et de
  T (phi_hat - 1) ;
* la moyenne et les quantiles à 1 %, 5 % et 10 % de t ;
* la proportion de rejets de H0 : phi = 1 contre phi < 1 au seuil nominal
  de 5 % avec la valeur critique -1,645 de la loi normale.
Il écrit les histogrammes de phi_hat et de t (avec la densité de la loi
N(0, 1) en superposition) dans /tmp/avertissement-ru.png, ou dans le
fichier passé en argument.

Usage : python3 scripts/exercices/avertissement-ru.py [figure.png]
Dépendances : numpy, scipy, matplotlib.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

SEED = 20261223
N = 10_000      # nombre de réplications
T = 200         # nombre d'observations utilisées dans la régression
FIGURE = "/tmp/avertissement-ru.png"


def simulate(rng):
    """Renvoie (phi_hat, t) pour N marches aléatoires de longueur T."""
    x = np.zeros((N, T + 1))
    x[:, 1:] = np.cumsum(rng.standard_normal((N, T)), axis=1)
    y, z = x[:, 1:], x[:, :-1]
    yc = y - y.mean(axis=1, keepdims=True)
    zc = z - z.mean(axis=1, keepdims=True)
    szz = (zc * zc).sum(axis=1)
    phi_hat = (yc * zc).sum(axis=1) / szz
    resid = yc - phi_hat[:, None] * zc          # résidus de la régression
    s2 = (resid * resid).sum(axis=1) / (T - 2)
    t_stat = (phi_hat - 1) / np.sqrt(s2 / szz)
    return phi_hat, t_stat


def main():
    rng = np.random.default_rng(SEED)
    phi_hat, t_stat = simulate(rng)
    probs = (0.01, 0.05, 0.10, 0.50)
    print(f"N = {N} réplications, T = {T}\n")
    print(f"phi_hat : moyenne {phi_hat.mean():.4f}, quantiles "
          + ", ".join(f"{100*p:.0f} % : {np.quantile(phi_hat, p):.4f}" for p in probs))
    z = T * (phi_hat - 1)
    print(f"T(phi_hat - 1) : moyenne {z.mean():.2f}, quantiles "
          + ", ".join(f"{100*p:.0f} % : {np.quantile(z, p):.2f}" for p in probs))
    print(f"t : moyenne {t_stat.mean():.3f}, écart type {t_stat.std(ddof=1):.3f}, quantiles "
          + ", ".join(f"{100*p:.0f} % : {np.quantile(t_stat, p):.3f}" for p in probs))
    crit = norm.ppf(0.05)
    print(f"\nvaleur critique de la loi normale : {crit:.3f}")
    print(f"proportion de rejets de H0 (t < {crit:.3f}) : {np.mean(t_stat < crit):.4f}")
    print(f"proportion de phi_hat < 1 : {np.mean(phi_hat < 1):.4f}")
    print(f"proportion de t < 0 : {np.mean(t_stat < 0):.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(phi_hat, bins=80, density=True, color="tab:blue", alpha=0.7)
    ax[0].axvline(1, color="k", lw=1)
    ax[0].set_title(r"$\hat\phi$ (marche aléatoire, $T=200$)")
    ax[1].hist(t_stat, bins=80, density=True, color="tab:blue", alpha=0.7,
               label="simulée")
    g = np.linspace(-5, 4, 400)
    ax[1].plot(g, norm.pdf(g), "r--", label=r"$\mathcal{N}(0,1)$")
    ax[1].axvline(np.quantile(t_stat, 0.05), color="tab:blue", lw=1)
    ax[1].axvline(crit, color="r", lw=1)
    ax[1].set_title(r"$(\hat\phi-1)/\widehat{\mathrm{se}}(\hat\phi)$")
    ax[1].legend()
    fig.tight_layout()
    out = sys.argv[1] if len(sys.argv) > 1 else FIGURE
    fig.savefig(out, dpi=120)
    print(f"\nhistogrammes écrits dans {out}")


if __name__ == "__main__":
    main()
