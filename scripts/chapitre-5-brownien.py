"""Données des figures sur le mouvement brownien du chapitre 5.

Ce script écrit, dans cours/donnees/, les fichiers lus par pgfplots dans
trois transparents de cours/chapitre-5.tex. Le mouvement brownien est
approché par des marches aléatoires gaussiennes de N = 100 000 pas sur
[0, 1] :
    W(k/N) = (e_1 + ... + e_k) / sqrt(N),  e_k ~ N(0, 1) indépendants.

Fichiers produits :

* chapitre-5-trajectoires.dat (« Quelques trajectoires du mouvement
  brownien ») : cinq trajectoires, colonnes r, w1, ..., w5. Pour alléger
  la figure, on n'écrit qu'un point tous les 50 pas (2001 points par
  trajectoire) ; les valeurs écrites sont exactement celles des marches de
  100 000 pas.

* chapitre-5-zoom.dat (« Autosimilarité ») : la première trajectoire
  regardée sur [0, 1], [0, 1/10] et [0, 1/100]. Chaque zoom est ramené à
  [0, 1] en temps (r -> r / c) et renormalisé en amplitude (W -> W / sqrt(c),
  avec c = 1, 1/10, 1/100), et échantillonné sur 1001 points. Colonnes s,
  z1, z10, z100. Par autosimilarité, les trois courbes ont la même loi.

* chapitre-5-fenetre-1.dat, ..., -6.dat (« Non-dérivabilité : des sécantes
  de plus en plus courtes ») : la première trajectoire sur [r0, r0 + h], avec r0 = 1/2 et h = 10^-1, ...,
  10^-6, environ 1000 points par fenêtre. Colonnes s = (r - r0) / h, dans
  [0, 1], et dw = W(r) - W(r0) : ces coordonnées relatives évitent de
  demander à pgfplots des dates à neuf décimales, au-delà de sa précision.
  Le transparent trace la trajectoire et la sécante qui joint le premier et
  le dernier point de chaque fichier, (0, 0) et (1, W(r0 + h) - W(r0)).

  La marche de N pas a une résolution de 10^-5 : elle ne suffit pas pour
  les fenêtres h = 10^-4, 10^-5, 10^-6. Sur [r0, r0 + 10^-4], on raffine
  donc la trajectoire au pas de 10^-9 : entre deux points consécutifs de la
  grille, on tire un pont brownien de M = 10 000 pas qui relie les deux
  valeurs déjà simulées. C'est la loi exacte du mouvement brownien
  conditionnellement aux points de la grille, qui ne sont pas modifiés. Le
  raffinement utilise un générateur distinct : les autres fichiers ne
  dépendent pas de lui.

Le script affiche aussi les pentes des sécantes, (W(r0 + h) - W(r0)) / h,
pour h = 10^-1, ..., 10^-6, leur produit par sqrt(h) (qui a la loi N(0, 1)
par autosimilarité), et les pentes de la fonction lisse sin(2 pi r) au même
point. Elles sont recopiées dans le tableau du transparent « Non-dérivabilité :
des sécantes de plus en plus courtes » et dans le suivant. Le point r0 = 1/2 n'a
pas été choisi : c'est le milieu de l'intervalle.

La graine (23) a été choisie pour que les cinq trajectoires finissent des
deux côtés de 0, sans valeur extrême : la figure montre la dispersion
typique du mouvement brownien plutôt qu'une dérive apparente.

Usage : python3 chapitre-5-brownien.py
Dépendances : numpy.
"""

from pathlib import Path

import numpy as np

SEED = 23            # trajectoires qui finissent des deux côtés de 0
N = 100_000          # nombre de pas de chaque marche aléatoire
N_PATHS = 5          # nombre de trajectoires
STRIDE = 50          # un point écrit tous les STRIDE pas (trajectoires)
ZOOM_POINTS = 1000   # nombre d'intervalles de chaque zoom
OUT = Path(__file__).resolve().parent.parent / "cours" / "donnees"


def brownian_paths(rng):
    """Tableau (N_PATHS, N + 1) des marches renormalisées, W(0) = 0."""
    steps = rng.standard_normal((N_PATHS, N)) / np.sqrt(N)
    return np.concatenate([np.zeros((N_PATHS, 1)), np.cumsum(steps, axis=1)], axis=1)


def write(name, header, columns):
    """Écrit des colonnes de même longueur dans OUT/name, avec un en-tête."""
    rows = np.column_stack(columns)
    with open(OUT / name, "w") as f:
        f.write(" ".join(header) + "\n")
        for row in rows:
            f.write(" ".join(f"{v:.6g}" for v in row) + "\n")


def trajectories(w):
    idx = np.arange(0, N + 1, STRIDE)
    write("chapitre-5-trajectoires.dat",
          ["r"] + [f"w{i + 1}" for i in range(N_PATHS)],
          [idx / N] + [w[i, idx] for i in range(N_PATHS)])


def zooms(w):
    s = np.arange(ZOOM_POINTS + 1) / ZOOM_POINTS
    cols = [s]
    for c in (1, 10, 100):              # on regarde [0, 1/c]
        idx = np.round(s * N / c).astype(int)
        cols.append(w[0, idx] * np.sqrt(c))
    write("chapitre-5-zoom.dat", ["s", "z1", "z10", "z100"], cols)


def refine(path, k0, k_end, m, rng):
    """Raffine path[k0:k_end + 1] au pas 1/(N m) par des ponts browniens.

    Renvoie un tableau de (k_end - k0) m + 1 valeurs ; les valeurs d'indice
    multiple de m sont celles de path.
    """
    dt = 1 / (N * m)
    pieces = [path[k0:k0 + 1]]
    for k in range(k0, k_end):
        walk = np.concatenate([[0.0], np.cumsum(rng.standard_normal(m) * np.sqrt(dt))])
        frac = np.arange(m + 1) / m
        bridge = walk - frac * walk[-1]             # pont : nul aux deux bouts
        pieces.append((path[k] + frac * (path[k + 1] - path[k]) + bridge)[1:])
    return np.concatenate(pieces)


def secants(w, r0=0.5):
    k0 = round(r0 * N)
    hs = [10.0 ** -j for j in range(1, 7)]
    # Fenêtres h = 10^-1, 10^-2, 10^-3 : la marche de N pas.
    for i, (k, stride) in enumerate(((N // 10, 10), (N // 100, 1), (N // 1000, 1))):
        idx = np.arange(k0, k0 + k + 1, stride)
        write(f"chapitre-5-fenetre-{i + 1}.dat", ["s", "dw"],
              [(idx - k0) / k, w[0, idx] - w[0, k0]])
    # Fenêtres h = 10^-4, 10^-5, 10^-6 : trajectoire raffinée au pas 10^-9.
    m = 10_000
    fine = refine(w[0], k0, k0 + N // 10_000, m, np.random.default_rng([SEED, 1]))
    for i, (k, stride) in enumerate(((fine.size - 1, 100), (10_000, 10), (1000, 1))):
        idx = np.arange(0, k + 1, stride)
        write(f"chapitre-5-fenetre-{i + 4}.dat", ["s", "dw"],
              [idx / k, fine[idx] - fine[0]])
    print("Pentes des sécantes en r0 =", r0)
    print(f"{'h':>8} {'W':>9} {'W sqrt(h)':>10} {'sin(2 pi r)':>12}")
    for h in hs:
        sw = (fine[round(h * N * m)] - fine[0]) / h if h <= 1e-4 else \
             (w[0, k0 + round(h * N)] - w[0, k0]) / h
        sf = (np.sin(2 * np.pi * (r0 + h)) - np.sin(2 * np.pi * r0)) / h
        print(f"{h:>8g} {sw:>9.1f} {sw * np.sqrt(h):>10.2f} {sf:>12.2f}")
    print(f"{'h -> 0':>8} {'?':>9} {'':>10} {2 * np.pi * np.cos(2 * np.pi * r0):>12.2f}")


def main():
    OUT.mkdir(exist_ok=True)
    w = brownian_paths(np.random.default_rng(SEED))
    trajectories(w)
    zooms(w)
    secants(w)
    print(f"Fichiers écrits dans {OUT}")


if __name__ == "__main__":
    main()
