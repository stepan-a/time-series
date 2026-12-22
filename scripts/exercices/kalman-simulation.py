"""Filtre et lisseur de Kalman sur un modèle de niveau local simulé.

Ce script accompagne l'exercice « kalman-simulation » (chapitre IV de
td/fiche-exercices.tex) et produit les chiffres cités dans ses éléments de
correction.

Modèle (notations du cours, cours/chapitre-4.tex) :
    y_t  = mu_t + eps_t,        eps_t ~ N(0, sigma2_eps),
    mu_t = mu_{t-1} + eta_t,    eta_t ~ N(0, sigma2_eta),
soit Z = G = R = 1, H = sigma2_eps, Q = sigma2_eta, d = c = 0. On simule
T = 200 observations avec sigma2_eps = 1, sigma2_eta = 0,1 et mu_0 = 0.

Le script :
  1. programme le filtre (a_{t|t-1}, P_{t|t-1}, v_t, F_t, K_t, a_{t|t},
     P_{t|t}) et le lisseur (J_t, a_{t|T}, P_{t|T}) avec les équations du
     cours, initialisés de façon approximativement diffuse
     (a_{0|0} = 0, P_{0|0} = 10^6) ;
  2. compare les erreurs quadratiques moyennes de a_{t|t} et de a_{t|T}
     (par rapport au vrai niveau mu_t) aux variances P_{t|t} et P_{t|T} du
     régime stationnaire, sur la trajectoire simulée puis en moyenne sur
     1000 autres trajectoires (tirées après la première, avec le même
     générateur) ;
  3. estime sigma2_eps et sigma2_eta par maximum de vraisemblance
     (scipy.optimize, paramétrage en logarithmes des variances), la
     première observation étant exclue de la vraisemblance, comme il est
     d'usage avec une initialisation diffuse ;
  4. à titre de contrôle seulement, compare les estimations à celles de
     statsmodels (UnobservedComponents, 'local level'), si cette
     bibliothèque est installée.

Usage : python3 kalman-simulation.py [--figure CHEMIN] [--afficher]
    --figure CHEMIN : fichier où écrire la figure (y_t, mu_t, a_{t|t},
                      a_{t|T}) ; par défaut /tmp/kalman-simulation.png ;
    --afficher      : affiche la figure au lieu de l'écrire.

Sorties : les chiffres sont affichés dans le terminal ; la figure est écrite
hors du dépôt (ou affichée).

Dépendances : numpy, scipy, matplotlib (statsmodels, facultatif, pour le
contrôle).
"""

import argparse

import numpy as np
from scipy.optimize import minimize

GRAINE = 2026
T = 200
SIGMA2_EPS = 1.0
SIGMA2_ETA = 0.1
KAPPA = 1e6  # variance initiale (initialisation approximativement diffuse)
N_REP = 1000  # trajectoires supplémentaires pour moyenner les EQM


def simuler(rng, T, sigma2_eps, sigma2_eta):
    """Simule le modèle de niveau local à partir de mu_0 = 0."""
    eta = rng.normal(0.0, np.sqrt(sigma2_eta), T)
    eps = rng.normal(0.0, np.sqrt(sigma2_eps), T)
    mu = np.cumsum(eta)
    return mu + eps, mu


def filtre(y, sigma2_eps, sigma2_eta, a0=0.0, P0=KAPPA):
    """Filtre de Kalman du modèle de niveau local (équations du cours).

    Renvoie un dictionnaire de tableaux de longueur T : prédictions
    a_{t|t-1}, P_{t|t-1}, innovations v_t, variances F_t, gains K_t, et
    estimations filtrées a_{t|t}, P_{t|t}.
    """
    T = len(y)
    out = {k: np.empty(T) for k in ("a_pred", "P_pred", "v", "F", "K",
                                    "a_filt", "P_filt")}
    a, P = a0, P0  # a_{0|0}, P_{0|0}
    for t in range(T):
        # Prédiction (G = 1, c = 0, R Q R' = sigma2_eta).
        a_pred = a
        P_pred = P + sigma2_eta
        # Mise à jour (Z = 1, d = 0, H = sigma2_eps).
        v = y[t] - a_pred
        F = P_pred + sigma2_eps
        K = P_pred / F
        a = a_pred + K * v
        P = (1.0 - K) * P_pred
        for k, val in zip(out, (a_pred, P_pred, v, F, K, a, P)):
            out[k][t] = val
    return out


def lisseur(f):
    """Lisseur de Kalman (récurrence arrière du cours), G = 1."""
    a_filt, P_filt = f["a_filt"], f["P_filt"]
    a_pred, P_pred = f["a_pred"], f["P_pred"]
    T = len(a_filt)
    a_liss = np.empty(T)
    P_liss = np.empty(T)
    a_liss[-1], P_liss[-1] = a_filt[-1], P_filt[-1]
    for t in range(T - 2, -1, -1):
        J = P_filt[t] / P_pred[t + 1]
        a_liss[t] = a_filt[t] + J * (a_liss[t + 1] - a_pred[t + 1])
        P_liss[t] = P_filt[t] + J**2 * (P_liss[t + 1] - P_pred[t + 1])
    return a_liss, P_liss


def log_vraisemblance(y, sigma2_eps, sigma2_eta, burn=1):
    """Log-vraisemblance par décomposition en erreurs de prévision.

    Les `burn` premiers termes sont exclus (initialisation diffuse).
    """
    f = filtre(y, sigma2_eps, sigma2_eta)
    v, F = f["v"][burn:], f["F"][burn:]
    return -0.5 * np.sum(np.log(2 * np.pi * F) + v**2 / F)


def estimer(y):
    """Maximum de vraisemblance en (log sigma2_eps, log sigma2_eta)."""
    def objectif(theta):
        return -log_vraisemblance(y, np.exp(theta[0]), np.exp(theta[1]))
    x0 = np.log([np.var(np.diff(y)) / 2, np.var(np.diff(y)) / 2])
    res = minimize(objectif, x0, method="BFGS")
    return np.exp(res.x), -res.fun


def regime_stationnaire(sigma2_eps, sigma2_eta):
    """Variances P_{t|t-1}, P_{t|t} et P_{t|T} du régime stationnaire."""
    q = sigma2_eta / sigma2_eps
    s = np.sqrt(q**2 + 4 * q)
    p_bar = sigma2_eps * (q + s) / 2
    k_bar = p_bar / (p_bar + sigma2_eps)
    P_filt = k_bar * sigma2_eps
    P_liss = sigma2_eps * q / s
    return p_bar, k_bar, P_filt, P_liss


def controle_statsmodels(y):
    """Estimation par statsmodels, pour contrôle (facultatif)."""
    try:
        from statsmodels.tsa.statespace.structural import (
            UnobservedComponents)
    except ImportError:
        print("statsmodels absent : contrôle omis.")
        return
    res = UnobservedComponents(y, "local level").fit(disp=False)
    s2_eps, s2_eta = res.params
    print("\nContrôle (statsmodels, UnobservedComponents 'local level') :")
    print(f"  sigma2_eps = {s2_eps:.4f}, sigma2_eta = {s2_eta:.4f}, "
          f"log-vraisemblance = {res.llf:.4f}")
    a_liss_sm = res.smoothed_state[0]
    a_liss, _ = lisseur(filtre(y, s2_eps, s2_eta))
    print("  écart maximal entre les niveaux lissés (mêmes paramètres) : "
          f"{np.max(np.abs(a_liss - a_liss_sm)):.1e}")


def figure(y, mu, a_filt, a_liss, chemin, afficher):
    import matplotlib
    if not afficher:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(1, len(y) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t, y, ".", color="0.6", ms=4, label=r"$y_t$")
    ax.plot(t, mu, color="black", lw=1.5, label=r"$\mu_t$")
    ax.plot(t, a_filt, color="tab:blue", lw=1.2, label=r"$a_{t|t}$")
    ax.plot(t, a_liss, color="tab:red", lw=1.2, label=r"$a_{t|T}$")
    ax.set_xlabel(r"$t$")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    if afficher:
        plt.show()
    else:
        fig.savefig(chemin, dpi=150)
        print(f"\nFigure écrite dans {chemin}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", default="/tmp/kalman-simulation.png")
    parser.add_argument("--afficher", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(GRAINE)
    y, mu = simuler(rng, T, SIGMA2_EPS, SIGMA2_ETA)

    # (1) Filtre et lisseur avec les vrais paramètres.
    f = filtre(y, SIGMA2_EPS, SIGMA2_ETA)
    a_liss, P_liss = lisseur(f)

    # (2) Erreurs quadratiques moyennes.
    p_bar, k_bar, P_filt_bar, P_liss_bar = regime_stationnaire(
        SIGMA2_EPS, SIGMA2_ETA)
    eqm_filt = np.mean((f["a_filt"] - mu) ** 2)
    eqm_liss = np.mean((a_liss - mu) ** 2)
    print(f"Simulation : T = {T}, sigma2_eps = {SIGMA2_EPS}, "
          f"sigma2_eta = {SIGMA2_ETA}, graine {GRAINE}")
    print("\nRégime stationnaire (vrais paramètres, q = 0,1) :")
    print(f"  p_bar = {p_bar:.4f}, k_bar = {k_bar:.4f}, "
          f"P_t|t = {P_filt_bar:.4f}, P_t|T = {P_liss_bar:.4f}")
    print("  P_t|t et P_t|T à t = T/2 : "
          f"{f['P_filt'][T // 2]:.4f}, {P_liss[T // 2]:.4f}")
    print("\nErreurs quadratiques moyennes (moyenne sur t = 1, ..., T) :")
    print(f"  EQM(a_t|t) = {eqm_filt:.4f}")
    print(f"  EQM(a_t|T) = {eqm_liss:.4f}")
    print(f"  rapport    = {eqm_liss / eqm_filt:.3f}")
    print(f"  EQM(y_t)   = {np.mean((y - mu) ** 2):.4f} (estimateur naïf y_t)")
    print("  moyennes sur t de P_t|t et de P_t|T : "
          f"{np.mean(f['P_filt']):.4f}, {np.mean(P_liss):.4f}")

    # Les erreurs a_{t|t} - mu_t sont fortement autocorrélées : l'EQM d'une
    # seule trajectoire est bruitée. On la moyenne sur N_REP trajectoires.
    eqm = np.empty((N_REP, 2))
    for r in range(N_REP):
        y_r, mu_r = simuler(rng, T, SIGMA2_EPS, SIGMA2_ETA)
        f_r = filtre(y_r, SIGMA2_EPS, SIGMA2_ETA)
        a_r, _ = lisseur(f_r)
        eqm[r] = (np.mean((f_r["a_filt"] - mu_r) ** 2),
                  np.mean((a_r - mu_r) ** 2))
    m = eqm.mean(axis=0)
    print(f"  sur {N_REP} autres trajectoires : EQM moyennes = {m[0]:.4f}, "
          f"{m[1]:.4f} ; rapport = {m[1] / m[0]:.3f} ; "
          f"EQM(a_t|T) < EQM(a_t|t) dans {np.mean(eqm[:, 1] < eqm[:, 0]):.1%}"
          " des cas")

    # (3) Maximum de vraisemblance.
    (s2_eps, s2_eta), llf = estimer(y)
    print("\nMaximum de vraisemblance (filtre programmé, scipy) :")
    print(f"  sigma2_eps = {s2_eps:.4f}, sigma2_eta = {s2_eta:.4f}, "
          f"q = {s2_eta / s2_eps:.4f}, log-vraisemblance = {llf:.4f}")
    print("  log-vraisemblance aux vrais paramètres : "
          f"{log_vraisemblance(y, SIGMA2_EPS, SIGMA2_ETA):.4f}")

    controle_statsmodels(y)
    figure(y, mu, f["a_filt"], a_liss, args.figure, args.afficher)


if __name__ == "__main__":
    main()
