"""Tableau et taux de rejet de l'exemple de diagnostic du chapitre 3.

Ce script produit les chiffres du transparent « Exemple : diagnostic sur un
AR(2) simulé » de cours/chapitre-3.tex.

Données : T = 200 observations de l'AR(2)
    Y_t = 0,5 Y_{t-1} + 0,3 Y_{t-2} + e_t,  e_t ~ N(0, 1),
simulées après une période de chauffe de 500 observations.

Pour la série de l'exemple (graine 4), on estime par maximum de
vraisemblance exact (statsmodels, ARIMA avec constante) un AR(1), un MA(1),
un AR(2) et un ARMA(1,1), puis on applique le test de Ljung-Box aux résidus
avec m = 10 retards et m - p - q degrés de liberté. Le script affiche, pour
chaque modèle, les coefficients estimés, Q_LB(10), les degrés de liberté, la
p-value et l'AIC : ce sont les colonnes du tableau.

L'AIC de statsmodels compte la constante et la variance parmi les
paramètres : il diffère d'une constante de l'AIC du cours, ce qui ne change
pas le classement des modèles.

Avec l'option --puissance, le script estime aussi, sur 1000 autres séries
(graines 1000 à 1999), la fréquence de rejet à 5 % de l'AR(1) (puissance du
test) et de l'AR(2), le vrai modèle (niveau du test). Ce calcul prend
quelques minutes.

La graine 4 a été retenue parce que la p-value de l'AR(1) y est proche de sa
médiane sur les simulations : l'exemple est typique.

Usage : python3 chapitre-3-ljung-box.py [--puissance]
Dépendances : numpy, statsmodels.
"""

import sys
import warnings

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA

PHI1, PHI2 = 0.5, 0.3
T = 200         # taille de l'échantillon
BURN = 500      # observations écartées pour oublier la condition initiale
M = 10          # nombre de retards du test de Ljung-Box
SEED = 4        # graine de la série de l'exemple
N_SIM = 1000    # nombre de séries pour la puissance et le niveau
FIRST_SEED = 1000

MODELS = [("AR(1)", (1, 0, 0)), ("MA(1)", (0, 0, 1)),
          ("AR(2)", (2, 0, 0)), ("ARMA(1,1)", (1, 0, 1))]


def simulate(seed):
    """Simule T observations de l'AR(2) après une période de chauffe."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T + BURN)
    y = np.zeros(T + BURN)
    for t in range(2, T + BURN):
        y[t] = PHI1 * y[t - 1] + PHI2 * y[t - 2] + e[t]
    return y[BURN:]


def diagnose(y, order):
    """Estime un ARMA(p, q) avec constante et teste ses résidus.

    Renvoie le modèle estimé, la statistique de Ljung-Box à M retards, ses
    degrés de liberté (M - p - q) et sa p-value.
    """
    fit = ARIMA(y, order=order, trend="c").fit()
    k = order[0] + order[2]
    lb = acorr_ljungbox(fit.resid, lags=[M], model_df=k)
    return fit, lb.lb_stat.iloc[0], M - k, lb.lb_pvalue.iloc[0]


def table():
    """Affiche une ligne du tableau par modèle."""
    y = simulate(SEED)
    for name, order in MODELS:
        fit, q, df, p = diagnose(y, order)
        k = order[0] + order[2]
        coefs = ", ".join(f"{c:.2f}" for c in fit.params[1:1 + k])
        print(f"{name:10s} coefficients {coefs:12s} Q_LB({M}) = {q:6.2f}  "
              f"ddl = {df}  p-value = {p:.4f}  AIC = {fit.aic:.1f}")


def rejection_rates():
    """Fréquences de rejet à 5 % de l'AR(1) et de l'AR(2) sur N_SIM séries."""
    rejections = {"AR(1)": 0, "AR(2)": 0}
    orders = {"AR(1)": (1, 0, 0), "AR(2)": (2, 0, 0)}
    for seed in range(FIRST_SEED, FIRST_SEED + N_SIM):
        y = simulate(seed)
        for name, order in orders.items():
            if diagnose(y, order)[3] < 0.05:
                rejections[name] += 1
    for name, count in rejections.items():
        print(f"rejet de l'{name} à 5 % : {count / N_SIM:.1%}")


def main():
    warnings.filterwarnings("ignore")   # avertissements de convergence
    table()
    if "--puissance" in sys.argv[1:]:
        rejection_rates()


if __name__ == "__main__":
    main()
