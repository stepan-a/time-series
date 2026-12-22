"""Modélisation ARMA de l'inflation américaine (jeu macrodata).

Ce script accompagne l'exercice « Modéliser l'inflation américaine » (label
ex:inflation) du chapitre III de td/fiche-exercices.tex, et sa correction. Il
suit la démarche de Box et Jenkins du chapitre 3 du cours.

Données : colonne infl (inflation trimestrielle annualisée, en %) de
statsmodels.api.datasets.macrodata, 1959T1-2009T3, T = 203 observations.

Le script affiche :
1. quelques statistiques descriptives et les dates des valeurs extrêmes ;
2. les autocorrélations empiriques (définition du cours, avec 1/T) et les
   autocorrélations partielles empiriques (dernier coefficient de la
   régression MCO de y_t sur une constante et ses m retards, comme dans le
   cours) jusqu'au retard 12, avec la bande +/- 1,96/racine(T) ;
3. la log-vraisemblance, l'AIC et le BIC des ARMA(p, q) avec constante,
   p <= 3, q <= 2, estimés par maximum de vraisemblance exacte (filtre de
   Kalman, classe ARIMA de statsmodels), et les modèles retenus par chaque
   critère ;
4. pour l'ARMA(1,1) (retenu par le BIC), l'ARMA(2,2) (retenu par l'AIC) et
   l'AR(3) : les estimations et leurs écarts types, les autocorrélations des
   résidus, la statistique de Ljung-Box pour m = 10 et m = 20 (m - p - q
   degrés de liberté), le test de normalité de Jarque-Bera, ainsi que les
   racines des polynômes autorégressif et moyenne mobile et leurs modules.

Dans statsmodels, la constante estimée (const) est l'espérance mu du
processus ; la constante c du cours vaut mu (1 - phi_1 - ... - phi_p).

Usage : python3 scripts/exercices/inflation.py
Dépendances : numpy, statsmodels.
"""

import warnings

import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf

NLAGS = 12
PMAX, QMAX = 3, 2
DIAGNOSTICS = ((1, 1), (2, 2), (3, 0))


def fit(y, p, q):
    """Estime l'ARMA(p, q) avec constante par maximum de vraisemblance."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # avertissements d'initialisation
        return ARIMA(y, order=(p, 0, q), trend="c").fit()


def fmt(x, nd=3):
    return " ".join(f"{v:7.{nd}f}" for v in np.atleast_1d(x))


def main():
    data = sm.datasets.macrodata.load_pandas().data
    y = data["infl"].to_numpy()
    T = y.size
    dates = [f"{int(a)}T{int(b)}" for a, b in zip(data["year"], data["quarter"])]

    print(f"T = {T} ({dates[0]} - {dates[-1]}), moyenne {y.mean():.3f}, "
          f"écart type {y.std():.3f}")
    order = np.argsort(y)
    print("trois plus petites valeurs :",
          ", ".join(f"{dates[i]} ({y[i]:.2f})" for i in order[:3]))
    print("trois plus grandes valeurs :",
          ", ".join(f"{dates[i]} ({y[i]:.2f})" for i in order[-3:]))

    # 1. Autocorrélations et autocorrélations partielles.
    print(f"\nbande à 95 % : +/- {1.96 / np.sqrt(T):.4f}")
    print("retard :", " ".join(f"{h:7d}" for h in range(1, NLAGS + 1)))
    print("ACF    :", fmt(acf(y, nlags=NLAGS)[1:]))
    print("PACF   :", fmt(pacf(y, nlags=NLAGS, method="ols")[1:]))

    # 2. Critères d'information.
    print(f"\n{'modèle':>10} {'k':>2} {'logL':>9} {'AIC':>8} {'BIC':>8}")
    crit = {}
    for p in range(PMAX + 1):
        for q in range(QMAX + 1):
            r = fit(y, p, q)
            k = p + q + 2
            crit[(p, q)] = (r.aic, r.bic)
            print(f"ARMA({p},{q}) {k:2d} {r.llf:9.2f} {r.aic:8.2f} {r.bic:8.2f}")
    for j, name in enumerate(("AIC", "BIC")):
        ranked = sorted(crit, key=lambda m: crit[m][j])
        print(f"{name} : " + ", ".join(
            f"ARMA{m} ({crit[m][j]:.2f})" for m in ranked[:3]))

    # 3. et 4. Estimations, diagnostics sur les résidus et racines.
    for p, q in DIAGNOSTICS:
        r = fit(y, p, q)
        e = r.resid
        print(f"\n=== ARMA({p},{q}) ===")
        for name, b, s in zip(r.model.param_names, r.params, r.bse):
            print(f"  {name:>8} = {b:8.4f}  (écart type {s:.4f})")
        if p > 0:
            print(f"  c = mu (1 - somme des phi) = "
                  f"{r.params[0] * (1 - r.arparams.sum()):.4f}")
        print("  ACF des résidus :", fmt(acf(e, nlags=NLAGS)[1:]))
        lb = acorr_ljungbox(e, lags=[10, 20], model_df=p + q)
        for m, row in zip((10, 20), lb.itertuples()):
            print(f"  Ljung-Box Q({m}) = {row.lb_stat:.2f}, "
                  f"ddl = {m - p - q}, p-value = {row.lb_pvalue:.3f}")
        jb, jbp, skew, kurt = jarque_bera(e)
        print(f"  Jarque-Bera = {jb:.1f} (p-value = {jbp:.2g}), "
              f"asymétrie = {skew:.2f}, kurtosis = {kurt:.2f}")
        if p > 0:
            print("  racines AR :", ", ".join(
                f"{z:.4f} (module {abs(z):.4f})" for z in r.arroots))
        if q > 0:
            print("  racines MA :", ", ".join(
                f"{z:.4f} (module {abs(z):.4f})" for z in r.maroots))


if __name__ == "__main__":
    main()
