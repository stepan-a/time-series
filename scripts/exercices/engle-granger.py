"""Consommation et revenu disponible : la méthode d'Engle et Granger.

Ce script accompagne l'exercice « Consommation et revenu disponible »
(label ex:engle-granger) du chapitre V de td/fiche-exercices.tex. Les données
sont celles du jeu macrodata de statsmodels (données trimestrielles
américaines, 1959T1-2009T3, 203 observations) : la consommation réelle
(realcons) et le revenu disponible réel (realdpi), en logarithmes, notés
log C et log R.

Le script affiche :

1. Question 1 : pour log C et log R, puis pour leurs différences premières,
   la statistique ADF (régression avec constante et tendance pour les
   niveaux, avec constante pour les différences ; nombre de retards choisi
   par le critère AIC), sa p-value et le nombre de retards retenu, et la
   statistique KPSS (avec tendance pour les niveaux, constante seule pour les
   différences ; fenêtre de Newey-West choisie automatiquement) et sa
   p-value. Les p-values KPSS de statsmodels sont interpolées dans une table
   bornée à [0,01 ; 0,10].

2. Question 2 : la régression de long terme log C_t = a + b log R_t + u_t
   (MCO), puis le test de Dickey-Fuller sur les résidus : régression de
   Delta u_t sur u_{t-1} sans constante, sans retard (DF) puis avec des
   retards choisis par AIC (ADF), avec le test de Ljung-Box sur les résidus
   des deux régressions et le détail de l'ADF à un retard. La statistique t
   est à comparer à la valeur critique d'Engle et Granger, -3,34 à 5 %.
   Pour information, le script affiche aussi la p-value de MacKinnon
   calculée par statsmodels.tsa.stattools.coint.

3. Questions 3 et 4 : le modèle à correction d'erreur
   Delta log C_t = c + alpha u_{t-1} + delta Delta log R_t + e_t (MCO,
   écarts types usuels), la part d'un écart à la relation de long terme
   résorbée en un trimestre (-alpha), en un an (1 - (1 + alpha)^4), et la
   demi-vie log(1/2) / log(1 + alpha).

Avec l'option --figure FICHIER, le script écrit le graphique des deux séries
(question 1) dans FICHIER ; sinon il l'affiche à l'écran.

Usage :
    python3 engle-granger.py
    python3 engle-granger.py --figure /tmp/engle-granger.png
Dépendances : numpy, statsmodels, matplotlib.
"""

import argparse
import warnings

import numpy as np
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, coint, kpss

# Le script n'utilise pas de nombres aléatoires ; la graine est fixée pour
# respecter la convention des scripts d'exercices.
RNG = np.random.default_rng(49)


def tests_racine(nom, x, tendance):
    """Affiche ADF (AIC) et KPSS pour la série x."""
    reg_adf = "ct" if tendance else "c"
    stat, pval, retards, *_ = adfuller(x, regression=reg_adf, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kstat, kpval, kret, _ = kpss(x, regression=reg_adf, nlags="auto")
    print(f"{nom:<14} {reg_adf:>3} {stat:8.2f} {pval:8.3f} {retards:5d}"
          f" {kstat:8.3f} {kpval:8.3f} {kret:5d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", help="fichier où écrire la figure")
    args = parser.parse_args()

    data = sm.datasets.macrodata.load_pandas().data
    logc = np.log(data["realcons"].to_numpy())
    logr = np.log(data["realdpi"].to_numpy())
    T = len(logc)
    print(f"Données : macrodata, {T} trimestres"
          f" ({int(data['year'].iloc[0])}T{int(data['quarter'].iloc[0])}"
          f" - {int(data['year'].iloc[-1])}T{int(data['quarter'].iloc[-1])})")

    # Question 1.
    print("\nQuestion 1 : tests de racine unitaire (ADF) et de stationnarité"
          " (KPSS)")
    print(f"{'série':<14} {'det':>3} {'ADF':>8} {'p-value':>8} {'ret.':>5}"
          f" {'KPSS':>8} {'p-value':>8} {'fen.':>5}")
    tests_racine("log C", logc, True)
    tests_racine("log R", logr, True)
    tests_racine("Delta log C", np.diff(logc), False)
    tests_racine("Delta log R", np.diff(logr), False)

    # Question 2 : relation de long terme et test sur les résidus.
    lt = sm.OLS(logc, sm.add_constant(logr)).fit()
    a, b = lt.params
    u = lt.resid
    print("\nQuestion 2 : log C_t = a + b log R_t + u_t")
    print(f"a = {a:.4f}, b = {b:.4f}, R^2 = {lt.rsquared:.4f},"
          f" écart type des résidus = {u.std(ddof=2):.4f}")
    du, ul = np.diff(u), u[:-1]
    df = sm.OLS(du, ul).fit()
    print(f"DF sur les résidus (sans constante ni retard) :"
          f" rho = {df.params[0]:.4f}, t = {df.tvalues[0]:.2f}")
    lb = acorr_ljungbox(df.resid, lags=[4, 8])
    print("Ljung-Box sur les résidus de la régression DF : "
          + ", ".join(f"Q({h}) = {q:.1f} (p = {p:.3f})" for h, q, p in
                      zip(lb.index, lb["lb_stat"], lb["lb_pvalue"])))
    stat, _, retards, *_ = adfuller(u, regression="n", autolag="AIC")
    print(f"ADF sur les résidus (sans constante, retards par AIC) :"
          f" t = {stat:.2f} avec {retards} retard(s)")
    adf1 = sm.OLS(du[1:], np.column_stack([ul[1:], du[:-1]])).fit()
    print(f"  détail ADF(1) : rho = {adf1.params[0]:.4f}"
          f" (t = {adf1.tvalues[0]:.2f}), gamma_1 = {adf1.params[1]:.3f}"
          f" (t = {adf1.tvalues[1]:.2f})")
    lb = acorr_ljungbox(adf1.resid, lags=[4, 8])
    print("  Ljung-Box sur les résidus de l'ADF(1) : "
          + ", ".join(f"Q({h}) = {q:.1f} (p = {p:.3f})" for h, q, p in
                      zip(lb.index, lb["lb_stat"], lb["lb_pvalue"])))
    print("Valeur critique d'Engle et Granger à 5 % : -3,34")
    cstat, cpval, _ = coint(logc, logr, trend="c", autolag="AIC")
    print(f"coint (statsmodels) : t = {cstat:.2f}, p-value de MacKinnon"
          f" = {cpval:.3f}")

    # Questions 3 et 4 : modèle à correction d'erreur.
    dlc, dlr = np.diff(logc), np.diff(logr)
    X = sm.add_constant(np.column_stack([ul, dlr]))
    ecm = sm.OLS(dlc, X).fit()
    c, alpha, delta = ecm.params
    tc, talpha, tdelta = ecm.tvalues
    sc, salpha, sdelta = ecm.bse
    print("\nQuestion 3 : Delta log C_t = c + alpha u_{t-1}"
          " + delta Delta log R_t + e_t")
    print(f"{'':<8} {'coef.':>9} {'é.t.':>8} {'t':>7}")
    for nom, coef, se, t in (("c", c, sc, tc), ("alpha", alpha, salpha, talpha),
                             ("delta", delta, sdelta, tdelta)):
        print(f"{nom:<8} {coef:9.4f} {se:8.4f} {t:7.2f}")
    print(f"R^2 = {ecm.rsquared:.3f}, T = {int(ecm.nobs)}")
    print(f"Moyennes : Delta log C = {dlc.mean():.4f},"
          f" Delta log R = {dlr.mean():.4f}")

    print("\nQuestion 4 :")
    print(f"part résorbée en un trimestre : {-alpha:.3f}")
    print(f"part résorbée en un an : 1 - (1 + alpha)^4 ="
          f" {1 - (1 + alpha)**4:.3f}")
    print(f"demi-vie : log(1/2) / log(1 + alpha) ="
          f" {np.log(0.5) / np.log(1 + alpha):.1f} trimestres")

    import matplotlib
    if args.figure:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dates = data["year"] + (data["quarter"] - 1) / 4
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(dates, logc, label="log C (realcons)")
    ax1.plot(dates, logr, label="log R (realdpi)")
    ax1.legend()
    ax1.set_title("Consommation et revenu disponible réels (logarithmes)")
    ax2.plot(dates, u, color="black")
    ax2.axhline(0.0, color="gray", linewidth=0.5)
    ax2.set_title("Résidus de la relation de long terme")
    fig.tight_layout()
    if args.figure:
        fig.savefig(args.figure, dpi=150)
        print(f"\nFigure écrite dans {args.figure}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
