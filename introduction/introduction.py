import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium", app_title="Séries temporelles : une introduction")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy import signal
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import acf, adfuller, kpss
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    from statsmodels.stats.diagnostic import acorr_ljungbox
    import warnings

    warnings.filterwarnings("ignore")
    plt.rcParams.update({"figure.figsize": (9, 3.2), "axes.grid": True, "grid.alpha": 0.3})
    return (
        ARIMA,
        UnobservedComponents,
        acf,
        acorr_ljungbox,
        adfuller,
        kpss,
        mo,
        np,
        pd,
        plt,
        seasonal_decompose,
        signal,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Séries temporelles : une introduction

    *Licence 3, Le Mans.* Une **série temporelle** est une suite d'observations
    d'une même grandeur, ordonnées dans le temps et en général prises à
    intervalles réguliers : un PIB trimestriel, un nombre mensuel de naissances,
    un nombre annuel de taches solaires. Ce qui distingue ces données des
    échantillons du cours d'économétrie, c'est que les observations successives
    ne sont pas indépendantes : la valeur d'aujourd'hui dépend de celles d'hier.
    Le cours propose des modèles de cette dépendance, pour décrire une série, la
    comprendre et la prévoir.

    Cette page est un *notebook* [marimo](https://marimo.io) : un fichier Python
    qui mélange du texte, du code et ses résultats. Elle s'exécute dans votre
    navigateur, et les curseurs permettent de modifier les exemples. Le code
    n'est pas affiché ici : il est dans le fichier
    [`introduction.py`](https://github.com/stepan-a/time-series/blob/master/introduction/introduction.py)
    du dépôt du cours. Pour exécuter la page sur votre ordinateur, et y voir
    le code, installez Python, puis

    ```sh
    pip install marimo numpy pandas scipy matplotlib statsmodels
    marimo edit introduction.py
    ```

    avec le fichier `introduction.py` et le répertoire `public/` du
    [dépôt du cours](https://github.com/stepan-a/time-series/tree/master/introduction).

    La première partie télécharge et représente quelques séries, la deuxième
    décompose l'une d'elles. La troisième parcourt les cinq chapitres du cours,
    en montrant sur ces séries ce que chacun permet de faire.
    """)
    return


@app.cell(hide_code=True)
def _(mo, pd):
    def charger(nom):
        """Lit une copie des données, rangée dans public/ à côté du notebook."""
        return pd.read_csv(str(mo.notebook_location() / "public" / nom))

    return (charger,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Télécharger et représenter des séries temporelles

    Les séries de cette page sont téléchargées sur les sites de leurs
    producteurs. Un navigateur ne peut pas interroger directement ces sites :
    la page lit donc des copies, et le script `telecharger.py` du dépôt les met
    à jour. Le code de téléchargement est donné pour chaque série.

    ### Exemple 1 : l'âge au décès des rois et reines d'Angleterre

    La série donne l'âge au décès des souverains successifs depuis Guillaume
    le Conquérant. Elle vient de la *Time Series Data Library* de Rob Hyndman,
    reprise dans le paquet R [`tsdl`](https://github.com/FinYang/tsdl).
    """)
    return


@app.cell
def _(charger, plt):
    rois = charger("rois-angleterre.csv")
    _fig, _ax = plt.subplots()
    _ax.plot(rois["rang"], rois["age"], marker="o", ms=3)
    _ax.set_xlabel("rang du souverain")
    _ax.set_ylabel("âge au décès")
    _fig
    return (rois,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La série ne présente pas de tendance marquée, ni dans son niveau, ni dans sa
    variabilité. C'est pourtant un assez mauvais exemple pour ce cours : en
    abscisse figure le *rang* du souverain, pas une date. Les intervalles de
    temps entre deux observations successives ne sont pas égaux, et l'on verra
    que les modèles du cours supposent des observations régulièrement
    espacées.

    ### Exemple 2 : les naissances à New York

    Nombre mensuel de naissances à New York, de janvier 1946 à décembre 1959
    (même source).
    """)
    return


@app.cell
def _(charger, pd, plt):
    naissances = charger("naissances-new-york.csv")
    naissances = pd.Series(
        naissances["naissances"].to_numpy(),
        index=pd.PeriodIndex(naissances["date"], freq="M").to_timestamp(),
        name="naissances",
    )
    _fig, _ax = plt.subplots()
    naissances.plot(ax=_ax)
    _ax.set_xlabel("")
    _fig
    return (naissances,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On distingue une **tendance** (une baisse jusqu'en 1948, puis une hausse
    régulière) et une **saisonnalité** : certains mois comptent, en moyenne,
    moins de naissances que d'autres. La partie 2 sépare ces composantes.

    ### Exemple 3 : les taches solaires

    Le [WDC-SILSO](https://www.sidc.be/SILSO/) de l'Observatoire royal de
    Belgique publie le nombre de taches solaires depuis le XVIII<sup>e</sup>
    siècle, en fichiers `csv` dont les colonnes sont séparées par des
    points-virgules. Pour la série mensuelle :

    ```python
    url = "https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv"
    sn = pd.read_csv(url, sep=";", header=None)
    taches = sn[3].where(sn[3] >= 0)   # les valeurs manquantes sont codées -1
    ```
    """)
    return


@app.cell
def _(charger, pd, plt):
    taches_m = charger("taches-solaires-mensuelles.csv")
    taches_m = pd.Series(
        taches_m["taches"].to_numpy(),
        index=pd.PeriodIndex(taches_m["date"], freq="M").to_timestamp(),
    )
    taches_a = charger("taches-solaires-annuelles.csv").set_index("annee")["taches"]
    taches_a = taches_a.loc[:2025]
    _fig, _ax = plt.subplots()
    _ax.plot(taches_m.index, taches_m, lw=0.5, alpha=0.6, label="moyenne mensuelle")
    _ax.plot(pd.to_datetime(taches_a.index.astype(str)) + pd.DateOffset(months=6),
             taches_a, lw=1.2, color="C3", label="moyenne annuelle")
    _ax.legend(loc="upper left")
    _fig
    return (taches_a,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La série ne présente pas de tendance, mais un **cycle** d'environ onze ans,
    dont l'amplitude varie d'un cycle à l'autre. Ce n'est pas une saisonnalité :
    la durée du cycle n'est pas fixe, et rien ne l'impose, contrairement aux
    douze mois de l'année. Nous verrons au chapitre 2 qu'un modèle
    autorégressif très simple engendre de tels pseudo-cycles.

    ### Exemple 4 : le PIB français, avec DBnomics

    [DBnomics](https://db.nomics.world/) rassemble sous une même interface les
    séries de nombreux producteurs (Insee, Eurostat, BCE, FMI...). On y cherche
    une série, puis on récupère son identifiant, ici le PIB de la France en
    volume (indice 100 en 2020), corrigé des variations saisonnières, publié
    par Eurostat :

    ```python
    from dbnomics import fetch_series   # pip install dbnomics
    pib = fetch_series("Eurostat/namq_10_gdp/Q.CLV_I20.SCA.B1GQ.FR")
    ```
    """)
    return


@app.cell
def _(charger, np, pd, plt):
    pib = charger("pib-france.csv")
    pib = pd.Series(
        pib["pib"].to_numpy(),
        index=pd.PeriodIndex(pib["trimestre"], freq="Q").to_timestamp(),
    )
    log_pib = np.log(pib)
    croissance = 400 * log_pib.diff().dropna()   # taux de croissance annualisé, en %
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    _a1.plot(log_pib)
    _a1.set_title("logarithme du PIB")
    _a2.plot(croissance, lw=0.8)
    _a2.set_title("taux de croissance annualisé (%)")
    _a2.set_ylim(-25, 25)
    _fig.tight_layout()
    _fig
    return croissance, log_pib


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Le logarithme du PIB fluctue autour d'une **tendance** croissante, dont la
    pente diminue au fil des décennies ; on n'observe pas de saisonnalité, déjà
    retirée par Eurostat. Le taux de croissance, approché par
    $400\,\Delta\log \mathrm{PIB}_t$, ne présente plus de tendance. Les
    trimestres de 2020 (confinements) sont hors de l'échelle du graphique : ce
    sont des valeurs extrêmes qu'un modèle linéaire aura du mal à reproduire.

    ## 2. Identifier les composantes d'une série temporelle

    On décompose une série en trois composantes : une **tendance**, une
    composante **saisonnière** (un motif qui se répète tous les douze mois) et
    un **résidu**, ce qui reste. Prévoir les deux premières est relativement
    simple, si l'on accepte de les prolonger. Le cours porte essentiellement
    sur la troisième : il propose des modèles de la dépendance temporelle du
    résidu. Avec une décomposition additive des naissances à New York :
    """)
    return


@app.cell
def _(naissances, plt, seasonal_decompose):
    composantes = seasonal_decompose(naissances, model="additive", period=12)
    _fig, _axes = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
    for _ax, _serie, _titre in zip(
        _axes,
        [naissances, composantes.trend, composantes.seasonal, composantes.resid],
        ["série observée", "tendance", "composante saisonnière", "résidu"],
    ):
        _ax.plot(_serie, lw=1)
        _ax.set_title(_titre, fontsize=10)
    _fig.tight_layout()
    _fig
    return (composantes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La tendance est une moyenne mobile centrée sur douze mois, la composante
    saisonnière la moyenne, mois par mois, des écarts à cette tendance. Si l'on
    s'intéresse à la tendance et au résidu, on retire la composante
    saisonnière : c'est la série **corrigée des variations saisonnières**
    (CVS), comme le PIB téléchargé plus haut.
    """)
    return


@app.cell
def _(composantes, naissances, plt):
    cvs = naissances - composantes.seasonal
    _fig, _ax = plt.subplots()
    _ax.plot(naissances, lw=0.8, alpha=0.5, label="série brute")
    _ax.plot(cvs, lw=1.2, label="série CVS")
    _ax.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Ce que nous ferons dans le cours

    Chaque chapitre du cours dispose de transparents en ligne ; la
    [fiche d'exercices](https://le-mans.adjemian.eu/séries-temporelles/fiche-exercices.pdf)
    en suit le plan.

    | Chapitre | Contenu |
    |:---|:---|
    | [1. Processus stochastiques stationnaires](https://le-mans.adjemian.eu/séries-temporelles/chapitre-1.pdf) | stationnarité, autocorrélations, théorème de Wold, densité spectrale |
    | [2. Modèles ARMA](https://le-mans.adjemian.eu/séries-temporelles/chapitre-2.pdf) | processus AR, MA et ARMA, autocovariances, prévision |
    | [3. Estimation des modèles ARMA](https://le-mans.adjemian.eu/séries-temporelles/chapitre-3.pdf) | maximum de vraisemblance, choix du modèle, diagnostic |
    | [4. Modèles état-mesure et filtre de Kalman](https://le-mans.adjemian.eu/séries-temporelles/chapitre-4.pdf) | composantes inobservables, filtrage, lissage |
    | [5. Processus non stationnaires](https://le-mans.adjemian.eu/séries-temporelles/chapitre-5.pdf) | marches aléatoires, tests de racine unitaire, cointégration |

    ### Chapitre 1 : stationnarité et autocorrélations

    On modélise une série comme **une** trajectoire d'un processus stochastique
    $\{X_t\}$. Pour apprendre quelque chose de cette unique trajectoire, il
    faut que la loi du processus ne change pas avec le temps : c'est la
    **stationnarité**. On décrit alors la dépendance temporelle par la fonction
    d'autocorrélation $\rho(h) = \mathrm{Corr}(X_t, X_{t-h})$. L'exemple le plus
    simple est l'AR(1), $X_t = \phi X_{t-1} + \varepsilon_t$, avec
    $\varepsilon_t$ un bruit blanc : il est stationnaire si $|\phi| < 1$, et
    alors $\rho(h) = \phi^h$. Faites varier $\phi$ :
    """)
    return


@app.cell
def _(mo):
    phi = mo.ui.slider(-0.95, 1.0, step=0.05, value=0.8, label=r"$\phi$", show_value=True)
    phi
    return (phi,)


@app.cell
def _(acf, np, phi, plt):
    _rng = np.random.default_rng(1)
    _T = 300
    _e = _rng.standard_normal(_T)
    _x = np.zeros(_T)
    for _t in range(1, _T):
        _x[_t] = phi.value * _x[_t - 1] + _e[_t]
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [2, 1]})
    _a1.plot(_x, lw=0.8)
    _a1.set_title(rf"une trajectoire, $\phi = {phi.value:.2f}$")
    _h = np.arange(21)
    _a2.bar(_h, acf(_x, nlags=20), width=0.4, label="empirique")
    _a2.plot(_h, phi.value ** _h, "C3o-", ms=3, lw=1, label=r"$\phi^h$")
    _a2.axhline(1.96 / np.sqrt(_T), color="gray", ls=":")
    _a2.axhline(-1.96 / np.sqrt(_T), color="gray", ls=":")
    _a2.set_title("autocorrélations")
    _a2.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Plus $\phi$ est proche de 1, plus la série est persistante : elle s'écarte
    longtemps de sa moyenne. En $\phi = 1$, on obtient une marche aléatoire,
    qui n'est plus stationnaire : c'est l'objet du chapitre 5.

    Les autocorrélations empiriques du résidu des naissances, à gauche, sont
    encore significatives aux premiers retards, et le résidu contient donc de
    la dépendance à modéliser. Le chapitre 1 introduit aussi la **densité
    spectrale**, qui décompose la variance d'un processus selon les
    fréquences. Son estimateur le plus simple, le périodogramme, est représenté
    à droite pour les taches solaires annuelles : il culmine à une période
    proche de onze ans.
    """)
    return


@app.cell
def _(acf, composantes, np, plt, signal, taches_a):
    _r = composantes.resid.dropna()
    _f, _p = signal.periodogram(taches_a - taches_a.mean())
    _pic = _f[1:][np.argmax(_p[1:])]
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    _a1.bar(np.arange(1, 25), acf(_r, nlags=24)[1:], width=0.4)
    _a1.axhline(1.96 / np.sqrt(len(_r)), color="gray", ls=":")
    _a1.axhline(-1.96 / np.sqrt(len(_r)), color="gray", ls=":")
    _a1.set_title("naissances : autocorrélations du résidu")
    _a2.plot(_f[1:], _p[1:])
    _a2.axvline(_pic, color="C3", ls="--", lw=0.8)
    _a2.set_xlabel("fréquence (cycles par an)")
    _a2.set_title(f"taches solaires : périodogramme (pic : {1 / _pic:.1f} ans)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Chapitre 2 : les modèles ARMA

    Les processus ARMA combinent une partie autorégressive (la valeur présente
    dépend des valeurs passées) et une moyenne mobile (elle dépend des chocs
    passés). En 1927, Udny Yule a introduit le modèle autorégressif précisément
    pour les taches solaires : un AR(2),
    $X_t = \phi_1 X_{t-1} + \phi_2 X_{t-2} + \varepsilon_t$, engendre des
    **pseudo-cycles** lorsque les racines du polynôme $1 - \phi_1 z - \phi_2 z^2$
    sont complexes, c'est-à-dire lorsque $\phi_1^2 + 4\phi_2 < 0$. Leur période
    est $2\pi/\omega_0$, avec $\cos\omega_0 = \phi_1 / (2\sqrt{-\phi_2})$.
    """)
    return


@app.cell
def _(mo):
    phi1 = mo.ui.slider(-1.9, 1.9, step=0.05, value=1.35, label=r"$\phi_1$", show_value=True)
    phi2 = mo.ui.slider(-0.95, 0.95, step=0.05, value=-0.7, label=r"$\phi_2$", show_value=True)
    mo.hstack([phi1, phi2], justify="start", gap=2)
    return phi1, phi2


@app.cell
def _(mo, np, phi1, phi2, plt):
    _p1, _p2 = phi1.value, phi2.value
    _stationnaire = (_p1 + _p2 < 1) and (_p2 - _p1 < 1) and (abs(_p2) < 1)
    if _p1**2 + 4 * _p2 < 0:
        _w0 = np.arccos(_p1 / (2 * np.sqrt(-_p2)))
        _texte = f"racines complexes : pseudo-période de {2 * np.pi / _w0:.1f} périodes"
    else:
        _texte = "racines réelles : pas de pseudo-cycle"
    if not _stationnaire:
        _texte = "hors du triangle de stationnarité : le processus explose ou a une racine unitaire"
    _rng = np.random.default_rng(2)
    _T = 200
    _e = _rng.standard_normal(_T)
    _x = np.zeros(_T)
    for _t in range(2, _T):
        _x[_t] = _p1 * _x[_t - 1] + _p2 * _x[_t - 2] + _e[_t]
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [2, 1]})
    _a1.plot(_x, lw=0.8)
    _a1.set_title("une trajectoire")
    if _stationnaire:
        _rho = np.ones(31)
        _rho[1] = _p1 / (1 - _p2)
        for _h in range(2, 31):
            _rho[_h] = _p1 * _rho[_h - 1] + _p2 * _rho[_h - 2]
        _a2.bar(np.arange(31), _rho, width=0.4)
        _a2.set_title(r"autocorrélations $\rho(h)$")
    _fig.tight_layout()
    mo.vstack([mo.md(f"**{_texte}.**"), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Le chapitre 2 calcule les autocovariances de ces processus, par exemple
    avec les équations de Yule-Walker, et construit les **prévisions** optimales
    et leurs intervalles de confiance. Il reste à choisir le modèle et à
    estimer ses paramètres sur les données : c'est le chapitre 3.

    ### Chapitre 3 : estimer, choisir et valider un modèle

    On estime les paramètres d'un AR($p$) sur les taches solaires annuelles par
    **maximum de vraisemblance**. Les critères d'information AIC et BIC
    arbitrent entre la qualité de l'ajustement et le nombre de paramètres. Le
    test de Ljung-Box vérifie que les résidus du modèle retenu ne sont plus
    autocorrélés. Choisissez l'ordre $p$ :
    """)
    return


@app.cell
def _(ARIMA, pd, taches_a):
    _lignes = []
    for _p in range(1, 13):
        _res = ARIMA(taches_a.to_numpy(), order=(_p, 0, 0), trend="c").fit()
        _lignes.append({"p": _p, "AIC": round(_res.aic, 1), "BIC": round(_res.bic, 1)})
    criteres = pd.DataFrame(_lignes).set_index("p")
    return (criteres,)


@app.cell
def _(criteres, mo):
    ordre = mo.ui.slider(1, 12, value=int(criteres["BIC"].idxmin()), label="ordre $p$", show_value=True)
    ordre
    return (ordre,)


@app.cell
def _(ARIMA, acorr_ljungbox, criteres, mo, np, ordre, plt, taches_a):
    _p = ordre.value
    _res = ARIMA(taches_a.to_numpy(), order=(_p, 0, 0), trend="c").fit()
    _phis = _res.arparams
    _racines = np.roots(np.r_[1, -_phis])          # inverses des racines de phi(z)
    _complexes = _racines[np.abs(_racines.imag) > 1e-8]
    if len(_complexes):
        _dominante = _complexes[np.argmax(np.abs(_complexes))]
        _cycle = f"{2 * np.pi / abs(np.angle(_dominante)):.1f} ans"
    else:
        _cycle = "aucune (racines réelles)"
    _lb = acorr_ljungbox(_res.resid, lags=[20], model_df=_p)
    _annees = taches_a.index.to_numpy()
    _prev = _res.get_forecast(20)
    _horizon = np.arange(_annees[-1] + 1, _annees[-1] + 21)
    _ic = _prev.conf_int(alpha=0.05)
    _fig, _ax = plt.subplots()
    _ax.plot(_annees[-120:], taches_a.to_numpy()[-120:], lw=1, label="observé")
    _ax.plot(_horizon, _prev.predicted_mean, "C3", lw=1.2, label="prévision")
    _ax.fill_between(_horizon, _ic[:, 0], _ic[:, 1], color="C3", alpha=0.15, label="intervalle à 95 %")
    _ax.legend(loc="upper left", fontsize=8)
    _ax.set_title(f"AR({_p}) : taches solaires annuelles et prévisions")
    _coefs = ", ".join(rf"$\hat\phi_{{{_i + 1}}} = {_v:.2f}$" for _i, _v in enumerate(_phis))
    _entete = "| $p$ | " + " | ".join(str(_k) for _k in criteres.index) + " |"
    _regle = "|---" * (len(criteres) + 1) + "|"
    def _ligne(_nom):
        _min = criteres[_nom].idxmin()
        return f"| {_nom} | " + " | ".join(
            (f"**{_v:.0f}**" if _k == _min else f"{_v:.0f}") for _k, _v in criteres[_nom].items()
        ) + " |"
    mo.vstack([
        mo.md(
            f"**AR({_p})** : {_coefs}. "
            f"Pseudo-période dominante : {_cycle}. "
            f"Ljung-Box sur 20 retards : $Q = {_lb['lb_stat'].iloc[0]:.1f}$, "
            f"p-value ${_lb['lb_pvalue'].iloc[0]:.3f}$."
        ),
        _fig,
        mo.md("Critères d'information (le minimum est en gras) :\n\n"
              + "\n".join([_entete, _regle, _ligne("AIC"), _ligne("BIC")])),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    L'AR(2) de Yule retrouve déjà la pseudo-période d'environ onze ans, mais
    ses résidus restent autocorrélés : le test de Ljung-Box rejette. Les deux
    critères d'information retiennent un AR(9), qui remonte à peu près un
    cycle dans le passé. Même alors, l'ajustement n'est pas parfait : les
    cycles solaires montent plus vite qu'ils ne descendent, une asymétrie
    qu'aucun modèle linéaire ne reproduit. Les prévisions convergent vers la
    moyenne de la série, et leur intervalle de confiance s'élargit avec
    l'horizon ; il descend même sous zéro, car un modèle linéaire gaussien
    ignore que le nombre de taches est positif.

    ### Chapitre 4 : modèles état-mesure et filtre de Kalman

    Certaines grandeurs ne sont pas observées directement : la tendance d'une
    série, un niveau « fondamental » brouillé par du bruit. Le modèle à
    **niveau local** écrit l'observation comme un niveau inobservé $\mu_t$, qui
    suit une marche aléatoire, plus un bruit :
    $y_t = \mu_t + \varepsilon_t$, $\mu_t = \mu_{t-1} + \eta_t$. Le **filtre de
    Kalman** estime $\mu_t$ avec les observations passées, le **lisseur** avec
    tout l'échantillon. Appliqué à l'âge au décès des souverains anglais, le
    modèle permet de se demander si la longévité des souverains a changé au
    fil des siècles. Le rapport signal sur bruit
    $q = \sigma_\eta^2/\sigma_\varepsilon^2$ règle la souplesse du niveau :
    """)
    return


@app.cell
def _(mo):
    log_q = mo.ui.slider(-3, 1, step=0.1, value=-1.5, label=r"$\log_{10} q$", show_value=True)
    log_q
    return (log_q,)


@app.cell
def _(UnobservedComponents, log_q, mo, np, plt, rois):
    _y = rois["age"].to_numpy(dtype=float)
    _mod = UnobservedComponents(_y, "local level")
    _mv = _mod.fit(disp=False)
    _s2e, _s2n = _mv.params
    _q = 10 ** log_q.value
    _res = _mod.smooth([_s2e, _s2e * _q])
    _fig, _ax = plt.subplots()
    _ax.plot(rois["rang"], _y, "o", ms=3, color="gray", label="âge au décès")
    _ax.plot(rois["rang"], _res.filtered_state[0], lw=1, label="niveau filtré $a_{t|t}$")
    _ax.plot(rois["rang"], _res.smoothed_state[0], lw=1.8, label="niveau lissé $a_{t|T}$")
    _ax.set_xlabel("rang du souverain")
    _ax.legend(fontsize=8)
    mo.vstack([
        mo.md(
            f"Estimation par maximum de vraisemblance : "
            f"$\\hat q = {_s2n / _s2e:.3f}$ ($\\log_{{10}}\\hat q = {np.log10(max(_s2n / _s2e, 1e-12)):.1f}$)."
        ),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Quand $q$ est petit, le niveau varie peu et le lisseur fait la moyenne de
    nombreuses observations ; quand $q$ est grand, il suit chaque observation.
    Le filtre, qui n'utilise que le passé, réagit avec retard. Le chapitre 4
    montre que les modèles ARMA s'écrivent aussi sous cette forme, et que le
    filtre de Kalman fournit leur vraisemblance exacte.

    ### Chapitre 5 : séries non stationnaires

    Le logarithme du PIB n'est pas stationnaire : son niveau croît. Deux
    représentations s'opposent : une **tendance déterministe** autour de
    laquelle la série fluctue, ou une **tendance stochastique**, comme celle
    d'une marche aléatoire, où chaque choc a un effet permanent. Les **tests
    de racine unitaire** tranchent. Le test de Dickey-Fuller augmenté (ADF)
    prend la racine unitaire pour hypothèse nulle, et le test KPSS la
    stationnarité.
    """)
    return


@app.cell
def _(adfuller, croissance, kpss, log_pib, pd):
    def _tests(serie, regression):
        _adf = adfuller(serie, regression=regression, autolag="AIC")
        _kp = kpss(serie, regression=regression, nlags="auto")
        return {
            "ADF : statistique": round(_adf[0], 2),
            "ADF : valeur critique à 5 %": round(_adf[4]["5%"], 2),
            "KPSS : statistique": round(_kp[0], 3),
            "KPSS : valeur critique à 5 %": _kp[3]["5%"],
        }

    pd.DataFrame({
        "log du PIB (constante et tendance)": _tests(log_pib, "ct"),
        "taux de croissance (constante)": _tests(croissance, "c"),
    }).rename_axis("test")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pour le logarithme du PIB, l'ADF ne rejette pas la racine unitaire et le
    KPSS rejette la stationnarité autour d'une tendance : la série se comporte
    comme une série intégrée. Pour le taux de croissance, l'ADF rejette la
    racine unitaire et le KPSS ne rejette pas la stationnarité. Le chapitre 5 dérive les lois de ces statistiques, qui ne
    sont pas les lois usuelles : elles s'écrivent avec le mouvement brownien.

    Ces lois non standard ont une conséquence pratique : régresser une série
    intégrée sur une autre conduit à des **régressions fallacieuses**. Deux
    marches aléatoires *indépendantes* semblent liées. Le $R^2$ est souvent
    élevé, et le test de Student conclut le plus souvent à une relation
    significative. Tirez de nouvelles trajectoires :
    """)
    return


@app.cell
def _(mo):
    tirage = mo.ui.button(value=0, on_click=lambda n: n + 1, label="Nouveau tirage")
    tirage
    return (tirage,)


@app.cell
def _(mo, np, plt, tirage):
    _rng = np.random.default_rng(100 + tirage.value)
    _T = 200
    _x = np.cumsum(_rng.standard_normal(_T))
    _y = np.cumsum(_rng.standard_normal(_T))
    _X = np.column_stack([np.ones(_T), _x])
    _b, *_ = np.linalg.lstsq(_X, _y, rcond=None)
    _u = _y - _X @ _b
    _s2 = _u @ _u / (_T - 2)
    _t = _b[1] / np.sqrt(_s2 * np.linalg.inv(_X.T @ _X)[1, 1])
    _r2 = 1 - (_u @ _u) / np.sum((_y - _y.mean()) ** 2)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    _a1.plot(_x, label="$X_t$")
    _a1.plot(_y, label="$Y_t$")
    _a1.legend(fontsize=8)
    _a1.set_title("deux marches aléatoires indépendantes")
    _a2.plot(_x, _y, ".", ms=3)
    _a2.plot(np.sort(_x), _b[0] + _b[1] * np.sort(_x), "C3")
    _a2.set_xlabel("$X_t$")
    _a2.set_ylabel("$Y_t$")
    _a2.set_title(f"$R^2 = {_r2:.2f}$, $t = {_t:.1f}$")
    _fig.tight_layout()
    mo.vstack([
        mo.md(
            f"Régression de $Y_t$ sur une constante et $X_t$ : $\\hat b = {_b[1]:.2f}$, "
            f"statistique de Student ${_t:.1f}$ "
            f"({'rejet' if abs(_t) > 1.96 else 'non-rejet'} de $b = 0$ au seuil de 5 %, à tort ou à raison ?)."
        ),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Le chapitre 5 caractérise la loi limite de ce $R^2$ : elle ne dépend pas de
    la taille de l'échantillon, et sa médiane est d'environ 0,17. Il montre
    aussi dans quel cas une régression entre séries intégrées a un sens : quand
    elles sont **cointégrées**, c'est-à-dire liées par une relation de long
    terme, comme dans les modèles à correction d'erreur d'Engle et Granger.

    ## Pour aller plus loin

    La [fiche d'exercices](https://le-mans.adjemian.eu/séries-temporelles/fiche-exercices.pdf)
    et ses [éléments de correction](https://le-mans.adjemian.eu/séries-temporelles/correction-exercices.pdf)
    reprennent ces exemples. Les exercices sur ordinateur, signalés par une
    icône, ont leurs scripts Python dans le répertoire `scripts/exercices/` du
    [dépôt du cours](https://github.com/stepan-a/time-series).
    """)
    return


if __name__ == "__main__":
    app.run()
