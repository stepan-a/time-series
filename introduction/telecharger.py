"""Met à jour les copies des données utilisées par le notebook d'introduction.

Le notebook introduction.py s'exécute dans le navigateur (export WebAssembly),
qui ne peut pas interroger directement les sites des fournisseurs de données.
Il lit donc des copies versionnées dans public/. Ce script les régénère :

  - public/taches-solaires-mensuelles.csv et public/taches-solaires-annuelles.csv :
    nombre de taches solaires (version 2.0) du WDC-SILSO, Observatoire royal de
    Belgique (https://www.sidc.be/SILSO/) ; les valeurs manquantes (codées -1)
    sont laissées vides ;
  - public/pib-france.csv : PIB de la France en volume, indice base 100 en 2020,
    corrigé des variations saisonnières et des jours ouvrables (Eurostat,
    namq_10_gdp), téléchargé avec l'API de DBnomics (https://db.nomics.world/).

Les deux autres fichiers de public/ ne sont pas régénérés : ils proviennent
de la Time Series Data Library de Rob Hyndman, dont le site n'est plus
accessible sans navigateur, et nous les avons extraits de sa copie distribuée
avec le paquet R tsdl (https://github.com/FinYang/tsdl) :

  - public/rois-angleterre.csv : âge au décès des rois et reines d'Angleterre
    depuis Guillaume le Conquérant (McNeill, « Interactive Data Analysis ») ;
  - public/naissances-new-york.csv : naissances mensuelles à New York, janvier
    1946 à décembre 1959 (échelle inconnue).

Usage : python3 telecharger.py (depuis le répertoire introduction/).
Dépendances : bibliothèque standard seulement.
"""

import csv
import json
import pathlib
import urllib.request

PUBLIC = pathlib.Path(__file__).resolve().parent / "public"
AGENT = {"User-Agent": "series-temporelles-introduction"}

SILSO = "https://www.sidc.be/SILSO/DATA/"
DBNOMICS = (
    "https://api.db.nomics.world/v22/series/Eurostat/namq_10_gdp/"
    "Q.CLV_I20.SCA.B1GQ.FR?observations=1&format=json"
)


def lire(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        return r.read().decode("utf-8")


def ecrire(nom, entete, lignes):
    with open(PUBLIC / nom, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(entete)
        w.writerows(lignes)
    print(f"{nom} : {len(lignes)} observations")


def valeur(x):
    """Les valeurs manquantes sont codées -1 par le SILSO."""
    return "" if float(x) < 0 else x.strip()


def taches_solaires():
    # Fichier mensuel : année ; mois ; date décimale ; moyenne ; écart type ;
    # nombre d'observations ; indicateur provisoire.
    lignes = []
    for ligne in lire(SILSO + "SN_m_tot_V2.0.csv").splitlines():
        c = ligne.split(";")
        lignes.append([f"{int(c[0])}-{int(c[1]):02d}", valeur(c[3])])
    ecrire("taches-solaires-mensuelles.csv", ["date", "taches"], lignes)
    # Fichier annuel : année (milieu, p. ex. 1700.5) ; moyenne ; écart type ; ...
    lignes = []
    for ligne in lire(SILSO + "SN_y_tot_V2.0.csv").splitlines():
        c = ligne.split(";")
        lignes.append([int(float(c[0])), valeur(c[1])])
    ecrire("taches-solaires-annuelles.csv", ["annee", "taches"], lignes)


def pib():
    serie = json.loads(lire(DBNOMICS))["series"]["docs"][0]
    lignes = [
        [periode, v]
        for periode, v in zip(serie["period"], serie["value"])
        if v not in (None, "NA")
    ]
    ecrire("pib-france.csv", ["trimestre", "pib"], lignes)


if __name__ == "__main__":
    taches_solaires()
    pib()
