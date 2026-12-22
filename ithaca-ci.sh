#!/bin/bash
set -e

TARGET="/puck/www/le-mans.adjemian.eu/séries-temporelles"

# Le hook post-receive hérite de GIT_DIR=. (relatif à .git/) puis se place dans
# l'arbre de travail : ce GIT_DIR ne désigne alors plus le dépôt. Sans lui, git
# retrouve .git/ par remontée depuis n'importe quel sous-répertoire (le
# préambule des chapitres appelle git rev-parse).
unset GIT_DIR GIT_WORK_TREE

# --- Build ---------------------------------------------------------------
make

# Page d'introduction : notebook marimo exporté en WebAssembly. marimo et uv
# (dont l'export a besoin) sont installés dans ~/.venvs/marimo, Debian
# refusant pip install --user.
PATH="$HOME/.venvs/marimo/bin:$PATH" make -C introduction

# --- Déploiement des PDF ---------------------------------------------------
install -d -m 0775 "$TARGET"
install -d -m 0775 "$TARGET/examens"

cp cours/chapitre-1.pdf "$TARGET/"
cp cours/chapitre-2.pdf "$TARGET/"
cp cours/chapitre-3.pdf "$TARGET/"
cp cours/chapitre-4.pdf "$TARGET/"
cp cours/chapitre-5.pdf "$TARGET/"

cp td/fiche-exercices.pdf "$TARGET/"
cp td/correction-exercices.pdf "$TARGET/"

# Remplace la page et ses fichiers ; les autres documents du répertoire
# (mco-mc/, mco.pdf, mv.pdf) restent en place.
install -d -m 0775 "$TARGET/introduction"
cp -r introduction/build/. "$TARGET/introduction/"

# Sujets commités avant l'épreuve : construits, mais pas mis en ligne. Indiquer
# le nom sans extension (p. ex. « partiel-05-2027 ») et vider cette liste une
# fois l'épreuve passée.
DS_EMBARGO=""

for pdf in ds/*.pdf; do
  f=$(basename "$pdf" .pdf)
  case " $DS_EMBARGO " in
    *" $f "*) echo "Sous embargo, non publié : $pdf" ;;
    *) cp "$pdf" "$TARGET/examens/" ;;
  esac
done

echo "Déployé sur $TARGET"
