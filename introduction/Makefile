# Page d'introduction du cours : notebook marimo exporté en WebAssembly.
#
# make          exporte le notebook dans build/ (à servir par HTTP : la page
#               exécute Python dans le navigateur avec Pyodide) ;
# make donnees  met à jour les copies des données dans public/ ;
# make clean    efface build/.

MARIMO ?= marimo

build/index.html: introduction.py $(wildcard public/*.csv)
	$(MARIMO) export html-wasm introduction.py -o build --mode run --show-code -f
	@rm -f build/CLAUDE.md

donnees:
	python3 telecharger.py

clean:
	rm -rf build

.PHONY: donnees clean
