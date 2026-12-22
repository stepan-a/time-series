ROOT_PATH = .

all: fiche-exercices.pdf correction-exercices.pdf

fiche-exercices.pdf: fiche-exercices.tex notations.tex
	@rubber --src-specials --unsafe --pdf fiche-exercices
	@rubber --clean fiche-exercices

correction-exercices.pdf: correction-exercices.tex notations.tex
	@rubber --src-specials --unsafe --pdf correction-exercices
	@rubber --clean correction-exercices

clean-all:
	rm -f fiche-exercices.pdf correction-exercices.pdf

.PHONY: all clean-all
