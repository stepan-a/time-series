ROOT_PATH = .

all: 1/td.pdf 2/td.pdf fiche-exercices.pdf correction-exercices.pdf

1/td.pdf: 1/td.tex
	$(MAKE) -C $(ROOT_PATH)/1

2/td.pdf: 2/td.tex
	$(MAKE) -C $(ROOT_PATH)/2

fiche-exercices.pdf: fiche-exercices.tex notations.tex
	@rubber --src-specials --unsafe --pdf fiche-exercices
	@rubber --clean fiche-exercices

correction-exercices.pdf: correction-exercices.tex notations.tex
	@rubber --src-specials --unsafe --pdf correction-exercices
	@rubber --clean correction-exercices

clean-all:
	rm -f 1/td.pdf 2/td.pdf fiche-exercices.pdf correction-exercices.pdf

.PHONY: all clean-all
