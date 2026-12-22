TEXFILES := $(wildcard *.tex)
PDFS     := $(TEXFILES:.tex=.pdf)

all: $(PDFS)

%.pdf: %.tex series-temporelles.sty
	@rubber --src-specials --unsafe --pdf $<
	@rubber --clean $<

chapitre-5.pdf: $(wildcard donnees/chapitre-5-*.dat)

clean-all:
	@rm -f *.pdf

.PHONY: all
