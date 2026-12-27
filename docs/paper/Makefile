.PHONY: all clean figures

all: remus_jax_technical_report.pdf

figures:
	python3 generate_figures.py

remus_jax_technical_report.pdf: remus_jax_technical_report.tex references.bib figures/fig1_scaling_benchmark.pdf
	xelatex -interaction=nonstopmode remus_jax_technical_report.tex
	bibtex remus_jax_technical_report
	xelatex -interaction=nonstopmode remus_jax_technical_report.tex
	xelatex -interaction=nonstopmode remus_jax_technical_report.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz
