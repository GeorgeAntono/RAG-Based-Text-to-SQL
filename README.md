# RAG-Based Text-to-SQL: A Study on Retrieval and Repair Strategies

This package reproduces the analyses in Tables 1–13 and Figures 8–10 from saved Spider experiment outputs. It includes the observations, analysis scripts, expected results and selected source code for the retrieval and repair pipelines.

The analysis runs offline with Python 3.12. It uses recorded model responses and execution outcomes. It requires no API credentials, model downloads, database installation or environment files. See [Methods and data provenance](AUDIT.md) for the sample definitions and [Experiment source](source/README.md) for the scope of the historical code.

## Reproduce the results

Extract the ZIP to a short path, such as `C:\t2sql` on Windows. Open a terminal in the extracted `replication` folder. Use a fresh Python 3.12 environment. Install the dependencies once, then run the checks and generate a separate set of results.

```sh
python -m pip install -r requirements.txt
python verify.py --figures
python reproduce.py --out my-results --figures
```

The full run generates all 13 tables, the three numbered figures, a supplementary repair plot and the statistical and diagnostic files. The dependency versions in [requirements.txt](requirements.txt) were tested with Python 3.12.10 on Windows.

For a standard-library-only run, use the commands below. This run generates Tables 1–10 and 12–13, the paired observations and the supplementary database predictions. Table 11, the diagrams and the additional statistical tests require `--figures`.

```sh
python verify.py
python reproduce.py --out my-results
```

[verify.py](verify.py) checks the SHA-256 manifest and regenerates results in a temporary directory. It compares numerical outputs, table contents and diagnostic records against [results/](results/). The full check also verifies the output filenames and statistical groupings. PDF rendering can vary across environments, so regenerated PDFs are not compared byte for byte.

## Find a table or figure

| Paper item | Results | Contents |
| --- | --- | --- |
| Tables 1–3 | [1](results/table01.csv), [2](results/table02.csv), [3](results/table03.csv) | Table counts per query, Naive RAG false positives and illustrative failures |
| Tables 4–5 | [4](results/table04.csv), [5](results/table05.csv) | Naive RAG performance and H1–H4 breakdown |
| Tables 6–7 | [6](results/table06.csv), [7](results/table07.csv), [LaTeX](results/tables06-07.tex) | Paired McNemar tests for retrieval and execution |
| Tables 8–9 | [8](results/table08.csv), [9](results/table09.csv), [LaTeX](results/tables08-09.tex) | Performance by split and H-error diagnostics |
| Table 10 | [CSV](results/table10.csv), [LaTeX](results/table10.tex) | Mean reciprocal rank by pipeline and initial SQL outcome |
| Table 11 | [CSV](results/table11.csv), [LaTeX](results/table11.tex) | Pairwise repair comparisons, exact McNemar tests and Holm-adjusted probabilities |
| Table 12 | [CSV](results/table12.csv) | Repair success by pipeline and split |
| Table 13 | [CSV](results/table13.csv) | Repair success by pipeline, split and initial error type |
| Figures 8–9 | [Complete recall](results/fig-08-complete-recall.pdf), [execution accuracy](results/fig-09-execution-accuracy.pdf) | Retrieval pipeline success rates and Conover–Holm groups |
| Figure 10 | [Repair success](results/fig-10-repair-success.pdf) | Correction rates for SCR-Generic, FDR and RIR |

## Inspect the evidence

- [Input manifest](data/inputs.json) lists the 44 SQLMonitor files, their roles, row counts and checksums. [Source inventory](source/inventory.csv) identifies the selected implementation files.
- [Cohort](results/cohort.csv) records the inclusion decision for each question. [Recall](results/paired_recall.csv) and [execution](results/paired_execution.csv) contain the six pipelines' outcomes on the same 1,810 questions.
- [Repair observations](results/paired_repair.csv) contain four methods on 392 matched cases. [Mean ranks](results/repair_cd_average_ranks.csv), [Friedman test](results/repair_friedman_summary.csv) and the [pairwise plot](results/repair_pairwise_mcnemar.pdf) supplement Table 11.
- [Database disambiguation](results/disambiguation.csv) and [results by mode](results/by_mode.csv) report a separate diagnostic evaluation.

## How to cite

If you use this replication package, please cite the research article.

> Georgios Antonopoulos, Indika Kumara, Geert Monsieur, Georgios Manias, Damian Andrew Tamburri, and Willem-Jan van den Heuvel. *RAG-Based Text-to-SQL: A Study on Retrieval and Repair Strategies*.

The article is the preferred citation in [CITATION.cff](CITATION.cff).

