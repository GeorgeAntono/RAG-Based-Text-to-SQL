# Methods and data provenance

The offline analysis starts with saved SQLMonitor observations from six Spider pipelines. It reconstructs the evaluation samples, computes metrics and statistical tests, and evaluates database prediction from saved SQL. It uses the recorded execution outcomes. Generating new model responses and executing SQL against Spider are outside the offline workflow.

## Inputs and identifiers

The [input manifest](data/inputs.json) records the relative path, role, method, split, row count and SHA-256 digest of every input CSV. [inputs.py](inputs.py) validates these files and matches questions by `(split, idx)`. The same index in DEV and TEST identifies different questions.

| Files | Source | Use |
| ---: | --- | --- |
| 12 | Six pipelines on DEV and TEST, 8 June 2026 | SQL, ranked retrieval lists, execution outcomes and error labels. The two Naive RAG files include manual false-positive labels. |
| 2 | Naive RAG execution replays | Execution diagnostics for the Naive RAG analyses. The two reference decoding failures are absent. On shared keys the runner checks generated SQL, retrieval success, reciprocal rank and manual labels against the initial exports. |
| 30 | Refined repair exports from five documentation pipelines, two splits and three implementations | Initial and repaired SQL, execution outcomes and error categories. The DIN-SQL exports contain both self-correction prompts. |

[Source inventory](source/inventory.csv) records the project, path and checksum for each selected implementation file. [Experiment source](source/README.md) describes the model, indexing workflow and limits of the source snapshot.

## Retrieval samples

Tables 1–3 describe the 1,986 questions remaining after the exclusion of `flight_2`. Table 1 counts distinct names following `FROM` or `JOIN` in the reference SQL using the regular expression in [tables.py](tables.py). Table 2 counts 45 manually labelled false positives. Table 3 gives DEV examples 52, 84, 509 and 54.

Tables 4–9 and Figures 8–9 use the same questions across all six pipelines. Each row below gives the number remaining after that step.

| Selection | DEV | TEST | Total |
| --- | ---: | ---: | ---: |
| Spider questions | 1,034 | 1,032 | 2,066 |
| Exclude `flight_2` | 954 | 1,032 | 1,986 |
| Exclude known reference issues | 870 | 984 | 1,854 |
| Exclude remaining Naive RAG false positives from every pipeline | **862** | **948** | **1,810** |

The [reference exclusion list](data/gold_errors.json) contains 84 DEV and 48 TEST IDs, including the two `wta_1` reference decoding failures at DEV 455 and 456. DEV 936 also carries an FP-A1 label. The overlap leaves 8 DEV and 36 TEST additional false positives, for 176 distinct exclusions after removing `flight_2`. The [cohort ledger](results/cohort.csv) records both flags and final membership. Because the false-positive criterion depends on baseline outputs, the estimates apply to this selected population.

## Retrieval and execution measures

Execution accuracy is the proportion of rows classified as `No error`. Complete recall uses the recorded `retrieval_success` flag. Naive RAG requires all gold database–table pairs in the five-table context. Its partial recall uses the recorded `recall_at_5` values. Documentation pipelines require the gold database in the generation context. Table 8 reports the mean number of distinct database IDs among the retrieved candidates. For Fusion, 18 is the maximum and the number of databases varies by question.

For Naive RAG, a retrieval failure with complete recall at rank 10 is H1. The remaining retrieval failures are H2. Documentation pipelines assign retrieval failures to H2 without a separate H1 test. H3 denotes retrieval–generation mismatch and H4 denotes cross-database mixing. Table 9 checks missing-table, missing-column and syntax diagnostics before result mismatches. Other diagnostics appear under Other.

### Mean reciprocal rank and Table 10

For each question, [inputs.py](inputs.py) finds the first relevant hit in `retrieved_topN`. A hit matches any gold database–table pair for Naive RAG and the gold database for documentation pipelines. Each question contributes the reciprocal of its first matching rank or zero if there is no hit. Means are rounded only for display. Fusion uses the full fused ranking, whose order can differ from the prompt. The runner recomputes these scores independently of the stored `mrr` and `db_mrr` columns.

Table 10 groups initial SQL outcomes separately for each pipeline. It starts with 1,810 Naive RAG questions and 1,854 questions per documentation pipeline, then excludes retrieval errors and cross-database mixing from the displayed groups. The [label file](data/table10_labels.csv) records 121 refinements keyed by method, split and question index. These were derived using `refine_initial_error_buckets` in the [SQLMonitor classifier](source/SQLMonitor/analysis/mrr_error_comparison_exporter.py), Spider SQLite databases, pandas 3.0.2 and sqlglot 25.21.1. All other labels come from the input exports. The runner calculates group sizes and means from the individual observations.

### Paired tests and Figures 8–9

Tables 6–7 use two-sided, continuity-corrected McNemar tests on paired binary outcomes. For each comparison, `left_only` and `right_only` count discordant questions. The tables report individual tests at the 0.05 level. The CSVs retain unrounded probabilities in `p_unrounded`.

For each metric, [figures.py](figures.py) uses a Friedman test with questions as blocks and Holm adjustment across the 15 pairwise Conover comparisons. Each group in Figures 8–9 contains methods for which every adjusted pairwise p-value exceeds 0.05. See the [Friedman results](results/friedman.csv) and the [recall](results/conover_holm_recall.csv) and [execution](results/conover_holm_execution.csv) matrices.

## Repair evaluation for Tables 11–13 and Figure 10

The repair sample excludes correct outputs, known reference errors and result mismatches. It is defined separately from the baseline false-positive filter. The 392 cases comprise 139 DEV and 253 TEST outputs from 161 distinct questions. Seven cases from four questions fall outside the shared retrieval sample. Each case is identified by pipeline, split and question index.

The repair exports use the 26 May 2026 classifications with subsequent label refinement. The runner checks each case against the generation export and requires all four methods to share the same initial SQL and error category. The [paired observations](results/paired_repair.csv) include SCR-Gentle and SCR-Generic (DIN-SQL), FDR (ScriptSmith) and RIR (RISR in the exports). [Table 12](results/table12.csv) groups outcomes by pipeline and split. [Table 13](results/table13.csv) further separates initial error categories.

[Table 11](results/table11.csv) compares SCR-Generic, FDR and RIR. SCR-Generic had the higher pooled correction rate of the two prompts. The Friedman test assigns average ranks to ties and treats each pipeline case as a block. For the three pairs, the reported chi-square includes a continuity correction. Two-sided exact McNemar probabilities use the binomial distribution of discordant cases, with Holm adjustment across the three tests. The CSV column `difference` gives the second method's rate minus the first method's rate. Multiply by 100 for percentage points.

The sensitivity analysis jointly flips the signs of all paired differences belonging to the same question across pipelines. The CSV reports these exact probabilities in `question_p` and applies Holm adjustment separately in `question_holm_p`. [Figure 10](results/fig-10-repair-success.pdf) labels SCR-Generic as SCR. All three adjusted pairwise differences are significant, so the diagram has no joining bars.

## Supplementary database disambiguation

[evaluate_db.py](evaluate_db.py) evaluates the ten documentation exports before the shared retrieval exclusions. It excludes 397 H-error outputs from 9,930 pipeline outputs. The two scoring modes each evaluate 9,533 eligible outputs against the [ordered schema catalog](data/catalog.json) of 19 DEV and 20 TEST databases. Catalog order resolves ties.

The [pooled results](results/disambiguation.csv) contain 19,066 mode-specific evaluations, including repeated questions across pipelines. Both modes agreed on every eligible output. The pooled accuracy of 18,998/19,066 (99.64%) is conditional on eligibility. It does not measure performance on excluded H-errors or success during the repair loop. [Predictions](results/predictions.csv) and [excluded outputs](results/excluded_h.csv) provide the individual records.
