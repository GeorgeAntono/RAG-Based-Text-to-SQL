# Experiment source

**Code author** Georgios Antonopoulos. Original dependency and attribution comments are retained.

The [inventory](inventory.csv) identifies each selected file by project, path and SHA-256. The Thesis working tree was based on commit `1ee2770c219c25784140d23db3e35e5b6edea003`. These are working-tree copies, including the local repair transition code. SQLMonitor is pinned by file hash. This directory is a source snapshot for inspection. The supported offline entry point is [reproduce.py](../reproduce.py).

| Stage | Selected implementation |
| --- | --- |
| Schema and indexes | Thesis/document_loader, vectordb_population, docaugmention, embedding_function and vector_store. The embedding adapter retains its historical Milvus filename. The experiment index is FAISS. |
| SQL generation | Thesis/pipelines/rag_pipeline_faiss.py, docrag_pipeline.py and rag_fusion_pipeline.py, plus prompts, model client, utilities, split settings and embedding cache code. The six registry keys map in order to Naive, DOCRAG, Context, Entity, Both and Fusion. Fusion uses the combined documentation index. |
| Retrieval classification | The three Thesis/truncation_* fixed-cutoff pipelines, error_classification, SQL extraction and schema matching. |
| Repair | Thesis/error_repair_methodologies/dinsql.py, scriptsmith.py and risr.py. The final RIR traces contain initial execution, cross-database checks, sliding-window attempts and feedback correction. The execution recheck, changed-ID filter and repair transition modules lead to classified outputs. SQLMonitor/analysis/reclassify_repair_errors.py refines the labels. |
| Prediction benchmark | Thesis/analysis/disambiguation/disambiguation_journal_paper.py and the imported helper. The package's disambiguation.py retains the two scoring functions and extractor from Thesis/error_repair/sql_extraction.py, removes debug output and memoizes parsing of the fixed schema. evaluate_db.py selects the journal inputs explicitly. |
| Reporting | SQLMonitor/analysis contains the original comparison, repair, H-error, MRR and statistical routines, with their local utility dependencies. The package runner uses explicit file paths and a common cohort. |

The three retrieval diagnostic writers retain full precision for reciprocal ranks. Fusion takes its rank from the full fused list. The offline runner calculates scores directly from the saved rankings as described in [Methods and data provenance](../AUDIT.md).

The three modules in [SQLMonitor/analysis/mcnemar](SQLMonitor/analysis/mcnemar/) were copied from SQLMonitor at `c3e779101ee5702f39d64db356cf0711158226cb`. With `--figures`, [repair_analysis.py](../repair_analysis.py) imports the original tests, plotting functions and LaTeX helpers with environment-file loading disabled. It uses the manifest-selected refined exports in place of SQLMonitor's timestamp-based search for classified files. It reproduces the repair outputs of the Critical Difference page without requiring Streamlit.

## Scope of the snapshot

The final exports establish the observed results. They do not establish an exact commit and shell command for every model call or preprocessing step. The snapshot includes the corresponding implementation and its direct and transitive local imports. The alternative corrective and trace replay runners, exploratory notebooks, obsolete experiments, dashboard pages and duplicate data dumps are excluded.

The historical generation workflow needs Spider files, documentation, a FAISS store, thenlper/gte-large, a Gemini 2.5 Flash client and credentials. It was not run during replication. The current Fusion entry point imports `gold_err_idx`, which the checked-out gold module defines only for BIRD DEV. The full Spider exports include all 1,986 post-flight questions. Applying a gold filter at generation would change those inputs. The original source is preserved as found.

The schema loader imports a BIRD initializer even for Spider. Some original scripts start work on import, choose files by timestamp, rewrite the active split in an environment file or rebuild indexes. Use the top-level offline runner for reproduction. It bypasses those paths and never contacts the model.
