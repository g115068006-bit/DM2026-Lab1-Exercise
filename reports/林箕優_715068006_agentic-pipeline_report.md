# Agentic Pipeline Lab 1 Report

**Student:** 林箕優 (71506806)

First, the dataset was loaded using `load_dataset`, producing `load_dataset_1` with a total of 2,257 documents across four 20 Newsgroups categories (`soc.religion.christian`: 599, `sci.med`: 594, `comp.graphics`: 584, and `alt.atheism`: 480). As illustrated in the exploratory visualizations (`林箕優_agentic-pipeline_plot_describe_data_2.png` and `林箕優_agentic-pipeline_plot_describe_data_3.png`), the class distribution is relatively balanced across the four topics, establishing a clean baseline for downstream text representation.

Second, a Document-Term Matrix (DTM) was constructed from `load_dataset_1` via `build_dtm_tool`, stored as `build_dtm_2`. This matrix spans 2,257 documents and 35,788 unique vocabulary terms with 365,886 non-zero entries out of 80,773,516 total elements, resulting in a high sparsity of 99.547% as visualized in `林箕優_agentic-pipeline_plot_dtm_heatmap_3.png`.

Third, unsupervised dimensionality reduction was performed by applying `variance_filter` with a threshold of `> 0.01` to `build_dtm_2`, generating `variance_filter_3` (with intermediate filtering behavior also captured in `林箕優_agentic-pipeline_plot_turn6.png`). This step removed 30,434 low-variance noise terms and retained 5,354 informative terms (14.96% of the original vocabulary).

Finally, supervised feature selection was executed via `pearson_filter_tool` on `variance_filter_3` targeting the `sci.med` class with a correlation threshold of `r > 0.15`, stored as `pearson_filter_4`. This reduced the feature space from 5,354 terms down to 57 high-signal terms, where top-correlated tokens include both domain-specific medical vocabulary (`medicine`: 0.2633, `treatment`: 0.2353) and recurring `sci.med` header/signature tokens (`pitt`: 0.3795, `gordon`: 0.3552, `geb`: 0.3447, `banks`: 0.3444, `n3jxp`: 0.3208).