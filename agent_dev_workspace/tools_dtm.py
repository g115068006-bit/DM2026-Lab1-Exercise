from typing import List, Optional, Union, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.tools import tool
from sklearn.feature_extraction.text import CountVectorizer


def make_tools(session: Any) -> List[Any]:
    @tool
    def build_dtm_tool(
        ngram_range: List[int] = [1, 1],
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        stop_words: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a Document-Term Matrix (DTM) from the loaded dataset.

        Args:
            ngram_range: Lower and upper boundary of range of n-values for
              n-grams. Given as a 2-element list [min_n, max_n].
            min_df: Minimum document frequency threshold (integer count or
              float proportion).
            max_df: Maximum document frequency threshold (integer count or
              float proportion).
            stop_words: String naming a stop-word list (e.g. 'english') or None.

        Returns:
            Dict containing result_id, n_documents, vocabulary_size,
            non_zero, total_elements, and sparsity_pct.
        """
        if session.dataframe is None or len(session.dataframe) == 0:
            return {
                "status": "error",
                "message": "No dataset loaded. Call load_dataset_tool first.",
            }

        texts = session.dataframe["text"].fillna("").astype(str).tolist()

        ngram_tuple = tuple(ngram_range) if ngram_range else (1, 1)

        vectorizer = CountVectorizer(
            ngram_range=ngram_tuple,
            min_df=min_df,
            max_df=max_df,
            stop_words=stop_words,
        )

        X = vectorizer.fit_transform(texts)
        feature_names = list(vectorizer.get_feature_names_out())

        session.feature_matrix = X
        session.feature_names = feature_names
        session.artifacts["count_vectorizer"] = vectorizer

        if "category_name" in session.dataframe.columns:
            session.set_labels(session.dataframe["category_name"].values)
        elif "category" in session.dataframe.columns:
            session.set_labels(session.dataframe["category"].values)

        n_rows, n_cols = X.shape
        non_zero = int(X.nnz)
        total_elements = int(n_rows * n_cols)
        sparsity_pct = (
            float(100.0 * (1.0 - (non_zero / total_elements)))
            if total_elements > 0
            else 0.0
        )

        result_id = session.next_result_id("build_dtm")
        summary = {
            "result_id": result_id,
            "n_documents": n_rows,
            "vocabulary_size": n_cols,
            "non_zero": non_zero,
            "total_elements": total_elements,
            "sparsity_pct": round(sparsity_pct, 4),
        }

        session.store_result("build_dtm_tool", {"ngram_range": ngram_range, "min_df": min_df, "max_df": max_df, "stop_words": stop_words}, summary)
        return summary

    @tool
    def term_frequency_tool() -> Dict[str, Any]:
        """Aggregate term frequencies across all documents in session.feature_matrix.

        Returns:
            Dict containing term frequencies across the entire Document-Term Matrix.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"error": "Document-Term Matrix not built. Call build_dtm_tool first."}

        # Sum term counts across all rows
        counts = np.asarray(session.feature_matrix.sum(axis=0)).ravel()
        term_counts = {term: int(count) for term, count in zip(session.feature_names, counts)}

        summary = {
            "result_id": session.next_result_id("term_frequency"),
            "n_terms": len(term_counts),
            "term_frequencies": term_counts,
        }
        session.store_result("term_frequency_tool", {}, summary)
        return summary

    @tool
    def dtm_heatmap_tool(n_terms: int = 20, n_documents: int = 20) -> Dict[str, Any]:
        """Generate a heatmap visualization for a positional slice of the Document-Term Matrix.

        Args:
            n_terms: Number of terms (columns) to slice from the DTM (default 20).
            n_documents: Number of documents (rows) to slice from the DTM (default 20).

        Returns:
            Dict containing sliced matrix as nested list, terms included, and document indices.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"error": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix
        terms = session.feature_names

        max_docs = min(n_documents, X.shape[0])
        max_terms = min(n_terms, X.shape[1])

        matrix_slice = X[:max_docs, :max_terms].toarray()
        sliced_terms = terms[:max_terms]
        doc_indices = list(range(max_docs))

        # Build Seaborn heatmap
        fig, ax = plt.subplots(figsize=(max(6, max_terms * 0.5), max(4, max_docs * 0.4)))
        sns.heatmap(
            matrix_slice,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            xticklabels=sliced_terms,
            yticklabels=doc_indices,
            ax=ax,
        )
        ax.set_title(f"DTM Heatmap (First {max_docs} Docs, First {max_terms} Terms)")
        ax.set_xlabel("Terms")
        ax.set_ylabel("Document Index")
        plt.tight_layout()
        session.pending_figure = fig

        summary = {
            "result_id": session.next_result_id("dtm_heatmap"),
            "n_documents": max_docs,
            "n_terms": max_terms,
            "terms": sliced_terms,
            "matrix_slice": matrix_slice.tolist(),
        }
        session.store_result("dtm_heatmap_tool", {"n_terms": n_terms, "n_documents": n_documents}, summary)
        return summary

    return [build_dtm_tool, term_frequency_tool, dtm_heatmap_tool]
