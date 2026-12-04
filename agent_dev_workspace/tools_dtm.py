from typing import List, Optional, Union
import numpy as np
from langchain_core.tools import tool
from sklearn.feature_extraction.text import CountVectorizer


def make_tools(session):
    @tool
    def build_dtm_tool(
        ngram_range: List[int] = [1, 1],
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        stop_words: Optional[str] = None,
    ) -> dict:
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

        session.store_result("build_dtm_tool", locals(), summary)
        return summary

    return [build_dtm_tool]
