"""Document cosine similarity and feature-vs-feature correlation heatmap tools."""

from typing import Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.tools import tool
from sklearn.metrics.pairwise import cosine_similarity


def make_tools(session: Any) -> List[Any]:
    @tool
    def cosine_similarity_tool(doc_idx_1: int, doc_idx_2: int) -> Dict[str, Any]:
        """Compute cosine similarity between two documents in session.feature_matrix using raw counts.

        Args:
            doc_idx_1: Row index of the first document in the DTM.
            doc_idx_2: Row index of the second document in the DTM.

        Returns:
            Dict containing result_id, doc_idx_1, doc_idx_2, and cosine_similarity.
        """
        if session.feature_matrix is None:
            return {"error": "Document-Term Matrix not built. Call build_dtm_tool first."}

        n_docs = session.feature_matrix.shape[0]
        if not (0 <= doc_idx_1 < n_docs) or not (0 <= doc_idx_2 < n_docs):
            return {"error": f"Document indices must be between 0 and {n_docs - 1}."}

        v1 = session.feature_matrix[doc_idx_1].toarray()
        v2 = session.feature_matrix[doc_idx_2].toarray()

        if np.linalg.norm(v1) == 0.0 or np.linalg.norm(v2) == 0.0:
            sim = 0.0
        else:
            sim = float(cosine_similarity(v1, v2)[0, 0])

        result_id = session.next_result_id("cosine_similarity")
        summary = {
            "result_id": result_id,
            "doc_idx_1": int(doc_idx_1),
            "doc_idx_2": int(doc_idx_2),
            "cosine_similarity": round(sim, 6),
        }
        session.store_result(
            "cosine_similarity_tool",
            {"doc_idx_1": doc_idx_1, "doc_idx_2": doc_idx_2},
            summary,
        )
        return summary

    @tool
    def feature_correlation_matrix_tool(top_n: int = 20) -> Dict[str, Any]:
        """Compute Pearson correlation matrix across the top-N terms by variance and plot a heatmap.

        Args:
            top_n: Number of highest-variance terms to include (default 20).

        Returns:
            Dict containing result_id, terms, and correlation_matrix.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"error": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix.toarray().astype(float)
        terms = list(session.feature_names)

        variances = np.var(X, axis=0, ddof=0)
        k = min(int(top_n), len(terms))
        top_indices = np.argsort(-variances)[:k]

        selected_terms = [terms[i] for i in top_indices]
        X_sub = X[:, top_indices]

        if k == 1:
            corr_matrix = np.array([[1.0]])
        else:
            corr_matrix = np.corrcoef(X_sub, rowvar=False)
            corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

        fig, ax = plt.subplots(figsize=(max(6, k * 0.6), max(5, k * 0.5)))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            xticklabels=selected_terms,
            yticklabels=selected_terms,
            ax=ax,
        )
        ax.set_title(f"Top-{k} Variance Terms Feature Correlation Heatmap")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.close(fig)
        session.pending_figure = fig

        result_id = session.next_result_id("feature_corr")
        summary = {
            "result_id": result_id,
            "terms": selected_terms,
            "correlation_matrix": np.round(corr_matrix, 4).tolist(),
        }
        session.store_result("feature_correlation_matrix_tool", {"top_n": top_n}, summary)
        return summary

    return [cosine_similarity_tool, feature_correlation_matrix_tool]
