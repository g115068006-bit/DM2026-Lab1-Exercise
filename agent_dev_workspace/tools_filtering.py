"""Tools for term filtering (variance, Pearson correlation, Spearman correlation)."""

from scipy.stats import spearmanr
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from langchain_core.tools import tool


def make_tools(session):
    """Factory function creating filtering tools bound to the given session."""

    @tool
    def variance_filter_tool(threshold: float = 0.0) -> Dict[str, Any]:
        """Filters terms from the document-term matrix whose population variance is below a given threshold.

        Calculates the population variance (ddof=0) for each term across all documents
        in session.feature_matrix. Terms with variance below `threshold` are flagged
        for removal, while terms with variance greater than or equal to `threshold` are kept.

        Args:
            threshold: Minimum population variance required to keep a term. Defaults to 0.0.

        Returns:
            Dict containing filtering summary (result_id, total_terms, kept_count,
            removed_count, threshold, kept_terms, removed_terms).
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {
                "error": "No document-term matrix found in session. Please run build_dtm_tool first."
            }

        dtm_dense = session.feature_matrix.toarray()
        variances = np.var(dtm_dense, axis=0, ddof=0)

        feature_names = list(session.feature_names)

        df_report = pd.DataFrame({
            "term": feature_names,
            "variance": variances
        }).sort_values(by="variance", ascending=False).reset_index(drop=True)

        kept_terms = []
        removed_terms = []
        for term, var in zip(feature_names, variances):
            if var >= threshold:
                kept_terms.append(term)
            else:
                removed_terms.append(term)

        session.artifacts["variance_filtered_terms"] = kept_terms

        result_id = session.next_result_id("variance_filter")
        summary = {
            "result_id": result_id,
            "threshold": float(threshold),
            "total_terms": len(feature_names),
            "kept_count": len(kept_terms),
            "removed_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
        }

        session.store_result(
            tool_name="variance_filter_tool",
            args={"threshold": threshold},
            summary=summary,
            full_report=df_report
        )

        return summary

    @tool
    def pearson_filter_tool(target_class: str, threshold: float = 0.0) -> Dict[str, Any]:
        """Computes Pearson correlation coefficient between term counts and a target class.

        Calculates the Pearson correlation coefficient between each term's column in
        session.feature_matrix and a one-vs-rest binary indicator vector for `target_class`
        in session.dataframe['category_name']. Terms with absolute Pearson correlation
        greater than or equal to `threshold` are kept.

        Args:
            target_class: The category name to correlate against (one-vs-rest).
            threshold: Minimum absolute correlation coefficient required to keep a term. Defaults to 0.0.

        Returns:
            Dict containing filtering summary (result_id, target_class, threshold,
            total_terms, kept_count, removed_count, correlations, kept_terms, removed_terms).
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {
                "error": "No document-term matrix found in session. Please run build_dtm_tool first."
            }

        if session.dataframe is None or "category_name" not in session.dataframe.columns:
            return {
                "error": "No loaded dataframe or category_name column found in session. Please run load_dataset_tool first."
            }

        labels = session.dataframe["category_name"].to_numpy()
        if target_class not in labels:
            return {
                "error": f"Target class '{target_class}' not found in dataframe category names."
            }

        # One-vs-rest binary indicator vector
        y_binary = (labels == target_class).astype(float)

        dtm_dense = session.feature_matrix.toarray()
        feature_names = list(session.feature_names)

        correlations = {}
        kept_terms = []
        removed_terms = []

        std_y = np.std(y_binary, ddof=0)

        for i, term in enumerate(feature_names):
            x = dtm_dense[:, i].astype(float)
            std_x = np.std(x, ddof=0)

            if std_x == 0 or std_y == 0:
                r = 0.0
            else:
                r = float(np.corrcoef(x, y_binary)[0, 1])
                if np.isnan(r):
                    r = 0.0

            correlations[term] = float(r)

            if abs(r) >= threshold:
                kept_terms.append(term)
            else:
                removed_terms.append(term)

        session.artifacts["pearson_filtered_terms"] = kept_terms

        df_report = pd.DataFrame({
            "term": feature_names,
            "pearson_r": [correlations[t] for t in feature_names]
        }).sort_values(by="pearson_r", ascending=False).reset_index(drop=True)

        result_id = session.next_result_id("pearson_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "threshold": float(threshold),
            "total_terms": len(feature_names),
            "kept_count": len(kept_terms),
            "removed_count": len(removed_terms),
            "correlations": correlations,
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
        }

        session.store_result(
            tool_name="pearson_filter_tool",
            args={"target_class": target_class, "threshold": threshold},
            summary=summary,
            full_report=df_report
        )

        return summary
    @tool
    def spearman_filter_tool(target_class: str, threshold: float = 0.0) -> Dict[str, Any]:
        """Computes Spearman rank correlation coefficient between term counts and a target class.

        Calculates the Spearman rank correlation coefficient between each term's column in
        session.feature_matrix and a one-vs-rest binary indicator vector for `target_class`
        in session.dataframe['category_name']. Terms with absolute Spearman correlation
        greater than or equal to `threshold` are kept.

        Args:
            target_class: The category name to correlate against (one-vs-rest).
            threshold: Minimum absolute Spearman correlation required to keep a term. Defaults to 0.0.

        Returns:
            Dict containing filtering summary (result_id, target_class, threshold,
            total_terms, kept_count, removed_count, correlations, kept_terms, removed_terms).
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {
                "error": "No document-term matrix found in session. Please run build_dtm_tool first."
            }

        if session.dataframe is None or "category_name" not in session.dataframe.columns:
            return {
                "error": "No loaded dataframe or category_name column found in session. Please run load_dataset_tool first."
            }

        labels = session.dataframe["category_name"].to_numpy()
        if target_class not in labels:
            return {
                "error": f"Target class '{target_class}' not found in dataframe category names."
            }

        y_binary = (labels == target_class).astype(float)
        dtm_dense = session.feature_matrix.toarray()
        feature_names = list(session.feature_names)

        correlations = {}
        kept_terms = []
        removed_terms = []

        for i, term in enumerate(feature_names):
            x = dtm_dense[:, i].astype(float)
            if np.std(x, ddof=0) == 0 or np.std(y_binary, ddof=0) == 0:
                rho = 0.0
            else:
                res_s = spearmanr(x, y_binary)
                rho = float(res_s.statistic) if hasattr(res_s, "statistic") else float(res_s[0])
                if np.isnan(rho):
                    rho = 0.0

            correlations[term] = float(rho)
            if abs(rho) >= threshold:
                kept_terms.append(term)
            else:
                removed_terms.append(term)

        session.artifacts["spearman_filtered_terms"] = kept_terms

        df_report = pd.DataFrame({
            "term": feature_names,
            "spearman_rho": [correlations[t] for t in feature_names]
        }).sort_values(by="spearman_rho", ascending=False).reset_index(drop=True)

        result_id = session.next_result_id("spearman_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "threshold": float(threshold),
            "total_terms": len(feature_names),
            "kept_count": len(kept_terms),
            "removed_count": len(removed_terms),
            "correlations": correlations,
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
        }

        session.store_result(
            tool_name="spearman_filter_tool",
            args={"target_class": target_class, "threshold": threshold},
            summary=summary,
            full_report=df_report
        )

        return summary
    return [variance_filter_tool, pearson_filter_tool, spearman_filter_tool]
