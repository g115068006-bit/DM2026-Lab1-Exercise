"""Dimensionality reduction (PCA, t-SNE, UMAP) and label binarization tools."""

from typing import Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
from langchain_core.tools import tool
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelBinarizer


def make_tools(session: Any) -> List[Any]:
    @tool
    def reduce_dimensions_tool(
        method: str = "pca",
        n_components: int = 2,
        random_state: int = 42,
        perplexity: float = 30.0,
        n_neighbors: int = 15,
    ) -> Dict[str, Any]:
        """Reduce document-term matrix dimensions using PCA, t-SNE, or UMAP and plot a 2D scatter plot.

        Args:
            method: Dimensionality reduction method: 'pca', 'tsne', or 'umap' (default 'pca').
            n_components: Target number of dimensions (default 2).
            random_state: Random seed for reproducibility (default 42).
            perplexity: Perplexity parameter for t-SNE (default 30.0).
            n_neighbors: Number of neighbors for UMAP (default 15).

        Returns:
            Dict containing result_id, method, coordinates, and explained_variance_ratio (for PCA).
        """
        if session.feature_matrix is None:
            return {"error": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix.toarray()
        m = method.lower().strip()
        explained = None

        if m == "pca":
            reducer = PCA(n_components=n_components)
            coords = reducer.fit_transform(X)
            explained = [float(v) for v in reducer.explained_variance_ratio_]
        elif m == "tsne":
            perp = min(float(perplexity), max(1.0, float(X.shape[0] - 1)))
            reducer = TSNE(n_components=n_components, perplexity=perp, random_state=random_state)
            coords = reducer.fit_transform(X)
        elif m == "umap":
            import umap
            nn = min(int(n_neighbors), max(2, int(X.shape[0] - 1)))
            reducer = umap.UMAP(n_components=n_components, n_neighbors=nn, random_state=random_state)
            coords = reducer.fit_transform(X)
        else:
            return {"error": f"Unsupported reduction method '{method}'. Use 'pca', 'tsne', or 'umap'."}

        session.artifacts[f"reduced_{m}"] = coords

        labels = (
            session.labels
            if session.labels is not None
            else (
                session.dataframe["category_name"].values
                if session.dataframe is not None and "category_name" in session.dataframe.columns
                else np.array(["unknown"] * X.shape[0])
            )
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        unique_cats = sorted(set(str(l) for l in labels))
        for cat in unique_cats:
            mask = np.array([str(l) == cat for l in labels])
            ax.scatter(coords[mask, 0], coords[mask, 1], label=cat, alpha=0.75)
        ax.set_title(f"{m.upper()} Projection ({n_components}D)")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.legend()
        plt.tight_layout()
        plt.close(fig)
        session.pending_figure = fig

        result_id = session.next_result_id(f"reduce_{m}")
        summary: Dict[str, Any] = {
            "result_id": result_id,
            "method": m,
            "n_components": int(n_components),
            "coordinates": coords.tolist(),
        }
        if explained is not None:
            summary["explained_variance_ratio"] = explained

        session.store_result(
            "reduce_dimensions_tool",
            {"method": method, "n_components": n_components, "random_state": random_state, "perplexity": perplexity, "n_neighbors": n_neighbors},
            summary,
        )
        return summary

    @tool
    def binarize_labels_tool() -> Dict[str, Any]:
        """One-hot encode category labels from session.dataframe['category_name'].

        Returns:
            Dict containing classes, shape, and encoded_preview.
        """
        if session.dataframe is None or "category_name" not in session.dataframe.columns:
            return {"error": "No dataset or category_name column loaded. Call load_dataset_tool first."}

        lb = LabelBinarizer()
        y_raw = session.dataframe["category_name"].astype(str).values
        y_bin = lb.fit_transform(y_raw)
        classes = [str(c) for c in lb.classes_]

        session.artifacts["binarized_labels"] = y_bin
        session.artifacts["label_binarizer_classes"] = classes

        result_id = session.next_result_id("binarize_labels")
        summary = {
            "result_id": result_id,
            "classes": classes,
            "shape": list(y_bin.shape),
            "encoded_preview": y_bin[:5].tolist(),
        }
        session.store_result("binarize_labels_tool", {}, summary)
        return summary

    return [reduce_dimensions_tool, binarize_labels_tool]
