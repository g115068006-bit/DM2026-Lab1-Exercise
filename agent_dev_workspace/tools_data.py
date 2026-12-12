"""Data inspection, cleaning, sampling, tokenization, and description tools."""

import os
from typing import Dict, Any, List
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.tools import tool


def _ensure_nltk_punkt():
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


def make_tools(session: Any) -> List[Any]:
    @tool
    def list_files_tool(subdirectory: str = "") -> Dict[str, Any]:
        """List directories and files inside a repository subdirectory.

        Args:
            subdirectory: Relative path from the repository root to list (default: repo root).

        Returns:
            Dict containing result_id, subdirectory, directories, and files.
        """
        root = os.path.abspath(os.getcwd())
        target = os.path.abspath(os.path.join(root, subdirectory)) if subdirectory else root
        if target != root and not target.startswith(root + os.sep):
            return {"error": "Access outside repository root is not allowed."}
        if not os.path.exists(target) or not os.path.isdir(target):
            return {"error": f"Directory '{subdirectory}' does not exist."}

        entries = sorted(os.listdir(target))
        directories = [e for e in entries if os.path.isdir(os.path.join(target, e)) and not e.startswith(".")]
        files = [e for e in entries if os.path.isfile(os.path.join(target, e))]

        result_id = session.next_result_id("list_files")
        summary = {
            "result_id": result_id,
            "subdirectory": subdirectory or ".",
            "directories": directories,
            "files": files,
        }
        session.store_result("list_files_tool", {"subdirectory": subdirectory}, summary)
        return summary

    @tool
    def inspect_data_tool(n_rows: int = 5) -> Dict[str, Any]:
        """Peek at the first n_rows of the working dataset in session.dataframe.

        Args:
            n_rows: Number of rows to display from the top of the DataFrame (default 5).

        Returns:
            Dict containing shape, columns, and sample row records.
        """
        if session.dataframe is None:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        df = session.dataframe
        preview = df.head(n_rows).to_dict(orient="records")
        result_id = session.next_result_id("inspect_data")
        summary = {
            "result_id": result_id,
            "shape": list(df.shape),
            "columns": list(df.columns),
            "rows": preview,
        }
        session.store_result("inspect_data_tool", {"n_rows": n_rows}, summary)
        return summary

    @tool
    def check_missing_tool() -> Dict[str, Any]:
        """Check for missing or empty text values in session.dataframe.

        Returns:
            Dict containing total_rows, missing_or_empty_count, and missing_indices.
        """
        if session.dataframe is None:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        df = session.dataframe
        is_missing = df["text"].isna() | (df["text"].astype(str).str.strip() == "")
        missing_indices = df.index[is_missing].tolist()

        result_id = session.next_result_id("check_missing")
        summary = {
            "result_id": result_id,
            "total_rows": int(len(df)),
            "missing_or_empty_count": int(is_missing.sum()),
            "missing_indices": missing_indices,
        }
        session.store_result("check_missing_tool", {}, summary)
        return summary

    @tool
    def check_duplicates_tool(drop: bool = False) -> Dict[str, Any]:
        """Check for duplicate documents in session.dataframe and optionally drop all copies (keep=False).

        Args:
            drop: If True, drops every copy of duplicated rows using keep=False (default False).

        Returns:
            Dict containing duplicate_count, duplicate_indices, and remaining_rows.
        """
        if session.dataframe is None:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        df = session.dataframe
        dup_mask = df.duplicated(subset=["text"], keep="first")
        duplicate_count = int(dup_mask.sum())
        duplicate_indices = df.index[dup_mask].tolist()

        if drop:
            df = df.drop_duplicates(subset=["text"], keep=False).reset_index(drop=True)
            session.dataframe = df
            if "category_name" in df.columns:
                session.set_labels(df["category_name"].values)

        result_id = session.next_result_id("check_duplicates")
        summary = {
            "result_id": result_id,
            "duplicate_count": duplicate_count,
            "duplicate_indices": duplicate_indices,
            "dropped": bool(drop),
            "remaining_rows": int(len(df)),
        }
        session.store_result("check_duplicates_tool", {"drop": drop}, summary)
        return summary

    @tool
    def sample_data_tool(n: int = 100, random_state: int = 42, replace_session_df: bool = False) -> Dict[str, Any]:
        """Subsample n rows from session.dataframe with a fixed random_state.

        Args:
            n: Number of rows to sample (default 100).
            random_state: Random seed for reproducibility (default 42).
            replace_session_df: If True, replaces session.dataframe with the sampled subset (default False).

        Returns:
            Dict containing sampled_indices, n_sampled, and category_counts.
        """
        if session.dataframe is None:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        df = session.dataframe
        n_actual = min(n, len(df))
        sampled = df.sample(n=n_actual, random_state=random_state)
        sampled_indices = sampled.index.tolist()

        if replace_session_df:
            session.dataframe = sampled.reset_index(drop=True)
            if "category_name" in session.dataframe.columns:
                session.set_labels(session.dataframe["category_name"].values)

        cat_counts = (
            sampled["category_name"].value_counts().to_dict()
            if "category_name" in sampled.columns
            else {}
        )

        result_id = session.next_result_id("sample_data")
        summary = {
            "result_id": result_id,
            "n_sampled": int(n_actual),
            "random_state": int(random_state),
            "sampled_indices": sampled_indices,
            "category_counts": {str(k): int(v) for k, v in cat_counts.items()},
        }
        session.store_result(
            "sample_data_tool",
            {"n": n, "random_state": random_state, "replace_session_df": replace_session_df},
            summary,
        )
        return summary

    @tool
    def describe_data_tool() -> Dict[str, Any]:
        """Compute .describe() statistics on character text_length overall and per category, plus a box plot.

        Returns:
            Dict containing text_lengths, overall_stats, and per_category_stats.
        """
        if session.dataframe is None:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        df = session.dataframe.copy()
        df["text_length"] = df["text"].fillna("").astype(str).apply(len)
        session.dataframe["text_length"] = df["text_length"]

        overall_desc = df["text_length"].describe().to_dict()
        overall_stats = {k: float(v) for k, v in overall_desc.items()}

        per_category_stats = {}
        if "category_name" in df.columns:
            for cat, grp in df.groupby("category_name"):
                desc = grp["text_length"].describe().to_dict()
                per_category_stats[str(cat)] = {k: float(v) for k, v in desc.items()}

            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x="category_name", y="text_length", ax=ax)
            ax.set_title("Document Text Length Distribution by Category")
            ax.set_xlabel("Category")
            ax.set_ylabel("Text Length (characters)")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.close(fig)
            session.pending_figure = fig

        result_id = session.next_result_id("describe_data")
        summary = {
            "result_id": result_id,
            "text_lengths": df["text_length"].tolist(),
            "overall_stats": overall_stats,
            "per_category_stats": per_category_stats,
        }
        session.store_result("describe_data_tool", {}, summary)
        return summary

    @tool
    def tokenize_tool() -> Dict[str, Any]:
        """Tokenize each document's lowercased text into unigrams using nltk.word_tokenize.

        Returns:
            Dict containing total_documents, total_tokens, and tokens_per_doc.
        """
        if session.dataframe is None:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        _ensure_nltk_punkt()
        texts = session.dataframe["text"].fillna("").astype(str).tolist()
        tokenized_docs = [nltk.word_tokenize(t.lower()) if t.strip() else [] for t in texts]

        session.dataframe["unigrams"] = tokenized_docs
        session.artifacts["tokens"] = tokenized_docs

        result_id = session.next_result_id("tokenize")
        summary = {
            "result_id": result_id,
            "total_documents": len(tokenized_docs),
            "total_tokens": int(sum(len(toks) for toks in tokenized_docs)),
            "tokens_per_doc": tokenized_docs,
        }
        session.store_result("tokenize_tool", {}, summary)
        return summary

    return [
        tokenize_tool,
        list_files_tool,
        inspect_data_tool,
        check_missing_tool,
        check_duplicates_tool,
        sample_data_tool,
        describe_data_tool,
    ]
