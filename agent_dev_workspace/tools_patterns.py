"""Frequent pattern mining per category using PAMI (FPGrowth, Top-K FAE, MaxFPGrowth)."""

import os
import tempfile
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from PAMI.extras.convert.DF2DB import DF2DB
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
from PAMI.frequentPattern.topk.FAE import FAE
from PAMI.frequentPattern.maximal.MaxFPGrowth import MaxFPGrowth


def make_tools(session: Any) -> List[Any]:
    @tool
    def mine_patterns_tool(
        category_name: str,
        filtering_method: str = "tfidf",
        algorithm: str = "fpgrowth",
        min_sup: Optional[int] = None,
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Mine frequent term patterns for a single category using per-category filtering and PAMI.

        Args:
            category_name: Target category in session.dataframe['category_name'] to mine.
            filtering_method: Vocabulary filter: 'variance', 'tfidf', or 'term_frequency' (default 'tfidf').
            algorithm: Mining algorithm: 'fpgrowth', 'topk', or 'maxfpgrowth' (default 'fpgrowth').
            min_sup: Minimum support count threshold (required for 'fpgrowth' and 'maxfpgrowth').
            k: Number of top patterns to keep (required for 'topk').

        Returns:
            Dict containing result_id, category_name, filtering_method, algorithm, kept_terms, and patterns.
        """
        if session.dataframe is None or "category_name" not in session.dataframe.columns:
            return {"error": "No dataset loaded. Call load_dataset_tool first."}

        alg = algorithm.lower().strip()
        fm = filtering_method.lower().strip()

        if alg in ("fpgrowth", "maxfpgrowth") and min_sup is None:
            return {"error": f"Parameter 'min_sup' is required when algorithm='{alg}'."}
        if alg == "topk" and k is None:
            return {"error": "Parameter 'k' is required when algorithm='topk'."}

        cat_df = session.dataframe[session.dataframe["category_name"] == category_name]
        if len(cat_df) == 0:
            return {"error": f"Category '{category_name}' not found in dataframe."}

        texts = cat_df["text"].fillna("").astype(str).tolist()
        vec = CountVectorizer(stop_words="english")
        try:
            X_cat = vec.fit_transform(texts)
        except ValueError:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": fm,
                "algorithm": alg,
                "kept_terms": [],
                "patterns": [],
                "note": "no terms survived stopword removal",
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name, "filtering_method": fm, "algorithm": alg}, summary)
            return summary

        terms = np.array(vec.get_feature_names_out())
        dense = X_cat.toarray().astype(float)

        if fm == "variance":
            scores = np.var(dense, axis=0, ddof=0)
            p5, p95 = np.percentile(scores, [5, 95])
            keep_mask = (scores > p5) & (scores < p95)
        elif fm == "term_frequency":
            scores = np.sum(dense, axis=0)
            p5, p95 = np.percentile(scores, [5, 95])
            keep_mask = (scores > p5) & (scores < p95)
        elif fm == "tfidf":
            tfidf = TfidfTransformer().fit_transform(X_cat).toarray()
            scores = np.mean(tfidf, axis=0)
            p20 = np.percentile(scores, 20)
            keep_mask = scores >= p20
        else:
            return {"error": f"Unsupported filtering_method '{filtering_method}'. Use 'variance', 'tfidf', or 'term_frequency'."}

        kept_terms = terms[keep_mask].tolist()
        if len(kept_terms) == 0:
            result_id = session.next_result_id("mine_patterns")
            artifact_key = f"patterns_{category_name}_{fm}_{alg}"
            session.artifacts[artifact_key] = []
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": fm,
                "algorithm": alg,
                "kept_terms": [],
                "patterns": [],
                "note": "no terms survived filtering",
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name, "filtering_method": fm, "algorithm": alg}, summary)
            return summary

        X_filtered = (dense[:, keep_mask] >= 1).astype(int)
        df_bin = pd.DataFrame(X_filtered, columns=kept_terms)
        df_bin = df_bin[df_bin.sum(axis=1) > 0].reset_index(drop=True)

        patterns_list: List[Dict[str, Any]] = []
        if len(df_bin) > 0:
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = os.path.join(tmpdir, "transactional_db.txt")
                converter = DF2DB(df_bin)
                converter.convert2TransactionalDatabase(db_path, '>=', 1)

                if alg == "fpgrowth":
                    miner = FPGrowth(iFile=db_path, minSup=int(min_sup))
                elif alg == "topk":
                    miner = FAE(iFile=db_path, k=int(k))
                elif alg == "maxfpgrowth":
                    miner = MaxFPGrowth(iFile=db_path, minSup=int(min_sup))
                else:
                    return {"error": f"Unsupported algorithm '{algorithm}'."}

                miner.mine()
                patterns_df = miner.getPatternsAsDataFrame()
                if patterns_df is not None and len(patterns_df) > 0:
                    for _, row in patterns_df.iterrows():
                        raw_pat = str(row["Patterns"]).strip()
                        items = [it.strip() for it in raw_pat.split("	") if it.strip()]
                        patterns_list.append({
                            "pattern": items,
                            "support": int(row["Support"]),
                        })

        artifact_key = f"patterns_{category_name}_{fm}_{alg}"
        session.artifacts[artifact_key] = patterns_list

        result_id = session.next_result_id("mine_patterns")
        summary: Dict[str, Any] = {
            "result_id": result_id,
            "category_name": category_name,
            "filtering_method": fm,
            "algorithm": alg,
            "kept_terms": kept_terms,
            "pattern_count": len(patterns_list),
            "patterns": patterns_list,
        }
        if len(patterns_list) == 0:
            summary["note"] = "no patterns mined"

        session.store_result(
            "mine_patterns_tool",
            {"category_name": category_name, "filtering_method": fm, "algorithm": alg, "min_sup": min_sup, "k": k},
            summary,
        )
        return summary

    return [mine_patterns_tool]
