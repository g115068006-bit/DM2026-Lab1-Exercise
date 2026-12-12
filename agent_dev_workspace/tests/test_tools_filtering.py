"""Tests for tools_filtering.py against TEST_FIXTURE.md known answers."""

import numpy as np
import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_filtering import make_tools


def test_variance_filter_tool_known_answer_5():
    """Test variance_filter_tool using sample_fixture.csv against known answer #5."""
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    # Load sample fixture
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Import and build DTM (using CountVectorizer defaults) to populate session.feature_matrix
    from tools_dtm import make_tools as make_dtm_tools
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    # Load tools_filtering tools
    filtering_tools = make_tools(session)
    variance_filter_tool = next(t for t in filtering_tools if t.name == "variance_filter_tool")

    # Call variance_filter_tool with threshold=0.15
    res = variance_filter_tool.invoke({"threshold": 0.15})

    # Known answer #5 assertions:
    # At threshold=0.15: kept = ['alpha', 'beta', 'delta', 'gamma'], removed = ['always']
    assert res["kept_count"] == 4
    assert res["removed_count"] == 1
    assert set(res["kept_terms"]) == {"alpha", "beta", "delta", "gamma"}
    assert res["removed_terms"] == ["always"]

    # Verify individual variances from full_report stored in session.results_store
    stored_result = session.results_store[res["result_id"]]
    full_report_df = stored_result["full_report"]

    expected_variances = {
        "alpha": 1.1875,
        "always": 0.109375,
        "beta": 0.234375,
        "delta": 0.25,
        "gamma": 1.109375,
    }

    report_dict = dict(zip(full_report_df["term"], full_report_df["variance"]))
    for term, exp_var in expected_variances.items():
        assert np.isclose(report_dict[term], exp_var, atol=1e-3)


def test_pearson_filter_tool_known_answer_6():
    """Test pearson_filter_tool using sample_fixture.csv against known answer #6."""
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Build DTM to populate feature_matrix and feature_names
    from tools_dtm import make_tools as make_dtm_tools
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    # Instantiate filtering tools
    filtering_tools = make_tools(session)
    pearson_filter_tool = next(t for t in filtering_tools if t.name == "pearson_filter_tool")

    res = pearson_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})

    # Known answer #6 values for target_class="catB":
    # alpha: -0.6882, always: 0.3780, beta: -0.7746, delta: 1.0000, gamma: 0.8307
    expected_correlations = {
        "alpha": -0.6882,
        "always": 0.3780,
        "beta": -0.7746,
        "delta": 1.0000,
        "gamma": 0.8307,
    }

    correlations = res["correlations"]
    for term, exp_r in expected_correlations.items():
        assert np.isclose(correlations[term], exp_r, atol=1e-3)

    # Verify structure of full_report
    stored_result = session.results_store[res["result_id"]]
    full_report_df = stored_result["full_report"]
    assert list(full_report_df.columns[:2]) == ["term", "pearson_r"]


def test_spearman_filter_tool_known_answer_6():
    """Test spearman_filter_tool using sample_fixture.csv against known answer #6."""
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Build DTM to populate feature_matrix and feature_names
    from tools_dtm import make_tools as make_dtm_tools
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    # Instantiate filtering tools
    filtering_tools = make_tools(session)
    spearman_filter_tool = next(t for t in filtering_tools if t.name == "spearman_filter_tool")

    res = spearman_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})

    # Known answer #6 Spearman values for target_class="catB":
    expected_correlations = {
        "alpha": -0.7500,
        "always": 0.3780,
        "beta": -0.7746,
        "delta": 1.0000,
        "gamma": 0.9363,
    }

    correlations = res["correlations"]
    for term, exp_rho in expected_correlations.items():
        assert np.isclose(correlations[term], exp_rho, atol=1e-3)

    # Verify threshold filtering (e.g., threshold=0.80 keeps only delta and gamma)
    res_thresh = spearman_filter_tool.invoke({"target_class": "catB", "threshold": 0.80})
    assert set(res_thresh["kept_terms"]) == {"delta", "gamma"}
    assert set(res_thresh["removed_terms"]) == {"alpha", "always", "beta"}

    # Verify structure of full_report
    stored_result = session.results_store[res["result_id"]]
    full_report_df = stored_result["full_report"]
    assert list(full_report_df.columns[:2]) == ["term", "spearman_rho"]
