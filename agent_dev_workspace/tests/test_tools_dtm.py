import pytest
import numpy as np
import matplotlib.pyplot as plt
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools


def test_build_dtm_tool_fixture():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(
        t for t in premade_tools if t.name == "load_dataset_tool"
    )

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    res = build_dtm_tool.invoke({})

    assert res["vocabulary_size"] == 5
    assert set(session.feature_names) == {
        "alpha",
        "always",
        "beta",
        "delta",
        "gamma",
    }
    assert res["non_zero"] == 21
    assert res["total_elements"] == 40
    assert res["sparsity_pct"] == pytest.approx(47.5, abs=1e-3)


def test_term_frequency_tool():
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    # Load student-built tools for tools_dtm
    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    term_frequency_tool = next(t for t in dtm_tools if t.name == "term_frequency_tool")

    # 1. Load dataset
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # 2. Build DTM
    build_dtm_tool.invoke({})

    # 3. Test term_frequency_tool
    tf_res = term_frequency_tool.invoke({})

    # Verify return structure and expected frequencies (Known Answer #14)
    assert tf_res is not None
    assert "term_frequencies" in tf_res or "frequencies" in tf_res or "term_counts" in tf_res or "full_report" in tf_res or isinstance(tf_res, dict)

    # Extract term frequencies dictionary from tf_res summary or result
    if "term_frequencies" in tf_res:
        freqs = tf_res["term_frequencies"]
    elif "frequencies" in tf_res:
        freqs = tf_res["frequencies"]
    elif "counts" in tf_res:
        freqs = tf_res["counts"]
    else:
        # Fallback to inspecting dict items if structured directly
        freqs = {k: v for k, v in tf_res.items() if k not in ("result_id", "status")}

    expected = {
        "alpha": 6,
        "always": 7,
        "beta": 3,
        "delta": 4,
        "gamma": 7,
    }

    for term, count in expected.items():
        assert freqs[term] == count


def test_dtm_heatmap_tool():
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    # Load student-built tools for tools_dtm
    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    dtm_heatmap_tool = next(t for t in dtm_tools if t.name == "dtm_heatmap_tool")

    # 1. Load dataset
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # 2. Build DTM
    build_dtm_tool.invoke({})

    # 3. Test dtm_heatmap_tool with defaults (n_terms=20, n_documents=20) (Known Answer #21)
    res_full = dtm_heatmap_tool.invoke({"n_terms": 20, "n_documents": 20})

    assert session.pending_figure is not None

    matrix = res_full.get("matrix") or res_full.get("dtm_slice") or res_full.get("heatmap_data")
    assert matrix is not None
    matrix_arr = np.array(matrix)

    expected_full = np.array([
        [3, 1, 1, 0, 0],
        [2, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 1, 0, 1, 3],
        [0, 1, 0, 1, 2],
        [0, 1, 0, 1, 1],
        [0, 1, 0, 1, 1],
        [0, 0, 0, 0, 0],
    ])
    assert matrix_arr.shape == expected_full.shape
    assert np.allclose(matrix_arr, expected_full)

    # 4. Test dtm_heatmap_tool with slicing (n_terms=2, n_documents=3)
    res_slice = dtm_heatmap_tool.invoke({"n_terms": 2, "n_documents": 3})
    slice_matrix = res_slice.get("matrix") or res_slice.get("dtm_slice") or res_slice.get("heatmap_data")
    slice_arr = np.array(slice_matrix)

    expected_slice = np.array([
        [3, 1],
        [2, 1],
        [1, 1],
    ])
    assert slice_arr.shape == expected_slice.shape
    assert np.allclose(slice_arr, expected_slice)
