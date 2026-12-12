import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_exploration import make_tools

def test_tools_exploration_known_answers():
    session = SessionState()
    premade, _ = load_workspace_tools("premade_tools", session)
    next(t for t in premade if t.name == "load_dataset_tool").invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    next(t for t in make_dtm_tools(session) if t.name == "build_dtm_tool").invoke({})
    tools = {t.name: t for t in make_tools(session)}

    assert np.isclose(tools["cosine_similarity_tool"].invoke({"doc_idx_1": 0, "doc_idx_2": 1})["cosine_similarity"], 0.9847, atol=1e-3)
    assert np.isclose(tools["cosine_similarity_tool"].invoke({"doc_idx_1": 0, "doc_idx_2": 3})["cosine_similarity"], 0.0909, atol=1e-3)
    assert tools["cosine_similarity_tool"].invoke({"doc_idx_1": 0, "doc_idx_2": 7})["cosine_similarity"] == 0.0

    corr = tools["feature_correlation_matrix_tool"].invoke({"top_n": 20})
    assert corr["terms"] == ["alpha", "gamma", "delta", "beta", "always"]
    assert np.isclose(corr["correlation_matrix"][0][3], 0.8885, atol=1e-3)
    assert session.pending_figure is not None
