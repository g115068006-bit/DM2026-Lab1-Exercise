import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_reduction import make_tools

def test_tools_reduction_known_answers():
    session = SessionState()
    premade, _ = load_workspace_tools("premade_tools", session)
    next(t for t in premade if t.name == "load_dataset_tool").invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    next(t for t in make_dtm_tools(session) if t.name == "build_dtm_tool").invoke({})
    tools = {t.name: t for t in make_tools(session)}

    pca = tools["reduce_dimensions_tool"].invoke({"method": "pca", "n_components": 2})
    assert np.allclose(pca["coordinates"][0], [2.3669, 0.8871], atol=1e-2)
    assert np.allclose(pca["explained_variance_ratio"], [0.7532, 0.1965], atol=1e-2)
    assert session.pending_figure is not None

    assert np.array(tools["reduce_dimensions_tool"].invoke({"method": "tsne", "perplexity": 2, "random_state": 42})["coordinates"]).shape == (8, 2)
    assert np.array(tools["reduce_dimensions_tool"].invoke({"method": "umap", "n_neighbors": 3, "random_state": 42})["coordinates"]).shape == (8, 2)
    assert tools["binarize_labels_tool"].invoke({})["classes"] == ["catA", "catB"]
