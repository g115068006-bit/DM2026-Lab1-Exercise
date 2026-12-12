import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_data import make_tools

def _load_fixture_session():
    session = SessionState()
    premade, _ = load_workspace_tools("premade_tools", session)
    load_dataset = next(t for t in premade if t.name == "load_dataset_tool")
    load_dataset.invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    return session

def test_tools_data_known_answers():
    s0 = SessionState()
    t0 = {t.name: t for t in make_tools(s0)}
    assert "Reddit-stock-sentiment.csv" in t0["list_files_tool"].invoke({"subdirectory": "newdataset"})["files"]

    session = _load_fixture_session()
    tools = {t.name: t for t in make_tools(session)}
    assert tools["check_missing_tool"].invoke({})["missing_or_empty_count"] == 1
    assert tools["check_duplicates_tool"].invoke({"drop": False})["duplicate_count"] == 1
    assert tools["check_duplicates_tool"].invoke({"drop": True})["remaining_rows"] == 6

    session2 = _load_fixture_session()
    tools2 = {t.name: t for t in make_tools(session2)}
    assert tools2["sample_data_tool"].invoke({"n": 4, "random_state": 42})["sampled_indices"] == [1, 5, 0, 7]
    desc = tools2["describe_data_tool"].invoke({})
    assert desc["text_lengths"] == [29, 23, 17, 30, 24, 18, 18, 0]
    assert np.isclose(desc["overall_stats"]["mean"], 19.875, atol=1e-3)
    assert session2.pending_figure is not None
    toks = tools2["tokenize_tool"].invoke({})["tokens_per_doc"]
    assert toks[0] == ["always", "alpha", "alpha", "alpha", "beta"] and toks[7] == []
    assert len(tools2["inspect_data_tool"].invoke({"n_rows": 3})["rows"]) == 3
