from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_patterns import make_tools

def test_tools_patterns_known_answers():
    session = SessionState()
    premade, _ = load_workspace_tools("premade_tools", session)
    next(t for t in premade if t.name == "load_dataset_tool").invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    mine = make_tools(session)[0]

    assert mine.invoke({"category_name": "catA", "filtering_method": "variance", "algorithm": "fpgrowth", "min_sup": 1})["patterns"] == []
    assert mine.invoke({"category_name": "catA", "filtering_method": "tfidf", "algorithm": "fpgrowth", "min_sup": 2})["patterns"] == [{"pattern": ["alpha"], "support": 3}]
    assert mine.invoke({"category_name": "catB", "filtering_method": "tfidf", "algorithm": "fpgrowth", "min_sup": 2})["patterns"] == [{"pattern": ["gamma"], "support": 4}]
    assert mine.invoke({"category_name": "catB", "filtering_method": "tfidf", "algorithm": "topk", "k": 2})["patterns"] == [{"pattern": ["gamma"], "support": 4}]
    assert mine.invoke({"category_name": "catA", "filtering_method": "tfidf", "algorithm": "maxfpgrowth", "min_sup": 1})["patterns"] == []
