from streamlit.testing.v1 import AppTest


def test_page_explains_when_the_api_is_down(monkeypatch, tmp_path):
    monkeypatch.setenv("IDS_API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SOC_STATE_DIR", str(tmp_path / "state"))
    at = AppTest.from_file("../src/soc/dashboard.py", default_timeout=30).run()
    assert not at.exception
    assert "unreachable" in at.sidebar.error[0].value
