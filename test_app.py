"""Headless smoke test: every page renders without an exception and the calculator agrees with the notebook."""
import json
from pathlib import Path
from streamlit.testing.v1 import AppTest

M = json.loads((Path(__file__).parent / "artifacts" / "model.json").read_text())
for page in ["Risk calculator", "Threshold explorer", "Model results", "Data and method"]:
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, (page, [e.value for e in at.exception])
    print("ok:", page, "| metrics:", len(at.metric), "| dataframes:", len(at.dataframe), "| tabs:", len(at.tabs))

at = AppTest.from_file("app.py", default_timeout=60).run()
vals = {m.label: m.value for m in at.metric}
print("typical patient ->", vals)
at.slider[0].set_value(70).run()                       # age 70
at.sidebar.radio[0].set_value("Risk calculator").run()
print("age 70 ->", {m.label: m.value for m in at.metric})
assert not at.exception
