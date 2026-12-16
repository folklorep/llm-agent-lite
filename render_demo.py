from pathlib import Path
from tempfile import TemporaryDirectory
import json
from fastapi.testclient import TestClient
from desk import create_app
from test_desk import CASES
from compare_desk import PROBES

here = Path(__file__).parent
stats = json.loads((here/"results/bench.json").read_text(encoding="utf8"))
timing = stats["timing"]
a, b = timing["before"]["p95_ms"], timing["after"]["p95_ms"]
assert [x["hit"] for x in stats["quality"]] == [41, 44]
examples = []
with TemporaryDirectory() as td, TestClient(create_app(Path(td)/"lab.db")) as api:
    for n, (question, target) in enumerate(CASES + [(q, None if expected == "review" else expected) for q, expected in PROBES]):
        response = api.post("/v1/tickets", json={"request_id":f"demo-{n}", "question":question})
        response.raise_for_status()
        result = response.json()
        assert (result["source"] or {}).get("id") == target
        for key in ("trace_id", "workflow_ms"):
            result.pop(key, None)
        examples.append({"q": question, "result": result})
(here/"results/cases.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
html=(here/"desk.template").read_text(encoding="utf8")
for key, val in [("_BEFORE_",f"{a:.3f}"),("_AFTER_",f"{b:.3f}"),("_PCT_",f"{100*b/a:.1f}"),
                 ("_EXAMPLES_",json.dumps([examples[n] for n in [10,18,5,12,15,0]],ensure_ascii=False))]:
    html = html.replace(key,val.replace("<", "\\u003c"))
(here/"desk.html").write_text(html,encoding="utf8", newline="\n")
print("Validated",len(examples),"synthetic examples.")
