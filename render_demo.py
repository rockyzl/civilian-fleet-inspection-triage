"""Build a standalone interactive report from the measured benchmark."""
import json
from pathlib import Path


def main():
    results = Path("results")
    payload = {
        "metrics": json.loads((results / "metrics.json").read_text()),
        "cases": json.loads((results / "cases.json").read_text())["cases"],
        "truth": json.loads((results / "truth.json").read_text()),
        "walkthrough": json.loads((results / "walkthrough.json").read_text()),
    }
    services = results / "integration.json"
    payload["services"] = json.loads(services.read_text()) if services.exists() else {}
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    page = Path("demo.template.html").read_text().replace("__PAYLOAD__", data)
    Path("index.html").write_text(page)


if __name__ == "__main__":
    main()
