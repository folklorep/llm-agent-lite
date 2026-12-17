"""CI-only smoke checks against a fresh, disposable Compose service."""
import argparse
import json
from urllib.request import Request, urlopen


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = Request("http://127.0.0.1:8765" + path, data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=10) as response:
        return response.read()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["submit", "verify"])
    args = parser.parse_args()
    assert json.loads(request("/health"))["mode"] == "local"
    assert b"/v1/preview" in request("/compare")
    if args.step == "submit":
        q = {"question": "Keep my unsent draft"}
        response = json.loads(request("/v1/preview", q))
        assert response["after"]["status"] == "review"
        assert json.loads(request("/v1/review")) == []
        request("/v1/tickets", dict(q, request_id="container-test"))
    ticket = json.loads(request("/v1/tickets/container-test"))
    assert ticket["question"] == "Keep my unsent draft" and ticket["status"] == "review"
    print(args.step, "OK")
