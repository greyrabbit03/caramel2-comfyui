#!/usr/bin/env python3
"""Queue an API workflow and wait for ComfyUI's history result."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def request_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:8189")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    graph = json.loads(args.workflow.read_text(encoding="utf-8"))
    if not isinstance(graph, dict) or any("class_type" not in node for node in graph.values()):
        parser.error("workflow must be API JSON with class_type/inputs nodes")
    prompt_id = str(uuid.uuid4()).lower()
    payload = {"prompt": graph, "prompt_id": prompt_id, "client_id": "caramel2-test"}
    try:
        accepted = request_json(args.server.rstrip("/") + "/prompt", payload)
        print(json.dumps({"accepted": accepted, "prompt_id": prompt_id}, indent=2))
        deadline = time.monotonic() + args.timeout
        history = None
        while time.monotonic() < deadline:
            history = request_json(args.server.rstrip("/") + f"/history/{prompt_id}")
            if prompt_id in history:
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"workflow did not finish within {args.timeout} seconds")
        entry = history[prompt_id]
        result = {"prompt_id": prompt_id, "accepted": accepted, "history": entry}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        status = entry.get("status", {})
        if status.get("status_str") != "success" or status.get("completed") is False:
            return 1
        return 0
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"Workflow failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
