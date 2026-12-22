#!/usr/bin/env python3
"""Validate repository structure, SVG assets, and workflow JSON without model weights."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "__init__.py",
    "README.md",
    "LICENSE",
    "NOTICE",
    "CHANGELOG.md",
    "COMPATIBILITY",
    "assets/banner.svg",
    "assets/icon.svg",
)


def fail(message: str) -> None:
    print(f"FAIL: {message}")


def validate_svg(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        return [f"{path.relative_to(ROOT)}: invalid XML: {exc}"]
    if root.tag.rsplit("}", 1)[-1] != "svg":
        errors.append(f"{path.relative_to(ROOT)}: root element is not SVG")
    if root.find("{http://www.w3.org/2000/svg}title") is None and not root.get("aria-label"):
        errors.append(f"{path.relative_to(ROOT)}: missing accessible title or aria-label")
    return errors


def validate_ui_workflow(data: dict, path: Path) -> list[str]:
    errors: list[str] = []
    nodes = data.get("nodes")
    links = data.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        return [f"{path.relative_to(ROOT)}: UI workflow needs nodes[] and links[]"]
    node_ids = [node.get("id") for node in nodes if isinstance(node, dict)]
    if len(node_ids) != len(set(node_ids)):
        errors.append(f"{path.relative_to(ROOT)}: duplicate node IDs")
    link_ids = [link[0] for link in links if isinstance(link, list) and len(link) >= 5]
    if len(link_ids) != len(set(link_ids)):
        errors.append(f"{path.relative_to(ROOT)}: duplicate link IDs")
    known_nodes = set(node_ids)
    known_links = set(link_ids)
    for link in links:
        if not isinstance(link, list) or len(link) < 5:
            errors.append(f"{path.relative_to(ROOT)}: malformed link {link!r}")
            continue
        if link[1] not in known_nodes or link[3] not in known_nodes:
            errors.append(f"{path.relative_to(ROOT)}: link {link[0]} has a dangling node endpoint")
    for node in nodes:
        if not isinstance(node, dict):
            continue
        for slot in node.get("inputs", []):
            if isinstance(slot, dict) and slot.get("link") is not None and slot["link"] not in known_links:
                errors.append(f"{path.relative_to(ROOT)}: node {node.get('id')} has a dangling input link")
    return errors


def validate_api_workflow(data: dict, path: Path) -> list[str]:
    errors: list[str] = []
    for node_id, node in data.items():
        if not isinstance(node, dict) or "class_type" not in node or "inputs" not in node:
            errors.append(f"{path.relative_to(ROOT)}: node {node_id} lacks class_type/inputs")
            continue
        for value in node["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                upstream, slot = value
                if upstream not in data:
                    errors.append(f"{path.relative_to(ROOT)}: node {node_id} links to missing node {upstream}")
                elif not isinstance(slot, int):
                    errors.append(f"{path.relative_to(ROOT)}: node {node_id} has a non-integer output slot")
    return errors


def main() -> int:
    errors: list[str] = []
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            errors.append(f"missing required file: {name}")
    for name in ("assets/banner.svg", "assets/icon.svg"):
        path = ROOT / name
        if path.is_file():
            errors.extend(validate_svg(path))
    workflows = ROOT / "workflows"
    if not workflows.is_dir() or not list(workflows.glob("*.json")):
        errors.append("missing at least one workflow JSON file")
    for path in sorted(workflows.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path.relative_to(ROOT)}: invalid JSON: {exc}")
            continue
        if not isinstance(data, dict):
            errors.append(f"{path.relative_to(ROOT)}: workflow root must be an object")
        elif "nodes" in data or "links" in data:
            errors.extend(validate_ui_workflow(data, path))
        else:
            errors.extend(validate_api_workflow(data, path))
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in {".git", "benchmark-results", "models", "__pycache__"} for part in path.parts):
            continue
        if path.stat().st_size > 10 * 1024 * 1024:
            errors.append(f"large file must not be committed: {path.relative_to(ROOT)}")
    if errors:
        for error in errors:
            fail(error)
        return 1
    print("PASS: package structure, SVG assets, workflows, and file-size checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
