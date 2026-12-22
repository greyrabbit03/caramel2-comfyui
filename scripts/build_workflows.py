#!/usr/bin/env python3
"""Build deterministic ComfyUI UI and API workflows for the Caramel 2 node pack."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "workflows"

COLORS = {
    "setup": "#6b4fa0",
    "prompt": "#3f789e",
    "generate": "#a03f5f",
    "output": "#2f7f4f",
    "note": "#6b6b6b",
}


def socket(name: str, io_type: str, link=None) -> dict:
    return {"name": name, "type": io_type, "link": link}


def widget(name: str, io_type: str) -> dict:
    return {"name": name, "type": io_type, "widget": {"name": name}, "link": None}


class Graph:
    def __init__(self):
        self.nodes: list[dict] = []
        self.links: list[list] = []
        self.by_id: dict[int, dict] = {}
        self.widget_names: dict[int, list[str]] = {}
        self.api_widget_names: dict[int, list[str]] = {}
        self.next_link = 1

    def add(
        self,
        node_id: int,
        node_type: str,
        pos: list[int],
        size: list[int],
        inputs: list[dict],
        outputs: list[dict],
        widgets: list,
        widget_names: list[str],
        title: str | None = None,
        order: int = 0,
        api_widget_names: list[str] | None = None,
    ) -> dict:
        node = {
            "id": node_id,
            "type": node_type,
            "pos": pos,
            "size": size,
            "flags": {},
            "order": order,
            "mode": 0,
            "inputs": inputs,
            "outputs": outputs,
            "properties": {"Node name for S&R": node_type},
            "widgets_values": widgets,
        }
        if title:
            node["title"] = title
        self.nodes.append(node)
        self.by_id[node_id] = node
        self.widget_names[node_id] = widget_names
        self.api_widget_names[node_id] = api_widget_names if api_widget_names is not None else widget_names
        return node

    def connect(self, source: int, source_slot: int, target: int, target_slot: int, io_type: str) -> None:
        link_id = self.next_link
        self.next_link += 1
        self.links.append([link_id, source, source_slot, target, target_slot, io_type])
        self.by_id[target]["inputs"][target_slot]["link"] = link_id
        self.by_id[source]["outputs"][source_slot]["links"].append(link_id)

    def note(self, node_id: int, pos: list[int], size: list[int], title: str, text: str) -> None:
        node = self.add(
            node_id,
            "Note",
            pos,
            size,
            [],
            [],
            [text],
            [],
            title=title,
        )
        node["color"] = "#432"
        node["bgcolor"] = "#653"

    def ui(self, groups: list[dict], last_node_id: int) -> dict:
        return {
            "last_node_id": last_node_id,
            "last_link_id": self.next_link - 1,
            "nodes": self.nodes,
            "links": self.links,
            "groups": groups,
            "extra": {"ds": {"scale": 1, "offset": [0, 0]}},
            "version": 0.4,
        }

    def api(self) -> dict:
        result = {}
        for node in self.nodes:
            if node["type"] == "Note":
                continue
            node_id = str(node["id"])
            inputs = {}
            for slot, input_spec in enumerate(node["inputs"]):
                if input_spec.get("link") is not None:
                    link = next(link for link in self.links if link[0] == input_spec["link"])
                    inputs[input_spec["name"]] = [str(link[1]), link[2]]
            widget_values = dict(zip(self.widget_names[node["id"]], node["widgets_values"]))
            for name in self.api_widget_names[node["id"]]:
                inputs[name] = widget_values[name]
            result[node_id] = {"class_type": node["type"], "inputs": inputs}
        return result


def loader(graph: Graph, pos: list[int] = [40, 300], compile_flow: bool = False) -> None:
    graph.add(
        1,
        "Caramel2Loader",
        pos,
        [340, 190],
        [widget("device", "COMBO"), widget("compile_flow", "BOOLEAN")],
        [{"name": "model", "type": "CARAMEL2_MODEL", "links": []}],
        ["cuda", compile_flow],
        ["device", "compile_flow"],
        title="Caramel2 Loader — selected GPU",
    )


def generate(graph: Graph, node_id: int, pos: list[int], text: str, voice: str, steps: int, best_of: int, seed: int, title: str, master: bool = True, codec: bool = True) -> None:
    graph.add(
        node_id,
        "Caramel2Generate",
        pos,
        [430, 430],
        [
            socket("model", "CARAMEL2_MODEL"),
            widget("text", "STRING"),
            widget("voice", "COMBO"),
            widget("tone", "COMBO"),
            widget("schedule", "COMBO"),
            widget("seed", "INT"),
            widget("steps", "INT"),
            widget("best_of", "INT"),
            widget("master", "BOOLEAN"),
            widget("codec_condition", "BOOLEAN"),
        ],
        [{"name": "audio", "type": "AUDIO", "links": []}],
        [text, voice, "normal", "cosine125_180", seed, "fixed", steps, best_of, master, codec],
        ["text", "voice", "tone", "schedule", "seed", "control_after_generate", "steps", "best_of", "master", "codec_condition"],
        title=title,
        api_widget_names=["text", "voice", "tone", "schedule", "seed", "steps", "best_of", "master", "codec_condition"],
    )


def outputs(graph: Graph, generate_id: int, prefix: str, y: int, title: str) -> None:
    preview_id = generate_id + 10
    save_id = generate_id + 20
    graph.add(
        preview_id,
        "PreviewAudio",
        [980, y],
        [300, 170],
        [socket("audio", "AUDIO")],
        [{"name": "audio", "type": "AUDIO", "links": []}],
        [],
        [],
        title=f"{title} — preview",
    )
    graph.add(
        save_id,
        "Caramel2SaveWAV",
        [980, y + 210],
        [350, 170],
        [socket("audio", "AUDIO"), widget("filename_prefix", "STRING")],
        [],
        [prefix],
        ["filename_prefix"],
        title=f"{title} — PCM WAV",
    )
    graph.connect(generate_id, 0, preview_id, 0, "AUDIO")
    graph.connect(generate_id, 0, save_id, 0, "AUDIO")


def group(group_id: int, title: str, bounding: list[int], color: str) -> dict:
    return {
        "id": group_id,
        "title": title,
        "bounding": bounding,
        "color": color,
        "font_size": 24,
        "flags": {},
    }


def single(fast: bool = False) -> tuple[Graph, list[dict]]:
    graph = Graph()
    loader(graph, compile_flow=fast)
    steps = 10 if fast else 16
    text = "Hello from Caramel 2. This is a fixed benchmark line." if fast else "Hello from Caramel 2. This is actually my voice."
    generate(graph, 2, [480, 300], text, "caramel-2-female", steps, 1, 697, "Caramel2 Generate — single voice")
    outputs(graph, 2, "caramel2/single" if not fast else "caramel2/benchmark", 300, "Single voice")
    graph.connect(1, 0, 2, 0, "CARAMEL2_MODEL")
    graph.note(
        90,
        [40, 40],
        [650, 210],
        "Note: How to use this workflow",
        "## How to use\n"
        "- Put all five Caramel 2 files in `ComfyUI/models/caramel2`.\n"
        "- Launch ComfyUI with the 3060 launcher for RTX 3060.\n"
        "- Queue this graph. PreviewAudio plays the result; Save WAV writes PCM_24 beneath `ComfyUI/output`.\n\n"
        + ("**Fast benchmark:** 10 flow steps, one candidate, fixed seed 697; opt-in flow compilation is enabled and the first run includes compilation.\n" if fast else "**Speed tip:** start with `best_of=1`; try 2–4 to compare candidate selection. The loader's `compile_flow` option is an advanced opt-in.\n")
        + "\n> Caramel 2 is English-only. Short lines and careful listening give the most reliable results.",
    )
    groups = [
        group(1, "1 · Setup / local model", [20, 270, 390, 230], COLORS["setup"]),
        group(2, "2 · Prompt and inference", [450, 270, 490, 500], COLORS["generate"]),
        group(3, "3 · Audio output", [950, 270, 410, 500], COLORS["output"]),
    ]
    return graph, groups


def dialogue() -> tuple[Graph, list[dict]]:
    graph = Graph()
    loader(graph)
    generate(graph, 2, [480, 220], "Wait, hold on... you actually got the apartment?", "caramel-2-female", 16, 1, 697, "Generate — female line")
    generate(graph, 3, [480, 700], "I did. <p:500> I, um... I still can't believe it.", "caramel-2-male", 16, 1, 698, "Generate — male line")
    outputs(graph, 2, "caramel2/dialogue_female", 220, "Female line")
    outputs(graph, 3, "caramel2/dialogue_male", 700, "Male line")
    graph.connect(1, 0, 2, 0, "CARAMEL2_MODEL")
    graph.connect(1, 0, 3, 0, "CARAMEL2_MODEL")
    graph.note(
        90,
        [40, 40],
        [700, 150],
        "Note: Two voices, one loaded model",
        "## Two voices, one loaded model\n"
        "- The loader feeds both generation nodes, so the model is loaded once per graph execution.\n"
        "- Each line has its own seed and output. Use short lines; pause tags are hints, not timers.\n"
        "- For a conversation, queue each line separately if you need precise timing or editing.",
    )
    groups = [
        group(1, "1 · Setup / shared model", [20, 190, 390, 900], COLORS["setup"]),
        group(2, "2 · Dialogue / inference", [450, 190, 490, 1030], COLORS["generate"]),
        group(3, "3 · Audio outputs", [950, 190, 410, 1030], COLORS["output"]),
    ]
    return graph, groups


def write_pair(name: str, graph: Graph, groups: list[dict], last_node_id: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(graph.ui(groups, last_node_id), indent=2) + "\n", encoding="utf-8")
    (OUT / f"{name}.api.json").write_text(json.dumps(graph.api(), indent=2) + "\n", encoding="utf-8")


def main() -> None:
    graph, groups = single()
    write_pair("01-single-voice", graph, groups, 90)
    graph, groups = dialogue()
    write_pair("02-dialogue", graph, groups, 93)
    graph, groups = single(fast=True)
    write_pair("03-fast-benchmark", graph, groups, 90)
    print("Wrote 3 UI workflows and 3 API companions")


if __name__ == "__main__":
    main()
