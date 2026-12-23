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

NOTE_POS = [40, 20]
NOTE_SIZE = [1320, 340]
# ComfyUI draws group titles inside the group bounding box. Keep the first
# execution node 80 px below GROUP_Y so those titles remain readable.
GROUP_Y = 400
SETUP_GUIDE = (
    "## How to use\n"
    "1. Install the pack. Leave `auto_download=true`; missing files download to `ComfyUI/models/caramel2`.\n"
    "2. Offline/manual: set `auto_download=false` and place all five model files there.\n"
    "3. Start the RTX 3060 launcher; leave `device=cuda`.\n"
    "4. Edit the prompt and settings, then **Queue Prompt**.\n"
    "5. PreviewAudio plays the result; Save WAV writes PCM_24 beneath `ComfyUI/output`.\n\n"
)
PROMPT_GUIDE = (
    "## Prompting Caramel 2\n"
    "- Use short English lines (one to three sentences) and write numbers as words.\n"
    "- Type hesitations naturally (`um`, `I... I think so`); use `<p:200>`, `<p:500>`, or `<p:900>` for pause hints.\n"
    "- Choose `caramel-2-female` or `caramel-2-male` and a tone; try another `seed` for a different take.\n"
    "> Pause tags are hints, not timers. English only; listen carefully to numbers and letters.\n\n"
    "[Upstream prompting guide](https://huggingface.co/naklecha/caramel-2) · [Source repository](https://github.com/naklecha/caramel-2)"
)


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
            "MarkdownNote",
            pos,
            size,
            [],
            [],
            [text],
            [],
            title=title,
        )
        node["properties"] = {}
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
            if node["type"] in {"Note", "MarkdownNote"}:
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


def loader(
    graph: Graph,
    pos: list[int] = [40, 300],
    compile_flow: bool = False,
    auto_download: bool = True,
) -> None:
    graph.add(
        1,
        "Caramel2Loader",
        pos,
        [340, 220],
        [
            widget("device", "COMBO"),
            widget("compile_flow", "BOOLEAN"),
            widget("auto_download", "BOOLEAN"),
        ],
        [{"name": "model", "type": "CARAMEL2_MODEL", "links": []}],
        ["cuda", compile_flow, auto_download],
        ["device", "compile_flow", "auto_download"],
        title="Caramel2 Loader — model + device",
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
        [1000, y],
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
        [1000, y + 210],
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
    loader(graph, pos=[40, 480], compile_flow=fast)
    steps = 10 if fast else 16
    text = "Hello from Caramel 2. This is a fixed benchmark line." if fast else "Hello from Caramel 2. This is actually my voice."
    generate(graph, 2, [480, 480], text, "caramel-2-female", steps, 1, 697, "Caramel2 Generate — single voice")
    outputs(graph, 2, "caramel2/single" if not fast else "caramel2/benchmark", 480, "Single voice")
    graph.connect(1, 0, 2, 0, "CARAMEL2_MODEL")
    settings = (
        "**Benchmark settings:** 10 flow steps, one candidate, fixed seed 697, and `compile_flow=true`. "
        "Queue once for compilation, then repeat for warm measurements; keep text, seed, and mastering settings unchanged.\n\n"
        if fast
        else "**Workflow settings:** 16 flow steps and `best_of=1` for a quick first run; try 2–4 to compare candidates. "
        "`compile_flow` is an advanced opt-in.\n\n"
    )
    graph.note(
        90,
        NOTE_POS,
        NOTE_SIZE,
        "Note: Single voice — setup, prompt, output" if not fast else "Note: Fast benchmark — setup, prompt, output",
        SETUP_GUIDE + settings + PROMPT_GUIDE,
    )
    groups = [
        group(1, "1 · Setup / model", [20, GROUP_Y, 390, 340], COLORS["setup"]),
        group(2, "2 · Prompt and inference", [450, GROUP_Y, 490, 540], COLORS["generate"]),
        group(3, "3 · Audio output", [980, GROUP_Y, 380, 540], COLORS["output"]),
    ]
    return graph, groups


def dialogue() -> tuple[Graph, list[dict]]:
    graph = Graph()
    loader(graph, pos=[40, 480])
    generate(graph, 2, [480, 480], "Wait, hold on... you actually got the apartment?", "caramel-2-female", 16, 1, 697, "Generate — female line")
    generate(graph, 3, [480, 960], "I did. <p:500> I, um... I still can't believe it.", "caramel-2-male", 16, 1, 698, "Generate — male line")
    outputs(graph, 2, "caramel2/dialogue_female", 480, "Female line")
    outputs(graph, 3, "caramel2/dialogue_male", 960, "Male line")
    graph.connect(1, 0, 2, 0, "CARAMEL2_MODEL")
    graph.connect(1, 0, 3, 0, "CARAMEL2_MODEL")
    graph.note(
        90,
        NOTE_POS,
        NOTE_SIZE,
        "Note: Dialogue — two voices, one loaded model",
        SETUP_GUIDE
        + "**Dialogue settings:** the female and male lines use separate seeds (697/698) and output prefixes. "
        "The shared loader loads once per graph execution; queue both lines together, or separately for precise editing.\n\n"
        + PROMPT_GUIDE,
    )
    groups = [
        group(1, "1 · Setup / model", [20, GROUP_Y, 390, 340], COLORS["setup"]),
        group(2, "2 · Dialogue / inference", [450, GROUP_Y, 490, 1020], COLORS["generate"]),
        group(3, "3 · Audio outputs", [980, GROUP_Y, 380, 1020], COLORS["output"]),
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
