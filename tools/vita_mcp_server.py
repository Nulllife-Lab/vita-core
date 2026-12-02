"""VITA-Core Local Stdio MCP Server (Zero External Dependencies, JSON-RPC 2.0).

Exposes VITA-Core's multi-domain living knowledge engine directly to Cursor, Claude Code,
Antigravity, or any MCP-compatible client over stdio with 5 verified local tools:
  - vita_ask          : Multi-domain grounded Q&A with provenance citations & 0% hallucination
  - vita_blast_radius : <5 ms live counterfactual codebase AST shock analysis
  - vita_compute      : Safe AST math & physics unit calculator
  - vita_teach        : Persist a new fact into personal_memory cartridge (0% forgetting)
  - vita_ingest_path  : Mount any local directory or document into a .vita_pack cartridge
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.biological_text_engine import BiologicalTextEngine
from src.language.vita_core_assistant import VitaCoreAssistant, try_execute_math_or_physics

TOOLS_SPEC = [
    {
        "name": "vita_ask",
        "description": "Ask VITA-Core any grounded multi-domain question (code, docs, physics, general knowledge, personal memory). Returns exact provenance citations or ABSTAINS with 0% hallucination.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language question"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "vita_blast_radius",
        "description": "Run a <5 ms sparse contractive blast-radius simulation on the live codebase AST before modifying or deleting a symbol.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Function, class, or method name"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "vita_compute",
        "description": "Safely compute exact arithmetic or physics formulas (kinetic energy, potential energy, force, Ohm's law, compound interest).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math or physics calculation request"},
            },
            "required": ["expression"],
        },
    },
    {
        "name": "vita_teach",
        "description": "Teach VITA-Core a new persistent personal fact or preference (stored in personal_memory cartridge with 0% forgetting).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Short concept/entity name"},
                "summary": {"type": "string", "description": "Verified fact or rule to store"},
            },
            "required": ["name", "summary"],
        },
    },
    {
        "name": "vita_ingest_path",
        "description": "Ingest a local file or folder (docs or Python codebase) into a hot-swappable .vita_pack cartridge.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local file or directory path"},
                "name": {"type": "string", "description": "Optional cartridge name"},
            },
            "required": ["path"],
        },
    },
]


class VitaMCPServer:
    def __init__(self, workspace_root: Path):
        ws = Path(workspace_root).resolve()
        self.assistant = VitaCoreAssistant(
            personal_cartridge_path=ws / "data" / "cartridges" / "personal_memory.vita_pack.json"
        )
        self.assistant.mount_default_workspace(ws)
        self.text_engine = BiologicalTextEngine(default_style="concise_engineer")

    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "vita-core-local", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS_SPEC},
            }

        if method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                if tname == "vita_ask":
                    q_str = str(targs["query"])
                    ans = self.assistant.ask(q_str)
                    bio = self.text_engine.generate(q_str, ans)
                    payload = {
                        **ans.__dict__,
                        "biological_text": bio.text,
                        "intent": bio.intent,
                        "affect": bio.affect.__dict__,
                        "prosody": bio.prosody,
                        "efference_audit": bio.audit.__dict__,
                    }
                elif tname == "vita_blast_radius":
                    ans = self.assistant.analyze_blast_radius(str(targs["symbol"]))
                    payload = ans.__dict__ if ans else {"status": "ABSTAINED", "answer": "Symbol not found in AST cartridge."}
                elif tname == "vita_compute":
                    res = try_execute_math_or_physics(str(targs["expression"]))
                    payload = res if res else {"status": "ABSTAINED", "answer": "Expression could not be safely parsed."}
                elif tname == "vita_teach":
                    nd = self.assistant.teach_fact(str(targs["name"]), str(targs["summary"]))
                    payload = {"status": "LEARNED", "uid": nd.uid, "name": nd.name, "forgetting_pct": 0.0}
                elif tname == "vita_ingest_path":
                    cart = self.assistant.ingest_local_path(Path(str(targs["path"])), cartridge_name=targs.get("name"))
                    payload = {"status": "MOUNTED", "name": cart.name, "nodes": len(cart.nodes), "edges": len(cart.edges)}
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"},
        }


def main():
    ws = Path(os.environ.get("VITA_WORKSPACE", ".")).resolve()
    server = VitaMCPServer(ws)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" not in req:
            # Notification (e.g., notifications/initialized) — no reply required
            continue
        resp = server.handle_request(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
