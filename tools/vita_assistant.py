"""VITA-Core Local Multi-Domain Assistant CLI (with Biological Affect-Intent Text Engine).

Examples:
  uv run --no-sync python scripts/vita_assistant.py --stats
  uv run --no-sync python scripts/vita_assistant.py --ask "What breaks if I change step_multi_physics_3d?"
  uv run --no-sync python scripts/vita_assistant.py --style warm_mentor --ask "Isn't step_multi_physics_3d safe to delete?"
  uv run --no-sync python scripts/vita_assistant.py --style urgent_ops --ask "What breaks if I change step_multi_physics_3d?"
  uv run --no-sync python scripts/vita_assistant.py --ask "Calculate kinetic energy for mass 12 kg and velocity 5 m/s"
  uv run --no-sync python scripts/vita_assistant.py --interactive
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.biological_text_engine import BiologicalTextEngine
from src.language.vita_core_assistant import VitaCoreAssistant


def _print_biological_answer(ans, bio):
    a = bio.affect
    print(
        f"\n[{bio.intent}] urgency={a.urgency:.2f} | certainty={a.certainty:.2f} | valence={a.valence:+.2f} "
        f"| truth_wound={bio.audit.truth_wound:.1f} | total_ms={ans.latency_ms + bio.latency_ms:.2f}"
    )
    print(f"VITA     : {bio.text}")
    if ans.citations:
        c_str = ", ".join(f"{c['name']} ({c['source']})" for c in ans.citations[:4])
        print(f"Citations: {c_str}")


def main():
    parser = argparse.ArgumentParser(description="VITA-Core Multi-Domain Local Assistant (Biological Affect-Intent Text)")
    parser.add_argument("--workspace", type=str, default=".", help="Workspace root directory to mount")
    parser.add_argument("--style", type=str, default="concise_engineer", choices=["concise_engineer", "warm_mentor", "urgent_ops"], help="Active StyleProsodyDNA cartridge")
    parser.add_argument("--ask", type=str, default=None, help="Single-shot grounded multi-domain question")
    parser.add_argument("--teach", nargs=2, metavar=("NAME", "FACT"), default=None, help="Teach a persistent personal fact")
    parser.add_argument("--ingest", type=str, default=None, help="Ingest a local file or directory into a .vita_pack cartridge")
    parser.add_argument("--stats", action="store_true", help="Show mounted cartridge statistics")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive local REPL")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    personal_path = ws / "data" / "cartridges" / "personal_memory.vita_pack.json"
    assistant = VitaCoreAssistant(personal_cartridge_path=personal_path)
    assistant.mount_default_workspace(ws)
    text_engine = BiologicalTextEngine(default_style=args.style)

    if args.ingest:
        cart = assistant.ingest_local_path(Path(args.ingest))
        print(f"Mounted cartridge `{cart.name}` ({len(cart.nodes)} nodes, {len(cart.edges)} edges).")

    if args.teach:
        nd = assistant.teach_fact(args.teach[0], args.teach[1])
        print(f"Saved personal fact `{nd.name}` -> {personal_path} (0.0% forgetting).")

    if args.stats:
        print(json.dumps(assistant.stats(), indent=2))

    if args.ask:
        ans = assistant.ask(args.ask)
        bio = text_engine.generate(args.ask, ans)
        if args.json:
            payload = {
                "answer_text": bio.text,
                "intent": bio.intent,
                "affect": bio.affect.__dict__,
                "prosody": bio.prosody,
                "audit": bio.audit.__dict__,
                "raw": ans.__dict__,
            }
            print(json.dumps(payload, indent=2))
        else:
            _print_biological_answer(ans, bio)

    if args.interactive or (not args.ask and not args.stats and not args.teach and not args.ingest):
        st = assistant.stats()
        print("=" * 72)
        print(
            f"VITA-Core Local Assistant | {st['n_cartridges']} cartridges | {st['total_nodes']} nodes "
            f"| style={args.style} | 100% offline CPU"
        )
        print("Commands: /stats, /style <concise_engineer|warm_mentor|urgent_ops>, /teach <name> :: <fact>, /alias <a> :: <b>, /ingest <path>, /quit")
        print("=" * 72)
        while True:
            try:
                line = input("\nvita> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line in ("/quit", "/exit", "quit", "exit"):
                break
            if line == "/stats":
                print(json.dumps(assistant.stats(), indent=2))
                continue
            if line.startswith("/style "):
                sname = line[7:].strip()
                try:
                    text_engine.set_style(sname)
                    print(f"Hot-swapped StyleProsodyDNA -> `{sname}` (0.0% forgetting).")
                except ValueError as exc:
                    print(str(exc))
                continue
            if line.startswith("/teach ") and "::" in line:
                left, right = line[7:].split("::", 1)
                nd = assistant.teach_fact(left.strip(), right.strip())
                print(f"Learned `{nd.name}` (persisted to personal_memory, 0% forgetting).")
                continue
            if line.startswith("/alias ") and "::" in line:
                left, right = line[7:].split("::", 1)
                assistant.teach_alias(left.strip(), right.strip())
                print(f"Registered alias `{left.strip()}` -> `{right.strip()}`.")
                continue
            if line.startswith("/ingest "):
                p = Path(line[8:].strip())
                cart = assistant.ingest_local_path(p)
                print(f"Mounted `{cart.name}` ({len(cart.nodes)} nodes).")
                continue
            ans = assistant.ask(line)
            bio = text_engine.generate(line, ans)
            _print_biological_answer(ans, bio)


if __name__ == "__main__":
    main()
