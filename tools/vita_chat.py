"""VITA-Chat 1M: Standalone Conversational VITA-Core CLI (Zero File/Codebase Access).

Talk with VITA about almost any topic across 1,000,000 real grounded Wikipedia concepts,
multi-turn working memory, safe math/physics, continual personal memory (0% forgetting),
and VITA's Biological Affect-Intent Speech Engine.

Examples:
  uv run --no-sync python scripts/vita_chat.py --stats
  uv run --no-sync python scripts/vita_chat.py --ask "Explain quantum mechanics"
  uv run --no-sync python scripts/vita_chat.py --ask "Compare mitosis and meiosis"
  uv run --no-sync python scripts/vita_chat.py --interactive
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.language.vita_chat_engine import VitaChatEngine


def _print_reply(rep, show_telemetry: bool = True) -> None:
    if show_telemetry:
        a = rep.affect
        att_str = ""
        if rep.attention:
            att = rep.attention
            att_str = f" | focus={att.get('subject')}[{att.get('predicate')}] (att={att.get('peak_attention', 0):.2f})"
        print(
            f"\n[{rep.intent}] urgency={a.urgency:.2f} | certainty={a.certainty:.2f} | valence={a.valence:+.2f} "
            f"| truth_wound={rep.audit.truth_wound:.1f} | active={rep.active_nodes_touched}/{rep.total_nodes:,} "
            f"({rep.compute_savings_pct:.3f}% saved){att_str} | {rep.latency_ms:.2f} ms"
        )
    print(f"VITA: {rep.text}")


def main():
    parser = argparse.ArgumentParser(description="VITA-Chat 1M: General-Topic Post-Transformer Chat Assistant")
    parser.add_argument("--db", type=str, default="data/vita_world_1m.vita_db", help="Path to .vita_db knowledge graph")
    parser.add_argument("--style", type=str, default="warm_mentor", choices=["warm_mentor", "concise_engineer", "urgent_ops"], help="Active StyleProsodyDNA")
    parser.add_argument("--ask", type=str, default=None, help="Single-turn conversational prompt")
    parser.add_argument("--stats", action="store_true", help="Show 1M-node graph stats")
    parser.add_argument("--interactive", action="store_true", help="Launch multi-turn interactive chat")
    parser.add_argument("--no-broca", action="store_true", help="Disable neural Broca speech verbalizer (use fast template realization)")
    parser.add_argument("--clean", action="store_true", help="Hide telemetry bar for pure chat display")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(
            f"Database not found: {db_path}\n"
            f"Build it first with: uv run --no-sync python scripts/build_vita_world_1m.py"
        )
        sys.exit(1)

    engine = VitaChatEngine(db_path=db_path, default_style=args.style, use_broca_speech=not args.no_broca)
    try:
        if args.stats:
            print(json.dumps(engine.stats(), indent=2))

        if args.ask:
            rep = engine.chat(args.ask)
            if args.json:
                print(
                    json.dumps(
                        {
                            "text": rep.text,
                            "intent": rep.intent,
                            "affect": rep.affect.__dict__,
                            "prosody": rep.prosody,
                            "audit": rep.audit.__dict__,
                            "attention": rep.attention,
                            "citations": rep.citations,
                            "related_topics": rep.related_topics,
                            "active_nodes_touched": rep.active_nodes_touched,
                            "total_nodes": rep.total_nodes,
                            "compute_savings_pct": rep.compute_savings_pct,
                            "latency_ms": rep.latency_ms,
                            "confidence": rep.confidence,
                        },
                        indent=2,
                    )
                )
            else:
                _print_reply(rep, show_telemetry=not args.clean)

        if args.interactive or (not args.ask and not args.stats):
            st = engine.stats()
            v4_tag = " | neural=Wernicke+Broca" if st.get("v4_neural_language") else ""
            print("=" * 78)
            print(
                f"VITA-Chat | {st['total_nodes']:,} real concepts | {st['total_edges']:,} semantic edges "
                f"| style={args.style}{v4_tag} | 100% offline CPU"
            )
            print("Commands: /stats, /style <warm_mentor|concise_engineer|urgent_ops>, /broca, /telemetry, /quit")
            print("Try: 'Tell me about black holes', 'tell me more', 'compare DNA and RNA', 'surprise me'")
            print("=" * 78)
            show_tel = not args.clean
            while True:
                try:
                    line = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    break
                if not line:
                    continue
                if line in ("/quit", "/exit", "quit", "exit", "bye"):
                    print("VITA: Good talking with you — see you next time!")
                    break
                if line == "/stats":
                    print(json.dumps(engine.stats(), indent=2))
                    continue
                if line == "/telemetry":
                    show_tel = not show_tel
                    print(f"Telemetry display: {'ON' if show_tel else 'OFF'}")
                    continue
                if line == "/broca":
                    engine.use_broca_speech = not engine.use_broca_speech
                    print(f"Neural Broca speech motor: {'ON' if engine.use_broca_speech else 'OFF'}")
                    continue
                if line.startswith("/style "):
                    sname = line[7:].strip()
                    try:
                        engine.set_style(sname)
                        print(f"Switched StyleProsodyDNA -> `{sname}` (0.0% forgetting).")
                    except ValueError as exc:
                        print(str(exc))
                    continue
                rep = engine.chat(line)
                _print_reply(rep, show_telemetry=show_tel)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
