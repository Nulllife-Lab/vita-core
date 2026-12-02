"""VITA Commonsense & Everyday Causal Knowledge Graph (Feature 5).

Persists structured causal, practical, and everyday-mechanism rules directly inside
the .vita_db SQLite store (`commonsense_rules` table) with typed ConceptNet-style edges:
  - EXPLAINS_WHY  (everyday physical & biological causes: why onions make you cry, why sky is blue, why ice floats)
  - USED_FOR      (everyday tools & objects: hammer, umbrella, refrigerator, compass, vaccine)
  - HELPS_WITH    (practical coaching & problem-solving: exam stress, trouble sleeping, focus, learning skills)
  - CAUSES / CAPABLE_OF / HAS_PREREQUISITE

Supports continual zero-forgetting addition of new causal rules via `teach_causal_rule(...)`.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.language.vita_db import tokenize_clean

COMMONSENSE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS commonsense_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    concept TEXT NOT NULL,
    relation TEXT NOT NULL,
    target TEXT NOT NULL,
    explanation TEXT NOT NULL,
    domain TEXT NOT NULL,
    keywords TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cs_concept ON commonsense_rules(concept);
"""


@dataclass
class CommonsenseHit:
    concept: str
    relation: str
    target: str
    explanation: str
    domain: str
    score: float


# Curated, factually verified everyday causal & practical knowledge seed
# Format: (concept, relation, target, explanation, domain, keywords)
SEED_COMMONSENSE_RULES: List[Tuple[str, str, str, str, str, str]] = [
    # --- Everyday "Why" Science & Mechanisms ---
    (
        "onions crying",
        "EXPLAINS_WHY",
        "syn-propanethial-S-oxide gas irritates eyes",
        "Cutting an onion breaks its cells and releases enzymes that produce a volatile sulfur gas (syn-propanethial-S-oxide). When that gas reaches the moisture on your eyes, it forms a mild acid that triggers tear glands to flush it out.",
        "everyday_science",
        "onion onions cry crying tears cut cutting eyes",
    ),
    (
        "blue sky",
        "EXPLAINS_WHY",
        "Rayleigh scattering of shorter blue wavelengths",
        "Sunlight contains all colors, and molecules in Earth's atmosphere scatter shorter wavelengths (blue and violet) far more strongly than longer wavelengths (red) — a process called Rayleigh scattering. Because our eyes are more sensitive to blue than violet, the daytime sky appears blue.",
        "everyday_science",
        "sky blue color colour atmosphere sunlight rayleigh scattering",
    ),
    (
        "ice floats",
        "EXPLAINS_WHY",
        "ice crystal lattice is less dense than liquid water",
        "When water freezes, hydrogen bonds lock water molecules into an open hexagonal crystal lattice that takes up about 9% more volume than liquid water. Because ice is less dense than liquid water, buoyancy pushes it to the surface.",
        "everyday_science",
        "ice float floats floating water dense density freeze frozen",
    ),
    (
        "green leaves",
        "EXPLAINS_WHY",
        "chlorophyll absorbs red/blue light and reflects green",
        "Plant leaves look green because they contain chlorophyll, the pigment that drives photosynthesis. Chlorophyll strongly absorbs red and blue wavelengths of sunlight for energy while reflecting green light back to your eyes.",
        "everyday_science",
        "leaf leaves green plant plants chlorophyll pigment color colour",
    ),
    (
        "autumn leaves color",
        "EXPLAINS_WHY",
        "chlorophyll breaks down revealing yellow and orange pigments",
        "In autumn, shorter days and cooler temperatures cause trees to stop producing green chlorophyll. As the green pigment breaks down, underlying yellow carotenoids and newly formed red anthocyanins become visible.",
        "everyday_science",
        "leaves change color colour autumn fall yellow red orange trees",
    ),
    (
        "yawning",
        "EXPLAINS_WHY",
        "arousal regulation, brain cooling, and social empathy",
        "Yawning occurs most often during transitions in alertness (waking up, drowsiness, or boredom). Research suggests it helps regulate brain temperature and arousal, and contagious yawning is linked to social empathy circuits.",
        "everyday_biology",
        "yawn yawning tired bored contagious sleepy",
    ),
    (
        "sleep necessity",
        "EXPLAINS_WHY",
        "memory consolidation, cellular repair, and metabolic waste clearance",
        "Sleep is essential for consolidating short-term memories into long-term storage, repairing tissues, regulating hormones and immune function, and flushing metabolic waste products from the brain via the glymphatic system.",
        "everyday_biology",
        "sleep sleeping need sleep why sleep tired rest brain",
    ),
    (
        "metal feels colder than wood",
        "EXPLAINS_WHY",
        "higher thermal conductivity pulls heat from skin faster",
        "Even at the exact same room temperature, metal feels colder than wood because metal has much higher thermal conductivity. It conducts heat away from your warm skin rapidly, which your skin's thermoreceptors sense as cold.",
        "everyday_science",
        "metal cold colder wood touch feel feels temperature heat conductivity",
    ),
    (
        "salty ocean",
        "EXPLAINS_WHY",
        "dissolved mineral salts washed from rocks over billions of years",
        "Rainwater is slightly acidic and slowly dissolves mineral ions (mostly sodium and chloride) from rocks on land, carrying them via rivers into the sea. When ocean water evaporates to form clouds, the salt stays behind and concentrates over geological time.",
        "everyday_science",
        "ocean sea water salty salt taste oceans seas",
    ),
    (
        "twinkling stars",
        "EXPLAINS_WHY",
        "Earth's turbulent atmosphere refracts starlight",
        "Stars are so far away that they appear as tiny point sources of light. As their light passes through moving layers of Earth's atmosphere with different temperatures and densities, refraction bends the light rapidly, making stars appear to twinkle.",
        "everyday_science",
        "star stars twinkle twinkling night sky atmosphere planets",
    ),
    (
        "hiccups",
        "EXPLAINS_WHY",
        "involuntary spasms of the diaphragm and sudden glottis closure",
        "Hiccups are caused by sudden, involuntary contractions of the diaphragm muscle (often triggered by eating quickly, carbonated drinks, or temperature shifts), immediately followed by the vocal cords snapping shut to create the 'hic' sound.",
        "everyday_biology",
        "hiccup hiccups diaphragm spasm sound",
    ),
    (
        "soap cleans grease",
        "EXPLAINS_WHY",
        "amphiphilic soap molecules form micelles around oil droplets",
        "Each soap molecule has a water-loving (hydrophilic) head and an oil-loving (hydrophobic) tail. The tails attach to grease and surround it in tiny spheres called micelles, allowing water to rinse the trapped oil away.",
        "everyday_science",
        "soap clean cleans grease oil dirt wash washing water",
    ),
    (
        "thunder follows lightning",
        "EXPLAINS_WHY",
        "light travels nearly a million times faster than sound",
        "Lightning heats the air instantaneously to about 30,000°C, creating a shockwave (thunder) at the exact same moment. You see the flash first because light travels at ~300,000 km/s while sound travels at only ~343 m/s (about 3 seconds per kilometer).",
        "everyday_science",
        "thunder lightning flash sound delay after storm",
    ),
    (
        "coffee keeps you awake",
        "EXPLAINS_WHY",
        "caffeine blocks adenosine sleep-pressure receptors in the brain",
        "Throughout the day, a chemical called adenosine builds up in the brain and binds to receptors that signal drowsiness. Caffeine has a similar shape and blocks those receptors without activating them, temporarily masking fatigue.",
        "everyday_biology",
        "coffee caffeine awake alert sleep tired energy",
    ),
    (
        "rainbows form",
        "EXPLAINS_WHY",
        "refraction, internal reflection, and dispersion of sunlight in raindrops",
        "When sunlight enters spherical raindrops, each color bends (refracts) at a slightly different angle, reflects off the back of the droplet, and bends again as it exits — separating white light into a spectrum arc.",
        "everyday_science",
        "rainbow rainbows form appear rain sun colors spectrum",
    ),
    (
        "apples turn brown",
        "EXPLAINS_WHY",
        "polyphenol oxidase enzyme oxidizes compounds when exposed to oxygen",
        "Slicing an apple damages cells and exposes natural phenolic compounds to oxygen in the air. An enzyme called polyphenol oxidase rapidly converts them into brown melanin pigments; lemon juice slows this by lowering pH.",
        "everyday_science",
        "apple apples brown slice cut turn oxidize oxidation",
    ),
    # --- Everyday Tools & Objects (USED_FOR / CAPABLE_OF) ---
    (
        "hammer",
        "USED_FOR",
        "driving nails, shaping materials, and breaking objects apart",
        "A hammer is a handheld impact tool used for driving nails into wood, fitting parts together, forging metal, or prying nails out with a claw head.",
        "everyday_objects",
        "hammer used for tool nail nails",
    ),
    (
        "umbrella",
        "USED_FOR",
        "shielding a person from rain or direct sunlight",
        "An umbrella is a collapsible canopy held over your head to protect against rain or block harsh sunlight.",
        "everyday_objects",
        "umbrella used for rain sun shelter",
    ),
    (
        "compass",
        "USED_FOR",
        "finding magnetic north and navigating directions",
        "A compass uses a magnetized needle that aligns with Earth's magnetic field to indicate north, south, east, and west for navigation.",
        "everyday_objects",
        "compass used for direction north navigate navigation",
    ),
    (
        "refrigerator",
        "USED_FOR",
        "slowing bacterial growth to keep food fresh longer",
        "A refrigerator removes heat from an insulated compartment using a vapor-compression cycle, keeping food cold (~4°C) to dramatically slow spoilage and bacterial growth.",
        "everyday_objects",
        "refrigerator fridge used for food cold fresh",
    ),
    (
        "vaccine",
        "USED_FOR",
        "training the immune system to recognize a pathogen safely",
        "A vaccine introduces a harmless piece or weakened form of a pathogen so your immune system builds memory cells and antibodies in advance, protecting you if you encounter the real infection later.",
        "everyday_biology",
        "vaccine vaccines used for work immune disease infection",
    ),
    # --- Practical Human Advice, Problem-Solving & Everyday Reasoning (HELPS_WITH) ---
    (
        "exam stress and fatigue",
        "HELPS_WITH",
        "sleep consolidation, active recall, and calm pacing",
        "When you're tired before a big exam, prioritize sleep over all-night cramming — memory consolidation happens during sleep and fatigue hurts recall. Do a focused 25-minute active-recall review of high-yield concepts, pack everything tonight, hydrate, and get 7–8 hours of rest.",
        "practical_advice",
        "exam test tired stressed tomorrow study cramming sleep should do",
    ),
    (
        "trouble sleeping insomnia",
        "HELPS_WITH",
        "dim lights, cool room, consistent wake time, and stepping out of bed if awake",
        "If you can't sleep, dim screens/blue light, keep the room cool and dark, avoid caffeine late in the day, and try slow breathing (4s inhale, 6s exhale). If you're still awake after ~20 minutes, step out of bed to do something quiet in dim light until drowsy.",
        "practical_advice",
        "cant sleep trouble sleeping insomnia awake night fall asleep advice",
    ),
    (
        "procrastination and focus",
        "HELPS_WITH",
        "shrinking the first step to 5 minutes and removing distractions",
        "Procrastination is usually emotional friction rather than laziness. Break the task into one tiny 5-minute starter step, put your phone in another room, set a 20–25 minute timer, and focus only on starting rather than finishing perfectly.",
        "practical_advice",
        "procrastinate procrastination focus distracted focus study work motivation stuck",
    ),
    (
        "learning a new skill",
        "HELPS_WITH",
        "deliberate practice, spaced repetition, and immediate feedback",
        "The fastest way to learn a new skill is spaced, active practice with tight feedback loops: build small real projects early, test yourself instead of passively rereading, sleep between sessions, and focus on the 20% of fundamentals used 80% of the time.",
        "practical_advice",
        "learn learning new skill faster better master study practice",
    ),
    (
        "public speaking nerves",
        "HELPS_WITH",
        "slowing breathing, rehearsing the opening minute, and focusing on helping the audience",
        "For public speaking nerves, memorize and rehearse your first 60 seconds out loud until it feels automatic, pause and exhale slowly before starting, make friendly eye contact with one person per thought, and shift focus from judging yourself to delivering one clear message.",
        "practical_advice",
        "public speaking presentation nervous speech audience anxiety tips",
    ),
    (
        "gift for astronomy lover",
        "HELPS_WITH",
        "stargazing binoculars, star map, red flashlight, or astronomy book",
        "Great gifts for someone who loves astronomy include 10x50 stargazing binoculars (often easier and more versatile than a cheap starter telescope), a planisphere star map, a red-light night-vision flashlight, a custom star chart of a meaningful date, or a classic book like Carl Sagan's Cosmos.",
        "practical_advice",
        "gift present astronomy space stars lover telescope recommend idea",
    ),
]


class VitaCommonsenseGraph:
    """SQLite-backed commonsense causal & practical reasoning cartridge."""

    def __init__(self, con: sqlite3.Connection, readonly: bool = False):
        self.con = con
        self.readonly = readonly
        if not readonly:
            self.con.executescript(COMMONSENSE_SCHEMA_SQL)
            cnt = int(self.con.execute("SELECT COUNT(*) FROM commonsense_rules").fetchone()[0])
            if cnt == 0:
                self.con.executemany(
                    "INSERT INTO commonsense_rules(concept, relation, target, explanation, domain, keywords) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    SEED_COMMONSENSE_RULES,
                )
                self.con.commit()
        self._cache: List[Tuple[str, str, str, str, str, Set[str]]] = []
        self._load_cache()

    def _load_cache(self) -> None:
        self._cache.clear()
        try:
            rows = self.con.execute(
                "SELECT concept, relation, target, explanation, domain, keywords FROM commonsense_rules"
            ).fetchall()
            for r in rows:
                kws = set(tokenize_clean(f"{r[0]} {r[5]}"))
                self._cache.append((str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), kws))
        except sqlite3.OperationalError:
            pass

    def count(self) -> int:
        return len(self._cache)

    def teach_causal_rule(
        self,
        concept: str,
        relation: str,
        target: str,
        explanation: str,
        domain: str = "personal_commonsense",
    ) -> None:
        if self.readonly:
            return
        kws = " ".join(tokenize_clean(f"{concept} {target} {explanation}"))
        self.con.execute(
            "INSERT INTO commonsense_rules(concept, relation, target, explanation, domain, keywords) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (concept.strip(), relation.upper(), target.strip(), explanation.strip(), domain, kws),
        )
        self.con.commit()
        self._load_cache()

    def query(self, user_text: str) -> Optional[CommonsenseHit]:
        """Match everyday causal ('why ...'), tool ('used for'), or practical advice queries."""
        ql = user_text.strip().lower()
        toks = set(tokenize_clean(user_text))
        if not toks or not self._cache:
            return None

        # Only trigger commonsense graph for causal/practical/tool intents (never hijack encyclopedic queries)
        is_why = ql.startswith(("why ", "how come ", "what makes ", "what causes "))
        is_used = any(p in ql for p in ("used for", "what is a ", "what's a ", "purpose of"))
        is_advice = any(
            p in ql
            for p in (
                "what should i do", "any tips", "advice", "help me", "good gift",
                "can't sleep", "cant sleep", "stressed", "procrastinat", "how do i ",
                "how can i ", "how to ", "recommend",
            )
        )
        if not (is_why or is_used or is_advice):
            return None

        best: Optional[CommonsenseHit] = None
        for concept, rel, target, expl, dom, kws in self._cache:
            # Filter by relation compatibility
            if is_why and rel not in ("EXPLAINS_WHY", "CAUSES"):
                continue
            if is_advice and rel not in ("HELPS_WITH", "EXPLAINS_WHY"):
                continue
            if is_used and not is_why and not is_advice and rel != "USED_FOR":
                continue

            overlap = toks & kws
            if not overlap:
                continue
            # Require at least 2 distinct keyword hits (or 1 exact concept word for USED_FOR tool queries)
            min_hits = 1 if (rel == "USED_FOR" and concept in toks) else 2
            if len(overlap) < min_hits:
                continue

            # Weighted match score favoring high coverage of query tokens + exact concept terms
            concept_toks = set(tokenize_clean(concept))
            c_ov = len(toks & concept_toks)
            score = 2.0 * len(overlap) + 2.5 * c_ov + (len(overlap) / max(1, len(toks))) * 3.0
            if best is None or score > best.score:
                best = CommonsenseHit(
                    concept=concept,
                    relation=rel,
                    target=target,
                    explanation=expl,
                    domain=dom,
                    score=score,
                )

        if best is not None and best.score >= 5.2:
            return best
        return None
