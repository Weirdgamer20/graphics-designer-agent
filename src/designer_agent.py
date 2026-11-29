"""YouTube Thumbnail Designer Agent powered by The Fundamentals of Graphic Design RAG."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.rag_pipeline import GraphicDesignRAG, RetrievalResult

NICHE_PALETTES: dict[str, dict[str, Any]] = {
    "tech": {
        "bg_primary": "#0B1020",
        "bg_secondary": "#162447",
        "accent": "#00E5FF",
        "accent_alt": "#FF2E63",
        "text_primary": "#FFFFFF",
        "text_muted": "#B8C7E0",
        "badge_bg": "#00E5FF",
        "badge_text": "#0B1020",
        "mood": "High-contrast futuristic clarity (RGB screen-native luminescence)",
    },
    "finance": {
        "bg_primary": "#0D1B1E",
        "bg_secondary": "#1B3A36",
        "accent": "#2EE59D",
        "accent_alt": "#FFD166",
        "text_primary": "#FFFFFF",
        "text_muted": "#CBE4DC",
        "badge_bg": "#FFD166",
        "badge_text": "#0D1B1E",
        "mood": "Authoritative wealth & growth contrast",
    },
    "education": {
        "bg_primary": "#141824",
        "bg_secondary": "#283044",
        "accent": "#FFB703",
        "accent_alt": "#FB8500",
        "text_primary": "#FFFFFF",
        "text_muted": "#D8DFEE",
        "badge_bg": "#FFB703",
        "badge_text": "#141824",
        "mood": "Warm editorial clarity with focal yellow callout",
    },
    "gaming": {
        "bg_primary": "#13091F",
        "bg_secondary": "#2D114D",
        "accent": "#FF2A85",
        "accent_alt": "#39FF14",
        "text_primary": "#FFFFFF",
        "text_muted": "#E2D4F0",
        "badge_bg": "#FF2A85",
        "badge_text": "#FFFFFF",
        "mood": "Hyper-saturated neon tension and dynamic energy",
    },
    "editorial": {
        "bg_primary": "#111111",
        "bg_secondary": "#222222",
        "accent": "#FF3B30",
        "accent_alt": "#F5F5F0",
        "text_primary": "#F5F5F0",
        "text_muted": "#BDBDB5",
        "badge_bg": "#FF3B30",
        "badge_text": "#FFFFFF",
        "mood": "Swiss/Modernist typographic discipline with bold red focal block",
    },
    "street_pop": {
        "bg_primary": "#FFF3B0",
        "bg_secondary": "#A5F3FC",
        "accent": "#FFD60A",
        "accent_alt": "#FF3366",
        "text_primary": "#FFFFFF",
        "text_muted": "#0F172A",
        "badge_bg": "#FF3366",
        "badge_text": "#FFFFFF",
        "bright": True,
        "mood": "Vibrant street-food energy: high-chroma mango yellow, tropical turquoise, and chili coral",
    },
}

LAYOUT_ARCHETYPES: dict[str, dict[str, str]] = {
    "split_contrast": {
        "name": "Asymmetric Split Contrast",
        "rationale": "Uses strong left-to-right reading hierarchy: bold typographic hook on the left 55% and focal visual/subject on the right, keeping bottom-right safe from YouTube's timestamp.",
    },
    "hero_spotlight": {
        "name": "Hero Spotlight & Bold Type",
        "rationale": "Creates immediate figure-ground separation with a radial focal glow and oversized display typography that remains legible at mobile feed scale.",
    },
    "editorial_bold": {
        "name": "Modernist Swiss Grid",
        "rationale": "Applies modernist grid structure, geometric colour blocks, and stark typographic contrast to communicate authority and clarity in under 0.5 seconds.",
    },
    "before_after": {
        "name": "Dual-State Comparison",
        "rationale": "Leverages visual rhetoric and contrast (Chapter 2/3) by juxtaposing two opposing states separated by a sharp diagonal or vertical tension line.",
    },
}

STOP_WORDS = {
    "how", "to", "the", "a", "an", "in", "on", "for", "of", "with", "and",
    "or", "is", "are", "this", "that", "your", "my", "you", "we", "i", "why",
    "what", "when", "using", "from", "into", "about", "make", "build", "create",
}


@dataclass
class CitedPrinciple:
    """A graphic design principle retrieved from the textbook."""

    pillar: str
    chapter: str
    section: str
    pages: str
    score: float
    excerpt: str


@dataclass
class ThumbnailDesignSpec:
    """Complete art direction and layout specification for a YouTube thumbnail."""

    video_title: str
    niche: str
    layout: str
    hook_text: str
    sub_label: str
    kicker_badge: str
    palette: dict[str, Any]
    typography: dict[str, str]
    composition: dict[str, str]
    visual_metaphor: str
    safe_zone_notes: str
    principles: list[CitedPrinciple] = field(default_factory=list)


def infer_niche(title: str, topic: str = "") -> str:
    """Infer the closest visual niche from title/topic keywords."""
    text = f"{title} {topic}".lower()
    if any(k in text for k in ("ai", "code", "python", "rag", "agent", "tech", "app", "software", "llm")):
        return "tech"
    if any(k in text for k in ("money", "stock", "invest", "finance", "business", "crypto", "income", "profit")):
        return "finance"
    if any(k in text for k in ("game", "gaming", "minecraft", "valorant", "fps", "boss", "stream")):
        return "gaming"
    if any(k in text for k in ("design", "typography", "history", "documentary", "art", "minimal", "story")):
        return "editorial"
    return "education"


def distill_hook_text(title: str, custom_hook: str | None = None) -> tuple[str, str]:
    """Distill a YouTube title into a punchy 2-4 word thumbnail hook and short sub-label."""
    if custom_hook and custom_hook.strip():
        hook = " ".join(custom_hook.strip().upper().split()[:5])
        return hook, ""

    # Extract numbers or strong punchy words
    cleaned = re.sub(r"[^\w\s!?$%+.-]", "", title)
    words = cleaned.split()
    if len(words) <= 4:
        return " ".join(words).upper(), ""

    key_words = [w for w in words if w.lower() not in STOP_WORDS]
    chosen = (key_words[:3] if len(key_words) >= 2 else words[:3])
    hook = " ".join(chosen).upper()

    remaining = [w for w in words if w not in chosen][:4]
    sub_label = " ".join(remaining)
    return hook, sub_label


class ThumbnailDesignerAgent:
    """Graphic designer agent grounded in The Fundamentals of Graphic Design RAG."""

    def __init__(self, rag: GraphicDesignRAG | None = None) -> None:
        self.rag = rag or GraphicDesignRAG()

    def retrieve_design_principles(
        self, title: str, topic: str = "", style: str = ""
    ) -> list[CitedPrinciple]:
        """Query the RAG vector store across 5 core graphic design pillars."""
        context = f"{title} {topic} {style}".strip()
        pillar_queries = [
            ("Typography & Hierarchy", f"typography hierarchy legibility scale contrast {context}"),
            ("Colour & Screen Contrast", f"colour theory RGB contrast saturation visual impact {context}"),
            ("Semiotics & Meaning", f"semiotics visual metaphor layers of meaning wit {context}"),
            ("Composition & Art Direction", f"art direction composition layout grid balance screen design {context}"),
            ("Brief & Problem Solving", f"the brief target audience communicating message clearly {context}"),
        ]

        seen_ids: set[str] = set()
        principles: list[CitedPrinciple] = []
        for pillar, q in pillar_queries:
            hits: list[RetrievalResult] = self.rag.search(q, top_k=2)
            for hit in hits:
                if hit.chunk.chunk_id in seen_ids:
                    continue
                seen_ids.add(hit.chunk.chunk_id)
                pages = (
                    f"p. {hit.chunk.page_start}"
                    if hit.chunk.page_start == hit.chunk.page_end
                    else f"pp. {hit.chunk.page_start}-{hit.chunk.page_end}"
                )
                snippet = " ".join(hit.chunk.text.split())
                if len(snippet) > 320:
                    snippet = snippet[:317].rsplit(" ", 1)[0] + "..."
                principles.append(
                    CitedPrinciple(
                        pillar=pillar,
                        chapter=hit.chunk.chapter,
                        section=hit.chunk.section,
                        pages=pages,
                        score=round(hit.score, 3),
                        excerpt=snippet,
                    )
                )
                break  # 1 best unique chunk per pillar
        return principles

    def design_thumbnail(
        self,
        video_title: str,
        topic: str = "",
        niche: str | None = None,
        layout: str = "split_contrast",
        hook_text: str | None = None,
        kicker_badge: str = "PRO GUIDE",
        visual_metaphor: str = "",
    ) -> ThumbnailDesignSpec:
        """Create a complete, RAG-grounded YouTube thumbnail design specification."""
        chosen_niche = niche if niche in NICHE_PALETTES else infer_niche(video_title, topic)
        chosen_layout = layout if layout in LAYOUT_ARCHETYPES else "split_contrast"
        palette = NICHE_PALETTES[chosen_niche]
        hook, sub_label = distill_hook_text(video_title, hook_text)
        principles = self.retrieve_design_principles(video_title, topic, chosen_layout)

        metaphor = visual_metaphor.strip() or (
            f"Use a single unmistakable focal object/portrait paired with high-contrast "
            f"typographic tension to visually anchor '{hook}'."
        )

        return ThumbnailDesignSpec(
            video_title=video_title,
            niche=chosen_niche,
            layout=chosen_layout,
            hook_text=hook,
            sub_label=sub_label,
            kicker_badge=kicker_badge.upper()[:24],
            palette=palette,
            typography={
                "display_font": "Impact / Arial Black / Segoe UI Black (ultra-bold condensed/geometric sans)",
                "secondary_font": "Segoe UI / Bahnschrift (clean humanist sans for kicker & sub-label)",
                "hierarchy_rule": "Display hook occupies ~35-45% of canvas height; maximum 2-4 words for instant mobile readability.",
            },
            composition={
                "canvas": "1280x720 (16:9 YouTube standard)",
                "archetype": LAYOUT_ARCHETYPES[chosen_layout]["name"],
                "rationale": LAYOUT_ARCHETYPES[chosen_layout]["rationale"],
                "focal_flow": "Kicker Badge -> Display Hook -> Focal Visual / Subject",
            },
            visual_metaphor=metaphor,
            safe_zone_notes=(
                "Keep bottom-right corner (approx. 220x70px) free of essential text or faces "
                "to avoid overlap with YouTube's video duration timestamp badge."
            ),
            principles=principles,
        )


def format_design_brief_markdown(spec: ThumbnailDesignSpec) -> str:
    """Format a ThumbnailDesignSpec as a readable Markdown art direction brief."""
    lines = [
        f"# YouTube Thumbnail Design Brief: {spec.video_title}",
        "",
        f"- **Niche:** `{spec.niche}` ({spec.palette['mood']})",
        f"- **Layout Archetype:** `{spec.layout}` — {spec.composition['archetype']}",
        f"- **Canvas:** {spec.composition['canvas']}",
        "",
        "## 1. Copy & Typographic Hierarchy",
        f"- **Kicker Badge:** `{spec.kicker_badge}`",
        f"- **Primary Hook Text:** `{spec.hook_text}`",
        f"- **Sub-label:** `{spec.sub_label or '(none — minimal 2-element lockup)'}`",
        f"- **Display Font:** {spec.typography['display_font']}",
        f"- **Hierarchy Rule:** {spec.typography['hierarchy_rule']}",
        "",
        "## 2. Colour Palette (RGB Screen-Native)",
        f"- **Background Primary:** `{spec.palette['bg_primary']}`",
        f"- **Background Secondary:** `{spec.palette['bg_secondary']}`",
        f"- **Primary Accent:** `{spec.palette['accent']}`",
        f"- **Secondary Accent:** `{spec.palette['accent_alt']}`",
        f"- **Primary Text:** `{spec.palette['text_primary']}`",
        "",
        "## 3. Composition & Visual Metaphor",
        f"- **Rationale:** {spec.composition['rationale']}",
        f"- **Focal Flow:** {spec.composition['focal_flow']}",
        f"- **Visual Metaphor:** {spec.visual_metaphor}",
        f"- **YouTube Safe Zone:** {spec.safe_zone_notes}",
        "",
        "## 4. Grounding from *The Fundamentals of Graphic Design* (RAG)",
    ]
    for p in spec.principles:
        lines.extend(
            [
                f"### {p.pillar} (Score: {p.score})",
                f"- **Source:** {p.chapter} > {p.section} ({p.pages})",
                f"> {p.excerpt}",
                "",
            ]
        )
    return "\n".join(lines)


def spec_to_dict(spec: ThumbnailDesignSpec) -> dict[str, Any]:
    """Serialize ThumbnailDesignSpec to a JSON-compatible dictionary."""
    return asdict(spec)
