"""CLI entry point for the Graphic Design RAG & YouTube Thumbnail Designer Agent."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.designer_agent import (
    LAYOUT_ARCHETYPES,
    NICHE_PALETTES,
    ThumbnailDesignerAgent,
    format_design_brief_markdown,
    spec_to_dict,
)
from src.rag_pipeline import GraphicDesignRAG
from src.renderer import render_thumbnail

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "thumbnail"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YouTube Thumbnail Designer Agent powered by The Fundamentals of Graphic Design RAG"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Query RAG directly
    q_parser = sub.add_parser("query", help="Search graphic design principles from the PDF vector store")
    q_parser.add_argument("text", help="Design question or topic")
    q_parser.add_argument("--top-k", type=int, default=5, help="Number of results")

    # Design & render thumbnail
    d_parser = sub.add_parser("design", help="Design and render a 1280x720 YouTube thumbnail")
    d_parser.add_argument("--title", required=True, help="YouTube video title")
    d_parser.add_argument("--topic", default="", help="Optional extra context or topic description")
    d_parser.add_argument("--niche", choices=sorted(NICHE_PALETTES.keys()), default=None)
    d_parser.add_argument("--layout", choices=sorted(LAYOUT_ARCHETYPES.keys()), default="split_contrast")
    d_parser.add_argument("--hook", default=None, help="Override 2-4 word thumbnail hook text")
    d_parser.add_argument("--badge", default="PRO GUIDE", help="Top-left kicker badge text")
    d_parser.add_argument("--metaphor", default="", help="Visual metaphor note for the brief")
    d_parser.add_argument("--image", default=None, help="Optional path to subject/portrait/screenshot PNG/JPG")
    d_parser.add_argument("--bg-image", default=None, help="Optional path to full-bleed 16:9 AI background image")
    d_parser.add_argument("--variants", type=int, default=1, help="Number of layout variants to render (1-3)")

    args = parser.parse_args()

    if args.command == "query":
        rag = GraphicDesignRAG()
        hits = rag.search(args.text, top_k=args.top_k)
        for i, h in enumerate(hits, 1):
            print(f"\n[{i}] Score={h.score:.3f} | {h.chunk.chapter} > {h.chunk.section} (pp. {h.chunk.page_start}-{h.chunk.page_end})")
            print(h.chunk.text)
        return

    if args.command == "design":
        agent = ThumbnailDesignerAgent()
        slug = _slugify(args.title)
        subject_path = Path(args.image) if args.image else None
        bg_path = Path(args.bg_image) if args.bg_image else None

        layouts_to_render = [args.layout]
        if args.variants > 1:
            alt_layouts = [k for k in LAYOUT_ARCHETYPES if k != args.layout]
            layouts_to_render.extend(alt_layouts[: min(args.variants - 1, len(alt_layouts))])

        for idx, layout_name in enumerate(layouts_to_render, 1):
            spec = agent.design_thumbnail(
                video_title=args.title,
                topic=args.topic,
                niche=args.niche,
                layout=layout_name,
                hook_text=args.hook,
                kicker_badge=args.badge,
                visual_metaphor=args.metaphor,
            )
            suffix = "" if len(layouts_to_render) == 1 else f"_v{idx}_{layout_name}"
            png_path = OUTPUT_DIR / f"{slug}{suffix}.png"
            brief_path = OUTPUT_DIR / f"{slug}{suffix}_brief.md"
            spec_path = OUTPUT_DIR / f"{slug}{suffix}_spec.json"

            render_thumbnail(spec, png_path, subject_image_path=subject_path, bg_image_path=bg_path)
            brief_path.write_text(format_design_brief_markdown(spec), encoding="utf-8")
            spec_path.write_text(json.dumps(spec_to_dict(spec), indent=2, ensure_ascii=False), encoding="utf-8")

            print(f"Rendered thumbnail: {png_path}")
            print(f"Saved design brief: {brief_path}")
            print(f"Saved spec JSON:    {spec_path}")


if __name__ == "__main__":
    main()
