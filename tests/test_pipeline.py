"""Unit and integration tests for the Graphic Design RAG & Thumbnail Designer Agent."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from src.designer_agent import ThumbnailDesignerAgent, format_design_brief_markdown
from src.rag_pipeline import GraphicDesignRAG
from src.renderer import CANVAS_HEIGHT, CANVAS_WIDTH, render_thumbnail

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestGraphicDesignPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rag = GraphicDesignRAG()
        cls.agent = ThumbnailDesignerAgent(rag=cls.rag)

    def test_rag_excludes_index_and_returns_relevant_sections(self) -> None:
        hits = self.rag.search("typography hierarchy legibility contrast", top_k=5)
        self.assertGreaterEqual(len(hits), 3)
        for hit in hits:
            self.assertNotEqual(hit.chunk.chapter, "Index")
            self.assertGreater(hit.score, 0.3)

    def test_designer_agent_generates_spec_with_citations(self) -> None:
        spec = self.agent.design_thumbnail(
            video_title="How I Built an AI Agent With RAG in Python",
            topic="Vector embeddings and LLM architecture tutorial",
            layout="split_contrast",
        )
        self.assertEqual(spec.niche, "tech")
        self.assertGreaterEqual(len(spec.principles), 3)
        self.assertLessEqual(len(spec.hook_text.split()), 5)
        brief = format_design_brief_markdown(spec)
        self.assertIn("The Fundamentals of Graphic Design", brief)

    def test_renderer_outputs_exact_youtube_dimensions(self) -> None:
        spec = self.agent.design_thumbnail(
            video_title="Stop Making Boring YouTube Thumbnails",
            niche="editorial",
            layout="editorial_bold",
            hook_text="FIX YOUR DESIGN",
        )
        out_path = ROOT_DIR / "outputs" / "_test_thumbnail.png"
        bg_path = ROOT_DIR / "outputs" / "_test_bg.png"
        try:
            Image.new("RGB", (640, 360), (40, 60, 90)).save(bg_path)
            render_thumbnail(spec, out_path, bg_image_path=bg_path)
            self.assertTrue(out_path.exists())
            with Image.open(out_path) as img:
                self.assertEqual(img.size, (CANVAS_WIDTH, CANVAS_HEIGHT))
        finally:
            if out_path.exists():
                out_path.unlink()
            if bg_path.exists():
                bg_path.unlink()


if __name__ == "__main__":
    unittest.main()
