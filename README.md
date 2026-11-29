# YouTube Thumbnail Designer Agent (Graphic Design RAG)

A local, zero-API-key **YouTube Thumbnail Designer Agent** powered by a hybrid vector-embedding RAG pipeline over *The Fundamentals of Graphic Design*.

## Features

- **Section-Aware PDF Ingestion** ([src/ingest_pdf.py](src/ingest_pdf.py)): Extracts textbook pages with chapter and section metadata from the table of contents.
- **Hybrid Vector RAG Pipeline** ([src/rag_pipeline.py](src/rag_pipeline.py)): Local `BAAI/bge-small-en-v1.5` embeddings (`fastembed`) + lexical IDF scoring for fast, accurate retrieval of typography, colour theory, semiotics, and art direction principles.
- **Thumbnail Designer Agent** ([src/designer_agent.py](src/designer_agent.py)): Queries 5 core design pillars and generates a structured `ThumbnailDesignSpec` and cited Markdown design brief.
- **1280×720 Thumbnail Renderer** ([src/renderer.py](src/renderer.py)): Renders high-contrast YouTube thumbnails across 4 layout archetypes (`split_contrast`, `hero_spotlight`, `editorial_bold`, `before_after`), supporting custom subject images (`--image`) and full-bleed AI backgrounds (`--bg-image`) with contrast scrims and YouTube timestamp safe zones.
- **Antigravity Skill Integration** ([.agent/skills/youtube-thumbnail-designer/SKILL.md](.agent/skills/youtube-thumbnail-designer/SKILL.md)): Automates the full workflow inside Antigravity using built-in AI and `image-generator` with no external API keys.

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\pip install -r requirements.txt
   ```
2. Place `epdf-pub_the-fundamentals-of-graphic-design.pdf` in the project root and build the local vector store:
   ```bash
   python -m src.ingest_pdf
   python -m src.rag_pipeline
   ```

## Usage

**Query graphic design principles:**
```bash
python -m src.cli query "semiotics visual metaphor and colour contrast" --top-k 5
```

**Design & render a 1280×720 YouTube thumbnail:**
```bash
python -m src.cli design \
  --title "How I Built a Pro Graphic Designer AI Agent" \
  --topic "RAG vector embeddings for YouTube thumbnails" \
  --hook "AI DESIGN AGENT" \
  --badge "RAG + DESIGN" \
  --variants 2
```

**Run tests:**
```bash
python -m unittest discover -s tests -v
```
