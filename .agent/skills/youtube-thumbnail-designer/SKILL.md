---
name: youtube-thumbnail-designer
description: Designs high-CTR 1280x720 YouTube thumbnails grounded in The Fundamentals of Graphic Design RAG vector store using Antigravity's built-in AI and image-generator (zero external API keys required). Use whenever the user asks to design, ideate, critique, or render a YouTube thumbnail in this workspace.
---

# Automated Antigravity YouTube Thumbnail Designer

This workspace runs a **zero-API-key, fully automated Antigravity AI pipeline** grounded in *The Fundamentals of Graphic Design* (`epdf-pub_the-fundamentals-of-graphic-design.pdf`).

## Automated End-to-End Pipeline

When the user asks for a YouTube thumbnail (giving a video title, topic, or rough idea), execute these steps automatically:

1. **Retrieve Grounded Graphic Design Principles (Local RAG)**
   Query the local vector store (`BAAI/bge-small-en-v1.5`) for typography, colour, semiotics, wit & humour, and art direction rules relevant to the video:
   ```powershell
   .venv\Scripts\python.exe -m src.cli query "<video topic + visual style>" --top-k 5
   ```

2. **Synthesize Art Direction (Antigravity AI)**
   Using the retrieved textbook principles, decide:
   - **Hook Text**: 2–4 punchy, high-curiosity words (never repeat the full title).
   - **Kicker Badge**: 1–2 word category/status tag (e.g. `PRO GUIDE`, `DEEP DIVE`, `NEW`).
   - **Colour & Niche**: `tech`, `finance`, `education`, `gaming`, or `editorial`.
   - **Visual Metaphor**: A single unmistakable focal subject placed on the **right side** of a 16:9 frame, leaving the **left 55%** dark/uncluttered for bold typography and keeping the **bottom-right corner** clear for YouTube's timestamp badge.

3. **Generate Bespoke Focal Visual (Antigravity `image-generator` Subagent — No API Key Needed)**
   Invoke the built-in `image-generator` subagent with a 16:9 composition prompt:
   - Specify **NO text, NO letters, NO words** in the generated image (typography is rendered crisply by `src/renderer.py`).
   - Place the main subject/illustration on the **right half** of the frame with dramatic lighting and a clean dark/negative-space left side.
   - Save the generated image into `outputs/assets/<slug>_bg.png`.

4. **Composite 1280x720 Thumbnail + Design Brief**
   Run the local renderer with `--bg-image` so crisp display typography, contrast scrim, kicker badge, and safe zones are applied automatically:
   ```powershell
   .venv\Scripts\python.exe -m src.cli design `
     --title "<YouTube Video Title>" `
     --topic "<Topic / Context>" `
     --niche "<niche>" `
     --hook "<2-4 WORD HOOK>" `
     --badge "<KICKER>" `
     --metaphor "<Visual metaphor used>" `
     --bg-image "outputs/assets/<slug>_bg.png"
   ```

5. **Visual QA**
   Inspect the final rendered PNG in `outputs/` with `read_file` to verify contrast, legibility at mobile scale, and bottom-right safe-zone clearance before presenting it to the user.
