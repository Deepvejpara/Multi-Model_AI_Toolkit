"""
story_chain.py — Task 8: Chained Story Image Creator with Checkpoint, Retries & Placeholder Fallback.
"""

import html
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from llm_client import (
    ProviderError,
    generate_image_cloudflare,
    get_structured,
    make_placeholder_image,
)
from schemas import StoryPlan

OUTPUTS_DIR = Path("outputs")
CHECKPOINT_PATH = OUTPUTS_DIR / "story_checkpoint.json"


def _save_checkpoint(state: Dict[str, Any], path: Path = CHECKPOINT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def load_checkpoint(path: Path = CHECKPOINT_PATH) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def build_storybook_html(state: Dict[str, Any], out_path: Path = OUTPUTS_DIR / "storybook.html") -> Path:
    plan = state["story_plan"]
    cards_html = []
    for scene in plan["scenes"]:
        num = scene["scene_number"]
        img_file = state["images"].get(str(num), "")
        img_rel = Path(img_file).name if img_file else ""
        cards_html.append(
            f"""
            <article class="scene">
              <h2>Scene {num}: {html.escape(scene['title'])}</h2>
              <img src="{html.escape(img_rel)}" alt="Scene {num}" />
              <p class="narration">{html.escape(scene['narration'])}</p>
              <details><summary>Image Prompt</summary><code>{html.escape(state['final_prompts'].get(str(num), scene['image_prompt']))}</code></details>
            </article>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(plan['title'])}</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; background: #faf8f5; color: #222; }}
  h1 {{ text-align: center; color: #1b3a4b; }}
  .meta {{ background: #eef3f7; padding: 1rem; border-radius: 8px; margin-bottom: 2rem; font-family: system-ui, sans-serif; font-size: 0.92rem; }}
  .scene {{ background: #fff; padding: 1.5rem; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); margin-bottom: 2rem; }}
  .scene img {{ width: 100%; border-radius: 8px; margin: 0.75rem 0; }}
  .narration {{ font-size: 1.1rem; line-height: 1.65; }}
  details {{ margin-top: 0.75rem; font-family: system-ui, sans-serif; font-size: 0.85rem; color: #555; }}
</style>
</head>
<body>
  <h1>{html.escape(plan['title'])}</h1>
  <div class="meta">
    <strong>Art Style:</strong> {html.escape(plan['art_style'])}<br/>
    <strong>Consistent Character Sheet:</strong> {html.escape(plan['character_description'])}
  </div>
  {''.join(cards_html)}
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def run_story_chain(
    provider: str,
    idea: str,
    art_style: str,
    num_scenes: int = 3,
    resume: bool = False,
    model: Optional[str] = None,
    status_callback: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    def notify(step: str, msg: str):
        if status_callback:
            status_callback(step, msg)

    state: Dict[str, Any] = {}
    if resume:
        loaded = load_checkpoint()
        if loaded:
            state = loaded
            notify("checkpoint", "Resumed from existing story_checkpoint.json")

    if not state:
        state = {
            "idea": idea,
            "art_style": art_style,
            "num_scenes": num_scenes,
            "story_plan": None,
            "final_prompts": {},
            "images": {},
            "errors": [],
            "metrics": {},
            "storybook_html": None,
        }

    if not state.get("story_plan"):
        notify("step_1", "Generating structured story plan JSON (3-4 scenes)...")
        prompt = (
            f"Create a {num_scenes}-scene illustrated short story based on this idea: '{idea}'.\n"
            f"Art style: '{art_style}'.\n"
            "Define a vivid, specific `character_description` (age, clothes, hair, colors, accessories) "
            "and keep the protagonist visually identical in every scene's `image_prompt`."
        )
        plan, meta = get_structured(
            provider=provider,
            model_cls=StoryPlan,
            messages=[{"role": "user", "content": prompt}],
            max_retries=3,
            model=model,
            temperature=0.7,
            task="story_chain_plan",
        )
        state["story_plan"] = plan.model_dump()
        state["metrics"]["story_plan"] = meta
        _save_checkpoint(state)
        notify("step_1", f"Story plan validated ({len(plan.scenes)} scenes) & checkpointed.")
    else:
        notify("step_1", "Loaded story plan from checkpoint.")

    plan_dict = state["story_plan"]
    char_desc = plan_dict["character_description"]
    style_desc = plan_dict["art_style"]
    for scene in plan_dict["scenes"]:
        key = str(scene["scene_number"])
        if key not in state["final_prompts"]:
            full_prompt = (
                f"{style_desc} illustration. Consistent character: {char_desc}. "
                f"Scene action: {scene['image_prompt']}. High detail, cohesive lighting, no text overlay."
            )
            state["final_prompts"][key] = full_prompt
    _save_checkpoint(state)
    notify("step_2", "Consistent character prompts assembled & checkpointed.")

    for scene in plan_dict["scenes"]:
        num = str(scene["scene_number"])
        out_png = OUTPUTS_DIR / f"story_scene_{num}.png"
        if num in state["images"] and Path(state["images"][num]).exists():
            notify(f"step_3_scene_{num}", f"Scene {num} image already exists (resumed from checkpoint).")
            continue

        notify(f"step_3_scene_{num}", f"Generating Scene {num} via Cloudflare FLUX.1 schnell...")
        try:
            img_bytes, img_meta = generate_image_cloudflare(
                prompt=state["final_prompts"][num],
                steps=4,
                seed=100 + int(num),
                max_retries=3,
                task=f"story_scene_{num}",
            )
            out_png.write_bytes(img_bytes)
            state["images"][num] = str(out_png)
            state["metrics"][f"scene_{num}"] = img_meta
            notify(f"step_3_scene_{num}", f"Scene {num} saved ({img_meta['latency_sec']}s).")
        except ProviderError as pe:
            err_msg = f"Scene {num} failed: {pe}"
            state["errors"].append(err_msg)
            placeholder = make_placeholder_image(err_msg)
            out_png.write_bytes(placeholder)
            state["images"][num] = str(out_png)
            notify(f"step_3_scene_{num}", f"Scene {num} used placeholder fallback ({pe.error_type}).")
        _save_checkpoint(state)

    html_path = build_storybook_html(state)
    state["storybook_html"] = str(html_path)
    _save_checkpoint(state)
    notify("step_4", f"Storybook assembled at {html_path}")
    return state
