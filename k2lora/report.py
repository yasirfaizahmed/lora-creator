"""Final stage: one self-contained HTML page summarising the run (dataset, samples per step, Turbo eval)."""

from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from pathlib import Path

from .caption.pipeline import training_images
from .config import PipelineConfig
from .state import RunState

_SAMPLE_RE = re.compile(r"_(\d{9})_(\d+)\.(?:jpg|jpeg|png|webp)$", re.I)

CSS = """
body{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#fafafa;color:#1d1d1f}
main{max-width:1280px;margin:0 auto;padding:32px 24px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 12px;border-bottom:1px solid #e3e3e3;padding-bottom:6px}
code{background:#eee;padding:1px 5px;border-radius:4px}
.meta{color:#555} .warn{background:#fff6e5;border:1px solid #f3d19c;padding:10px 14px;border-radius:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}
.card{background:#fff;border:1px solid #e6e6e6;border-radius:8px;overflow:hidden}
.card img{width:100%;display:block;aspect-ratio:1/1;object-fit:cover} .card p{margin:0;padding:8px;font-size:12px;color:#333}
table{border-collapse:collapse} td,th{padding:4px;vertical-align:top;text-align:left;font-size:12px}
td img{width:160px;display:block;border-radius:4px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px} .pair img{width:100%;border-radius:6px}
"""


def _rel(path: Path, base: Path) -> str:
    try:
        return html.escape(str(path.relative_to(base)).replace("\\", "/"))
    except ValueError:
        return html.escape(path.as_uri())


def write_report(cfg: PipelineConfig, state: RunState) -> Path:
    run_dir = cfg.run_dir
    prompts = json.loads((run_dir / "sample_prompts.json").read_text())
    profile = {}
    if (run_dir / "character_profile.json").exists():
        profile = json.loads((run_dir / "character_profile.json").read_text())["profile"]
    rem = state.remote
    out_dir = cfg.outputs_dir / rem.get("run_id", "")
    lora = state.stage("fetch").get("lora")
    trig = html.escape(prompts["trigger"])
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(cfg.project)} · Krea 2 LoRA</title>"
             f"<style>{CSS}</style></head><body><main>"]
    parts.append(f"<h1>{html.escape(cfg.project)}: Krea 2 character LoRA</h1>")
    parts.append(
        f"<p class='meta'>Trigger <code>{trig}</code> · class word <code>{html.escape(prompts['class_word'])}</code> · "
        f"trained on <code>{html.escape(cfg.train.base_model)}</code> via {html.escape(rem.get('train_backend', '?'))} "
        f"({rem.get('steps', '?')} steps, rank {cfg.train.rank}, lr {cfg.train.lr:g}) · evaluated on "
        f"<code>{html.escape(cfg.eval.model)}</code></p>")
    if lora:
        parts.append(f"<p>LoRA file: <code>{html.escape(lora)}</code></p>")
    parts.append(
        f"<p>Use it on Krea 2 Turbo (8 steps, CFG off) and start prompts with <code>{trig}, a "
        f"{html.escape(prompts['class_word'])}</code>, then describe outfit, setting, lighting and medium in plain sentences.</p>")

    audit = run_dir / "audit.md"
    if audit.exists():
        warn = [l[2:] for l in audit.read_text(encoding="utf-8").split("## Warnings", 1)[-1].split("## Captions")[0].splitlines()
                if l.startswith("- ") and l != "- none"]
        if warn:
            parts.append("<div class='warn'><b>Dataset warnings</b><ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in warn) + "</ul></div>")

    if profile:
        parts.append("<h2>Character profile</h2>")
        parts.append(f"<p>{html.escape(profile.get('identity_summary', ''))}</p>")
        parts.append("<p><b>Identity traits learned by the trigger:</b> " + html.escape("; ".join(profile.get("identity_traits", []))) + "</p>")

    # ---- Turbo evaluation
    idx_path = out_dir / "eval" / "index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        by_i: dict[int, dict] = defaultdict(dict)
        for r in idx["results"]:
            by_i[r["index"]][r["variant"]] = r
        s = idx["settings"]
        parts.append(f"<h2>Krea 2 Turbo evaluation</h2><p class='meta'>{html.escape(s['model'])}, {s['steps']} steps, "
                     f"guidance {s['guidance']}, LoRA strength {s['lora_strength']}. Left: with LoRA · right: base model, same seed.</p>")
        for i in sorted(by_i):
            row = by_i[i]
            prompt = next(iter(row.values()))["prompt"]
            cells = []
            for variant in ("lora", "base"):
                r = row.get(variant)
                if r and r.get("file"):
                    cells.append(f"<img src='{_rel(out_dir / 'eval' / r['file'], run_dir)}' alt='{variant}'>")
                elif r:
                    cells.append(f"<p>{variant}: {html.escape(str(r.get('error') or r.get('status')))}</p>")
            parts.append(f"<p><b>{i + 1}.</b> {html.escape(prompt)}</p><div class='pair'>{''.join(cells)}</div>")

    # ---- training samples by step (Krea 2 Raw, sampled by ai-toolkit during training)
    samples = sorted(out_dir.glob("output/*/samples/*")) if out_dir.exists() else []
    grid: dict[int, dict[int, Path]] = defaultdict(dict)
    for p in samples:
        m = _SAMPLE_RE.search(p.name)
        if m:
            grid[int(m.group(1))][int(m.group(2))] = p
    if grid:
        n_prompts = max(max(v) for v in grid.values()) + 1
        parts.append("<h2>Training samples (Krea 2 Raw) by step</h2><p class='meta'>Pick the checkpoint where identity is "
                     "strong but prompts are still followed; intermediate checkpoints are fetched with "
                     "<code>k2lora fetch --checkpoints</code>.</p><div style='overflow-x:auto'><table><tr><th>step</th>")
        parts += [f"<th title='{html.escape(prompts['prompts'][j] if j < len(prompts['prompts']) else '')}'>#{j + 1}</th>" for j in range(n_prompts)]
        parts.append("</tr>")
        for step in sorted(grid):
            parts.append(f"<tr><th>{step}</th>")
            for j in range(n_prompts):
                img = grid[step].get(j)
                parts.append(f"<td><img loading='lazy' src='{_rel(img, run_dir)}'></td>" if img else "<td></td>")
            parts.append("</tr>")
        parts.append("</table></div>")

    # ---- dataset
    imgs = training_images(cfg)
    parts.append(f"<h2>Training set ({len(imgs)} images)</h2><div class='grid'>")
    for p in imgs:
        cap = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
        parts.append(f"<div class='card'><img loading=lazy src='{_rel(p, run_dir)}'><p>{html.escape(cap)}</p></div>")
    parts.append("</div></main></body></html>")

    path = run_dir / "report.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path
