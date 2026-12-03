"""Presentation views for the V1 fine-tuned checkpoint."""
from html import escape
import json
from pathlib import Path
from time import perf_counter

import gradio as gr

from src.inference.generate_prealloc import run_generate
from src.optimization.benchmark import synchronize
from src.training.story_generation import generate_story


def reading_panel(text):
    return '<article class="story-copy" aria-live="polite">' + escape(text) + '</article>'


def build_studio_pages(get_service, output_dir, question, user_error):
    def save(name, record):
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    @user_error
    def continue_story(prompt):
        if not prompt.strip():
            raise ValueError("Enter a story opening.")
        service = get_service("finetune")
        with service._lock:
            if len(service.tokenizer.encode(prompt)) + 256 > service.context_length:
                raise ValueError(f"Shorten the opening to {service.context_length - 256} tokens or fewer.")
            result = generate_story(service.model, service.tokenizer, prompt, base_tokens=192,
                                    hard_tokens=256, temperature=0.7, top_k=20, seed=42)
        save("demo_story.json", result)
        return reading_panel(result["displayed_text"]), reading_panel(result["raw_continuation"])

    @user_error
    def compare_cache(prompt):
        if not prompt.strip():
            raise ValueError("Enter a sequence of operations.")
        service = get_service("finetune")
        runs = []
        with service._lock:
            ids = service.encode_prompt(prompt)
            for mode in ("none", "dynamic", "prealloc"):
                synchronize(ids.device)
                start = perf_counter()
                output = run_generate(mode, service.model, ids, 32, strategy="greedy")
                synchronize(ids.device)
                seconds = perf_counter() - start
                tokens = output[0, ids.shape[1]:].tolist()
                runs.append(dict(mode=mode, ids=tokens, text=service.tokenizer.decode(tokens),
                                 seconds=seconds))
        equal = all(row["ids"] == runs[0]["ids"] for row in runs)
        save("demo_task.json", dict(prompt=prompt, equal=equal, runs=runs))
        names = ["No cache", "Dynamic cache", "Preallocated cache"]
        return ([[name, row["text"], round(row["seconds"] * 1000, 2)] for name, row in zip(names, runs)],
                "All 32 tokens match across the three modes." if equal else "The generated token sequences differ.")

    with gr.Tab("Story studio", id="Story studio"):
        gr.Markdown("# Story studio")
        with gr.Row(elem_classes=["studio-row"]):
            with gr.Column(scale=1, min_width=225, elem_classes=["panel", "prompt-panel"]):
                opening = gr.Textbox(label="Story opening", value="Max loved football.", lines=4)
                go = gr.Button("Continue story", variant="primary")
                gr.Markdown("Fine-tuned V1 · Fixed story preset", elem_classes=["meta-note"])
            with gr.Column(scale=3, min_width=300, elem_classes=["panel", "reader"]):
                gr.Markdown("## Continuation")
                story = gr.HTML(reading_panel("Your continuation will appear here."))
                with gr.Accordion("Full model output", open=False):
                    raw = gr.HTML()
        go.click(continue_story, opening, [story, raw], api_name="continue_story",
                 concurrency_id="model_operations", concurrency_limit=1)

    with gr.Tab("Cache comparison", id="Cache comparison"):
        gr.Markdown("# Cache comparison")
        prompt = gr.Textbox(value=question, label="Held-out operations", lines=8)
        button = gr.Button("Compare three modes", variant="primary")
        result = gr.Dataframe(headers=["Cache mode", "Model output", "Time (ms)"],
                              datatype=["str", "str", "number"], interactive=False, wrap=True)
        status = gr.Textbox(label="Token comparison", interactive=False)
        button.click(compare_cache, prompt, [result, status], api_name="compare_cache",
                     concurrency_id="model_operations", concurrency_limit=1)
