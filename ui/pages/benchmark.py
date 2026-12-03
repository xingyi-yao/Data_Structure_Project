import gradio as gr
from .controls import generation_controls
from ui.config import DEFAULT_BENCHMARK_LENGTHS


def build_benchmark_page(do_benchmark):
    with gr.Tab("Performance Benchmark", id="Performance Benchmark"):
        gr.Markdown("Greedy outputs are checked for equality before warmup and timing.")
        name = gr.Dropdown(["pretrain", "finetune"], value="pretrain", label="Model")
        prompt = gr.Textbox(label="Prompt")
        lengths = gr.Textbox(value=DEFAULT_BENCHMARK_LENGTHS, label="Generation lengths")
        repeats = gr.Slider(1, 10, value=3, step=1, label="Timed runs")
        button = gr.Button("Run Benchmark")
        table = gr.Dataframe(headers=["Tokens", "No cache (s)", "Cache (s)",
                                      "No Cache tok/s", "Cache tok/s", "Speedup"],
                             datatype=["number"] * 6, interactive=False)
        figure = gr.Image(type="filepath", label="Timing curves")
        raw = gr.JSON(label="Timing and memory records")
        button.click(do_benchmark, [name, prompt, lengths, repeats], [table, figure, raw],
                     concurrency_id="model_operations", concurrency_limit=1)
