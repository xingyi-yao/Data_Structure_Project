"""三页 Gradio UI。根目录运行：python -m ui.app

先运行预训练/微调命令生成 checkpoint，再使用对应页面。
页面可先启动；缺少文件时点击按钮会显示错误提示，不伪造模型输出。
Gradio API 参考：https://www.gradio.app/docs/gradio/blocks
"""
from .pages.generation import build_generation_page
from .pages.finetune_demo import build_finetune_page
from .pages.benchmark import build_benchmark_page
import json
from functools import wraps
from pathlib import Path
from .pages.studio import build_studio_pages
import gradio as gr
from .model_service import (ModelService, MODEL_SPECS, PROJECT_ROOT,
                            compare_finetuning, save_generation_samples)
from src.optimization.benchmark import save_results, plot_results


def user_error(fn):
    """callback 出错时在页面显示可读提示，后台服务继续运行。"""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            message = str(exc)
            if isinstance(exc, FileNotFoundError):
                message = "Model files are missing. Run the V1 weight installer first."
            elif not message.isascii():
                message = "Unable to complete this request. Check the input and model settings."
            raise gr.Error(message) from exc
    return wrapped


def create_app(output_dir=None, device=None):
    # 本地课程展示服务；所有按钮共用同一并发组，避免显存竞争干扰 benchmark。
    services = {}

    def get_service(name):
        if name not in MODEL_SPECS:
            raise ValueError("请选择 pretrain 或 finetune")
        if name not in services:
            service = ModelService(device=device)
            spec = MODEL_SPECS[name]
            service.load_model(spec["checkpoint"], spec["tokenizer"])
            services[name] = service
        return services[name]

    def settings(count, temperature, top_k, strategy, cache, seed):
        # UI 约定 top_k=0 表示关闭，传入底层时转换成文档的 None。
        return dict(max_new_tokens=int(count), temperature=float(temperature),
                    top_k=None if int(top_k) == 0 else int(top_k),
                    strategy=strategy, use_kv_cache=bool(cache), seed=int(seed))

    @user_error
    def do_generate(name, prompt, count, temperature, top_k, strategy, cache, seed):
        result = get_service(name).generate(prompt, **settings(count, temperature, top_k, strategy, cache, seed))
        save_generation_samples([result])
        stats = {k: result[k] for k in ("generated_tokens", "seconds", "tokens_per_second", "checkpoint")}
        return result["text"], stats

    @user_error
    def do_compare(prompt, count, temperature, top_k, strategy, cache, seed):
        result = compare_finetuning(get_service("pretrain"), get_service("finetune"), prompt,
                                   **settings(count, temperature, top_k, strategy, cache, seed))
        save_generation_samples(list(result.values()))
        stats = {name: {k: row[k] for k in ("seconds", "tokens_per_second", "checkpoint")}
                 for name, row in result.items()}
        return result["pretrain"]["text"], result["finetune"]["text"], stats

    @user_error
    def do_benchmark(name, prompt, length_text, repeats):
        # 输入多个长度就运行完整曲线；默认是文档的 50/100/200/500。
        if not all(value.strip().isdigit() for value in length_text.replace("，", ",").split(",")):
            raise ValueError("Enter positive token counts separated by commas.")
        lengths = [int(value.strip()) for value in length_text.replace("，", ",").split(",")]
        if not lengths or any(n <= 0 for n in lengths):
            raise ValueError("Enter positive token counts separated by commas.")
        service = get_service(name)
        comparisons = [service.benchmark(prompt, n, repeats=int(repeats)) for n in lengths]
        rows = [r[key] for r in comparisons for key in ("no_cache", "with_cache")]
        directory = PROJECT_ROOT / "outputs/benchmark"
        save_results(rows, directory)
        save_results(comparisons, directory, "kv_cache_comparison")
        figure = plot_results(rows, directory / "benchmark_curve.png")
        table = [[r["max_new_tokens"], r["no_cache"]["median_seconds"],
                  r["with_cache"]["median_seconds"], r["no_cache"]["tokens_per_second"],
                  r["with_cache"]["tokens_per_second"], r["speedup"]] for r in comparisons]
        return table, figure, comparisons

    theme = gr.themes.Soft(primary_hue="orange", neutral_hue="stone", font=["Segoe UI", "Arial", "sans-serif"],
                           font_mono=["Consolas", "monospace"]).set(
        body_background_fill="#efefeb", block_background_fill="#ffffff",
        button_primary_background_fill="#b74b22", button_primary_background_fill_hover="#993c19",
        button_primary_text_color="#ffffff")
    css = (Path(__file__).parent / "assets/studio.css").read_text(encoding="utf-8-sig")
    tasks = PROJECT_ROOT / "data/prepared/stack_queue/test.jsonl"
    with tasks.open(encoding="utf-8") as f:
        question = json.loads(next(f))["prompt"]
    with gr.Blocks(title="Small GPT Studio", theme=theme, css=css, fill_width=True) as demo:
        gr.HTML('<div class="brand"><span class="brand-dot" aria-hidden="true"></span>Small GPT</div>')
        sections = ["Story studio", "Cache comparison", "Text Generation",
                    "Fine-Tuning Comparison", "Performance Benchmark"]
        with gr.Row(elem_id="shell"):
            with gr.Column(scale=1, min_width=172, elem_id="rail"):
                navigation = gr.Radio(sections, value=sections[0], label="Workspace", elem_id="navigation")
            with gr.Column(scale=6, min_width=310):
                with gr.Tabs(elem_id="workspace", selected=sections[0]) as pages:
                    build_studio_pages(get_service, output_dir or PROJECT_ROOT / "outputs/demo", question, user_error)
                    build_generation_page(do_generate)
                    build_finetune_page(do_compare)
                    build_benchmark_page(do_benchmark)
        navigation.change(lambda section: gr.Tabs(selected=section), navigation, pages, queue=False,
                          show_progress="hidden", api_name=False)
    return demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    create_app().launch(server_name="127.0.0.1", share=False)
