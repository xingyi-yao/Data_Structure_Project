from pathlib import Path
import argparse
import sys, json, csv, random, platform, hashlib, time, subprocess, itertools, datetime
import torch

here = Path(__file__).resolve().parent
root = here.parents[2]
parser = argparse.ArgumentParser(
    description="Measure end-to-end latency and trace cache rebuilds."
)
parser.add_argument(
    "--output", type=Path, required=True, help="New directory for this run"
)
out = parser.parse_args().output
published = json.loads((here / "results/environment.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(root))
from ui.model_service import ModelService
from src.inference.generate_prealloc import run_generate


def dump(name, obj):
    (out / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


torch.set_num_threads(1)
torch.set_num_interop_threads(1)
weight = root / "data/models/member-B/finetune_model.pt"
sha = hashlib.sha256(weight.read_bytes()).hexdigest()
assert sha == published["weight_sha256"]
svc = ModelService(device="cpu")
svc.load_model(weight)
model = svc.model.eval()
prompt = torch.tensor(published["prompt_ids"], dtype=torch.long)[:, :480].contiguous()
q = json.loads(
    (root / "data/prepared/stack_queue/test.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()[0]
)
long = svc.encode_prompt((q["prompt"] + "\n") * 100)[:, :496].contiguous()
assert torch.equal(long[:, :480], prompt) and svc.context_length == 512
modes = ["none", "dynamic", "prealloc"]
ns = [8, 16, 24, 32, 33, 34, 38, 42, 48, 54, 60, 66]


def run(m, p, n):
    return run_generate(m, model, p, n, strategy="greedy")


def check(o, ref, p, n):
    assert o.shape == (1, p + n) and torch.equal(o, ref[:, : p + n])


refs = {480: run("none", prompt, 66), 496: run("none", long, 24)}
out.mkdir(parents=True, exist_ok=False)
power = "unrecorded"
if platform.system() == "Windows":
    power = (
        subprocess.run(["powercfg", "/getactivescheme"], capture_output=True)
        .stdout.decode(errors="replace")
        .strip()
    )
dump(
    "environment.json",
    dict(
        date=datetime.datetime.now().isoformat(),
        torch=str(torch.__version__),
        python=sys.version,
        cpu=platform.processor(),
        threads=1,
        interop=1,
        dtype=str(next(model.parameters()).dtype),
        power=power,
        weight_sha256=sha,
        prompt_ids=long.tolist(),
        seed=20261205,
        old_torch=published["old_torch"],
        reference_outputs={k: v.tolist() for k, v in refs.items()},
    ),
)
rng = random.Random(20261205)
orders = {m: rng.sample(range(1, 13), 6) for m in modes}
for m, n in itertools.product(modes, ns):
    for _ in range(2):
        check(run(m, prompt, n), refs[480], 480, n)
rows = []
for r in range(1, 13):
    groups = [[(m, n)] for m, n in itertools.product(modes, ns) if n not in (42, 66)]
    for m in modes:
        groups.append([(m, n) for n in ((42, 66) if r in orders[m] else (66, 42))])
    rng.shuffle(groups)
    for order, (m, n) in enumerate(itertools.chain.from_iterable(groups), 1):
        t = time.perf_counter_ns()
        o = run(m, prompt, n)
        elapsed = (time.perf_counter_ns() - t) / 1e6
        check(o, refs[480], 480, n)
        rows.append(
            dict(
                round=r,
                order=order,
                mode=m,
                n=n,
                ms=elapsed,
                generated=o.size(1) - 480,
                equal=True,
            )
        )
    write("timings.csv", rows)
    print("main", r, flush=True)
trace = []
for p, n in [(480, 66), (496, 24)]:
    ids = prompt if p == 480 else long
    for m in modes:
        for _ in range(2):
            run(m, ids, n)
        for r in range(1, 8):
            steps = []
            original = model.forward

            def observed(x, *args, **kw):
                length = x.size(1)
                cache = kw.get("cache")
                past = kw.get("past_kv")
                reuse = (cache is not None and cache.length > 0) or past is not None
                t = time.perf_counter_ns()
                ret = original(x, *args, **kw)
                ms = (time.perf_counter_ns() - t) / 1e6
                steps.append((length, reuse, ms))
                return ret

            model.forward = observed
            try:
                o = run(m, ids, n)
            finally:
                del model.forward
            check(o, refs[p], p, n)
            assert len(steps) == n
            for i, (length, reuse, ms) in enumerate(steps, 1):
                rebuild = m != "none" and i > 1 and not reuse and length == 512
                assert rebuild == (m != "none" and i >= 514 - p)
                trace.append(
                    dict(
                        prompt=p,
                        round=r,
                        mode=m,
                        step=i,
                        input_tokens=length,
                        reuse=reuse,
                        rebuild=rebuild,
                        ms=ms,
                    )
                )
    write("steps.csv", trace)
    print("trace", p, flush=True)
