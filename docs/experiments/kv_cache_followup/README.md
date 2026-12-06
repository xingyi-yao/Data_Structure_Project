# When does a KV cache stop saving time?

A 512-position GPT with learned absolute positions can reuse past keys and values while a prompt grows inside its context window. In this implementation, sliding the window renumbers the retained tokens. The decoder then recomputes the full window to preserve the same greedy output as uncached inference.

![Forward latency at two context boundaries](results/03_boundary.png)

**Reading the figure.** With a 480-token prompt, both cached modes switch from one input token to 512 at forward step 34. Extending the prompt to 496 moves the switch to step 18. Step 1 processes the prompt and predicts the first new token. For example, step 33 can still consume the 32nd generated token in position 512. Step 34 is the first to require a shifted window.

## From the original sweep to the follow-up

The [original sweep](original/v1_cache.png) reported uncached medians of 7.64 s for 42 new tokens and 4.16 s for 66. Each point summarized seven runs. These [published medians](original/benchmark.csv) leave the within-run order and dispersion unresolved.

| Question | Design | Observation |
| --- | --- | --- |
| Does the reversal recur? | Time 42 and 66 tokens consecutively in each of 12 blocks, balancing which length runs first. | All 12 uncached pairs took longer at 66. The median paired difference was +1.12 s. |
| How does the speedup change? | Compare three modes across 12 lengths with the same prompt and weights. | Dynamic caching gave 15.28× speedup at 32 new tokens and 1.84× at 66. |
| What consumes the time after the window slides? | Trace forward input length, cache reuse and elapsed time in separate requests. | For a 480-token prompt and 66 new tokens, rebuilds accounted for 94.1% of dynamic-cache forward time. |
| Does the cache change generation? | Compare generated token IDs with a fresh uncached greedy reference for each prompt. | All 432 timed requests and all 42 traced requests matched their reference prefixes. |

[End-to-end latency](results/01_latency.png) · [Twelve paired comparisons](results/02_paired.png) · [Full numerical report (中文)](results/实验报告.md)

## Measurement protocol

One CPU thread, FP32, batch size one, two warm-ups per condition. End-to-end timing includes prompt processing and decoding. It excludes checkpoint loading, output validation and disk I/O. The 36 conditions appear in each randomized block. The curves show medians and interquartile ranges. The separate tracing experiment repeats each prompt and mode seven times, recording 1,890 forwards in total.

The follow-up used PyTorch 2.14.1+cu126 on CPU. The original sweep used 2.15.0+cpu. The exact cause of the earlier reversal remains undetermined. Speedups in the table use the uncached median from the same follow-up condition. The boundary mechanism applies to this decoder's position handling and rebuild policy.

## Reproduce

From the repository root, use an environment containing the project's dependencies. Analysis alone needs pandas, NumPy and Matplotlib. Each command writes to a new output directory. Choose another directory name for a second run.

```shell
python -m pip install pandas numpy matplotlib
python docs/experiments/kv_cache_followup/analyze.py --output outputs/kv-published-figures
```

To collect fresh timings, use the PyTorch environment from the repository quick start. The collector loads the released fine-tuned checkpoint, checks its SHA-256 and uses the recorded prompt. Run on an idle machine when comparing latencies.

```shell
python docs/experiments/kv_cache_followup/run.py --output outputs/kv-new-run
python docs/experiments/kv_cache_followup/analyze.py --input outputs/kv-new-run --output outputs/kv-new-figures
```

| Artifact | Contents |
| --- | --- |
| [Environment and references](results/environment.json) | Runtime, weight digest, 496-token prompt and reference outputs. The shorter prompt uses the first 480 IDs. |
| [Request records](results/timings.csv) | Block, execution order, cache mode, requested length, elapsed milliseconds and output check. |
| [Forward traces](results/steps.csv) | Prompt length, repetition, mode, forward step, input length, reuse flag, rebuild flag and elapsed milliseconds. |
| [Latency summary](results/latency_summary.csv) · [Paired differences](results/paired.csv) · [Step summary](results/step_summary.csv) | Tables derived by the analysis script. The rebuild fraction uses all forward time in the request, including prompt processing. |
