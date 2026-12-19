# Glacier.Inkling2 Benchmarks

Recorded evaluation snapshots live under `results/`.

| Run | File | Notes |
| :--- | :--- | :--- |
| Base | `results/eval_base.json`, `results/eval_base_v2.json` | Direct `llama-server` baseline |
| Research Loop | `results/eval_research_loop.json` | Via `research_loop_proxy.py` |
| Inner Loop Pass 2/3 | `results/eval_inner_loop_pass23.json` | Pass-targeted control vector (`layers 24..47`) |
| Combined | `results/eval_combined.json`, `results/eval_combined_v2.json` | Research injection + Pass 2/3 steering |

## Reproducing
1. Start the model server on `127.0.0.1:8085`.
2. Optionally start `research_loop_proxy.py` on `127.0.0.1:8090`.
3. Run `python eval_runner.py --endpoint http://127.0.0.1:8090 --label repro --out results/repro.json`.
