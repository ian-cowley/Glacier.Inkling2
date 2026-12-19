# Glacier.Inkling2 Usage

## Research-Injection Proxy
```bash
python research_loop_proxy.py --host 127.0.0.1 --port 8090 --upstream http://127.0.0.1:8085
```
Environment variables:
- `GLACIER_WORKSPACE_ROOT`: root directory indexed by `WorkspaceResearchIndex`
- `INKLING_UPSTREAM`: upstream `llama-server` base URL
- `GLACIER_ORACLE_URL`: optional `Glacier.Oracle` base URL (`http`/`https`)

## Pass-Targeted Inner-Loop Control Vectors
```bash
python inner_loop_steering.py --endpoint http://127.0.0.1:8085 --scale 0.35 --out-dir adapters
```

## Dataset Curation & Selective LoRA
```bash
python curate_glacier_inkling_dataset.py
python post_train_inkling_lora.py --mode audit
python post_train_inkling_lora.py --mode export-tinker
```
Local training defaults to `trust_remote_code=False` and masks prompt tokens (`-100`) when computing loss. Pass `--trust-remote-code --revision <commit-sha>` only when loading a pinned custom model definition.

## Evaluation & Unit Tests
```bash
python eval_runner.py --endpoint http://127.0.0.1:8090 --label local --effort 0.7 --out results/local.json
python -m unittest discover -s tests -v
```

## Server Launchers
- Linux / Fedora (Radeon 890M Vulkan): `./launch_fedora_inkling2.sh` (binds `127.0.0.1` by default; override via `INKLING_HOST`).
- Windows: `./launch_windows_inkling2.ps1`.
