# AGENTS.md

## Cursor Cloud specific instructions

### What this repo is
DeepSeek-Coder is a Python / PyTorch + HuggingFace `transformers` research repo for a family of
code LLMs. There are **no long-running services, web backends, or databases**. The runnable
pieces are:
- Core inference (the "How to Use" snippets in `README.md` §4) — `transformers` + `torch`.
- `demo/app.py` — a Gradio chat UI wrapping `deepseek-coder-6.7b-instruct`.
- `finetune/finetune_deepseekcoder.py` — DeepSpeed training script.
- `Evaluation/*` — batch benchmark harnesses (HumanEval, MBPP, DS-1000, LeetCode, PAL-Math).

### Python env
The startup update script creates a virtualenv at `.venv/` (gitignored) and installs the root
`requirements.txt`. Always run Python through that venv, e.g. `.venv/bin/python ...` or activate
with `source .venv/bin/activate`. Do not use the system `python3` directly (PEP 668 externally
managed, and missing the deps).

### Hardware reality in Cloud (important)
The Cloud VM is **CPU-only (no GPU)**. Consequences:
- `demo/app.py` only loads its model when `torch.cuda.is_available()` is true, and it hardcodes
  the ~13 GB 6.7B model — so it **cannot serve generations here**. The Gradio page can render but
  generation will not work without a GPU.
- `finetune/` (DeepSpeed) and `Evaluation/*` (configured for `MULTI_GPU`, `num_processes: 3`)
  **require GPUs** and won't run end-to-end on CPU.
- Core code generation **does work on CPU** using a small checkpoint, e.g.
  `deepseek-ai/deepseek-coder-1.3b-base` (downloads ~2.7 GB from the HF Hub). It is slow
  (~70 s load + ~10 s for ~96 tokens) but functional — this is the practical "run the app" path
  in Cloud. Use the `README.md` §4 snippets but drop `.cuda()` and pass `torch_dtype=torch.float32`.

### Dependency caveats (non-obvious)
- `requirements.txt` pins `transformers==4.35.0`, which caps `huggingface_hub<0.18`. The newest
  `accelerate` needs a newer hub and breaks `import accelerate`. The update script therefore pins
  `accelerate==0.24.1` (same version as `finetune/requirements.txt`) after installing the root
  requirements. Keep that pin if you change the install flow.
- `requirements.txt`'s `torch>=2.0` resolves to a CUDA build (`torch-2.4.1+cu121`). That is fine —
  it runs in CPU mode here (`torch.cuda.is_available()` returns `False`).
- `attrdict` (a root requirement) is **broken on Python 3.12** (`from collections import Mapping`
  was removed). It is only imported by `Evaluation/HumanEval` and `Evaluation/MBPP`, which need
  GPUs anyway, so it does not affect core inference. Don't waste time "fixing" it for CPU work.
- `demo/requirement.txt` and `finetune/requirements.txt` pin old `torch` (`2.0.0` / `2.0.1`) and
  `gradio==3.48.0`, which have no Python 3.12 wheels and conflict with the working root env. Do
  **not** install them into the main `.venv`; use a separate venv if you specifically need them.

### Lint / test / build
There is no configured linter, formatter, or automated test suite in this repo, and nothing to
"build". The closest available syntax check is `.venv/bin/python -m py_compile <files>` (all repo
sources compile; `Evaluation/PAL-Math/utils/parser.py` emits only benign `SyntaxWarning`s).
