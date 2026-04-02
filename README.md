# CoPaw-Flash-9B Local Agent Evaluation

> Running a local 9B model as a coding agent using vLLM + [claude-code-clean](https://github.com/IIIIQIIII/claude-code-clean) on an NVIDIA H100 GPU.

---

## Setup

### Hardware
- **GPU**: NVIDIA H100 PCIe (80GB VRAM)
- **CPU**: Intel Xeon Platinum 8352Y, 20 cores @ 2.20GHz
- **RAM**: 126GB
- **Disk**: 1.3TB (1.2TB free)

### Model
- **Model**: [CoPaw-Flash-9B](https://huggingface.co/agentscope-ai/CoPaw-Flash-9B)
- **Base**: Qwen3.5-9B (fine-tuned for autonomous agent tasks)
- **Architecture**: Hybrid — Gated DeltaNet + Gated Attention layers
- **Context**: 262,144 tokens natively
- **Reasoning**: Built-in `<think>` chain-of-thought

### Inference Stack
- **Server**: vLLM `0.18.2rc1.dev57` (nightly)
- **Frontend**: [claude-code-clean](https://github.com/IIIIQIIII/claude-code-clean) — privacy fork of Claude Code with OpenAI-compatible backend support

---

## Deployment

### Download model
```bash
uv run --with huggingface_hub python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='agentscope-ai/CoPaw-Flash-9B', local_dir='./CoPaw-Flash-9B')
"
```

### Install vLLM
```bash
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
uv pip install nvidia-cuda-runtime-cu12  # required: fixes libcudart.so.12 mismatch
```

### Start vLLM server
```bash
CUDA12_LIB=$(python -c "import nvidia.cuda_runtime; import os; print(os.path.dirname(nvidia.cuda_runtime.__file__))")/lib

LD_LIBRARY_PATH=$CUDA12_LIB:$LD_LIBRARY_PATH vllm serve ./CoPaw-Flash-9B \
    --port 8000 \
    --tensor-parallel-size 1 \
    --max-model-len 262144 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --gdn-prefill-backend triton
```

### Run claude-code-clean with local model
```bash
cd claude-code-clean
CLAUDE_CODE_USE_OPENAI=1 \
OPENAI_BASE_URL=http://localhost:8000/v1 \
OPENAI_MODEL=./CoPaw-Flash-9B \
OPENAI_API_KEY=EMPTY \
~/.bun/bin/bun start
```

---

## Known Deployment Issues

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| `libcudart.so.12 not found` | vLLM `_C` compiled against CUDA 12, but torch cu130 only ships `libcudart.so.13` | `uv pip install nvidia-cuda-runtime-cu12` |
| `nvcc not found` / JIT compile failure | CoPaw-Flash uses Gated DeltaNet layers; flashinfer tries to JIT-compile a CUDA kernel at first inference | Add `--gdn-prefill-backend triton` to vLLM serve command |
| `transformers` model type `qwen3_5` unknown | transformers version too old | `uv pip install --upgrade transformers` |

---

## Agent Evaluation

Tested via claude-code-clean with the task: *create a terminal text adventure game, then debug and fix its logic*.

### Strengths

- **Instruction Following** — Accurately interprets intent with no topic drift. Handles Chinese/English mixed input naturally.
- **Tool Use** — Correctly invokes Bash, Write, and Edit tools in sequence for basic coding tasks.
- **Reasoning** — Built-in `<think>` CoT is visible at inference; the model reasons about code structure before acting.

### Weaknesses

- **Agent Loop Incompleteness** — The model frequently stops mid-task and waits for user input (`continue`, `contniue`, `contnue`). It does not autonomously drive to task completion.
- **Tool Output Tracking** — Launches background bash processes but does not wait for or properly observe their output before proceeding. Leads to acting on stale assumptions.
- **Error Diagnosis** — When tests fail, the model tends to rewrite entire files rather than diagnosing the root cause. Incremental debugging is weak.
- **Self-Verification** — Reported "✅ test passed" based on output it wrote itself to a temp file, not actual runtime verification.
- **Self-Correlation** — Shows early-stage capability: can reference prior context within a turn, but cross-turn state tracking degrades quickly.

### Summary

| Dimension | Rating |
|-----------|--------|
| Instruction following | ★★★★☆ |
| Tool invocation | ★★★☆☆ |
| Error diagnosis | ★★☆☆☆ |
| Complete agent loop | ★★☆☆☆ |
| Self-verification | ★★☆☆☆ |

CoPaw-Flash-9B performs well as a capable instruction-follower but falls short of true agent-level autonomy. It requires frequent human nudges to continue work, struggles to close the observe→re-plan loop, and lacks robust self-verification. Given its 9B parameter size and focus on the CoPaw ecosystem specifically, this is expected — it likely has not been trained on general multi-step agent trajectories outside of CoPaw's own tool environment.

---

## References
- [CoPaw-Flash-9B on HuggingFace](https://huggingface.co/agentscope-ai/CoPaw-Flash-9B)
- [claude-code-clean](https://github.com/IIIIQIIII/claude-code-clean)
- [vLLM Documentation](https://docs.vllm.ai/)
