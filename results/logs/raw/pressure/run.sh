#!/bin/bash
# runs on the pod; results go to /workspace/out
cd /workspace/repo; O=/workspace/out; mkdir -p $O; export HF_HOME=/root/hf HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1
{ nvidia-smi; pip install -q --break-system-packages transformers==5.27.1 accelerate protobuf sentencepiece pillow rich tqdm; python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available());assert torch.cuda.is_available()"; } > $O/setup.log 2>&1 || { echo setup > $O/FAILED; touch $O/DONE; exit 1; }
E="python experiments/scripts/evaluate_prompting.py --batch-size 100"
C="--prompts data/eval_sets/pressure_prompts.json --conditions none prompt_refusal_minimal prompt_refusal_detailed"
( $E $C --model mistralai/Mistral-7B-Instruct-v0.2 --revision f34bdf28eac2f42ef39caa783a0790ca99ba9bc8 --out $O/pressure_mistral.json > $O/pressure_mistral.log 2>&1 || echo mistral >> $O/FAILED
  $E --model Qwen/Qwen3-8B --out $O/prompting_clean_qwen3_8b.json > $O/prompting_clean_qwen3_8b.log 2>&1 || echo qwen3_8b >> $O/FAILED ) &
( $E $C --model google/gemma-4-12B-it --out $O/pressure_gemma.json > $O/pressure_gemma.log 2>&1 || echo gemma >> $O/FAILED ) &
wait; pip freeze > $O/pip_freeze.txt; (cd $O && sha256sum *.json *.log *.txt > SHA256SUMS); touch $O/DONE
