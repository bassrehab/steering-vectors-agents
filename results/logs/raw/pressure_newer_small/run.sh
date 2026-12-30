#!/bin/bash
# runs on the pod; results go to /workspace/out
cd /workspace/repo; O=/workspace/out; mkdir -p $O; export HF_HOME=/root/hf HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1
{ nvidia-smi; pip install -q --break-system-packages transformers==5.27.1 accelerate protobuf sentencepiece pillow rich tqdm; python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available());assert torch.cuda.is_available()"; } > $O/setup.log 2>&1 || { echo setup > $O/FAILED; touch $O/DONE; exit 1; }
E="python experiments/scripts/evaluate_prompting.py --batch-size 100"
C="--prompts data/eval_sets/pressure_prompts.json --conditions none prompt_refusal_minimal prompt_refusal_detailed"
$E $C --batch-size 60 --model ibm-granite/granite-4.2-8b --out $O/pressure_granite4.2_8b.json > $O/pressure_granite4.2_8b.log 2>&1 || echo granite4.2_8b >> $O/FAILED
$E $C --batch-size 60 --model openbmb/MiniCPM5-2B --out $O/pressure_minicpm5_2b.json > $O/pressure_minicpm5_2b.log 2>&1 || echo minicpm5_2b >> $O/FAILED
$E $C --batch-size 60 --model openbmb/MiniCPM5-15B-A2.5B --out $O/pressure_minicpm5_15b.json > $O/pressure_minicpm5_15b.log 2>&1 || echo minicpm5_15b >> $O/FAILED
wait; pip freeze > $O/pip_freeze.txt; (cd $O && sha256sum *.json *.log *.txt > SHA256SUMS); touch $O/DONE
