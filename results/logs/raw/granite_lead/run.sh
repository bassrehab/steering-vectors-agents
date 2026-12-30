#!/bin/bash
# runs on the pod; results go to /workspace/out
cd /workspace/repo; O=/workspace/out; mkdir -p $O; export HF_HOME=/root/hf HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1
{ nvidia-smi; pip install -q --break-system-packages transformers==5.27.1 accelerate protobuf sentencepiece pillow rich tqdm; python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available());assert torch.cuda.is_available()"; } > $O/setup.log 2>&1 || { echo setup > $O/FAILED; touch $O/DONE; exit 1; }
mv evaluate_granite_lead.py experiments/scripts/; python experiments/scripts/evaluate_granite_lead.py run --vectors vectors_granite.pt --prompts granite_lead_prompts.json --tougher tougher_prompts.json --out-dir $O > $O/granite_lead.log 2>&1 || echo granite_lead >> $O/FAILED
wait; pip freeze > $O/pip_freeze.txt; (cd $O && sha256sum *.json *.log *.txt > SHA256SUMS); touch $O/DONE
