"""Bundle code + vectors into an env var, run on HF Jobs, no repo or token needed."""
import base64,io,sys,tarfile
from huggingface_hub import HfApi
R="data/vectors/refusal_mistral_7b_instruct_v0.2";U="data/vectors/uncertainty_mistral_7b_instruct_v0.2"
import glob
files=glob.glob("src/steering_vectors_agents/core/*.py")+["src/steering_vectors_agents/__init__.py","src/steering_vectors_agents/version.py","data/eval_sets/composition_prompts.json"]
files+=[f"experiments/scripts/evaluate_{x}.py" for x in("composition","uncertainty","composition_rerun")]
import tempfile
sys.path.insert(0,"src")
from steering_vectors_agents.core.vectors import SteeringVectorSet as VS
tmp=tempfile.mkdtemp()
for d,ls in((R,(12,14)),(U,(14,))):
    full=VS.load(d); VS(full.behavior,[full.get(l) for l in ls]).save(f"{tmp}/{d}")
b=io.BytesIO()
with tarfile.open(fileobj=b,mode="w:xz") as t:
    for f in files: t.add(f)
    t.add(tmp+'/data/vectors',arcname='data/vectors')
B=base64.b64encode(b.getvalue()).decode(); print("bundle bytes",len(B)); assert len(B)<120000
if "--dry" in sys.argv: open(sys.argv[-1],"w").write(B); sys.exit()
cmd=r'''set -e
mkdir -p /w/results/metrics; cd /w; printf %s "$BUNDLE" | base64 -d | python -c "import sys,tarfile,io;tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())).extractall('.')"
pip install -q --root-user-action=ignore transformers==4.57.3 accelerate==1.12.0 tokenizers rich tqdm hf_transfer 2>&1 | tail -3
export HF_HUB_ENABLE_HF_TRANSFER=1
python experiments/scripts/evaluate_composition_rerun.py --revision f34bdf28eac2f42ef39caa783a0790ca99ba9bc8 --out /w/out.json
python - <<'P'
import base64,hashlib,lzma
z=lzma.compress(open('/w/out.json','rb').read()); s=base64.b64encode(z).decode(); n=2000
c=[s[i:i+n] for i in range(0,len(s),n)]
for i,x in enumerate(c): print(f"@@{i}:{x}",flush=True)
print(f"@@END:{len(c)}:{hashlib.sha256(z).hexdigest()}",flush=True)
P'''
j=HfApi().run_job(image="pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime",command=["bash","-c",cmd],env={"BUNDLE":B},flavor="a100-large",timeout="15m")
print("JOB",j.id,j.url)
