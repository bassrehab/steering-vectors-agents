"""Generic: bundle files, run a command on HF Jobs, return /w/out.json through the logs. No token or repo needed.
usage: hfjob.py launch NAME FLAVOR TIMEOUT "COMMAND" file...   |   hfjob.py collect NAME OUT.json"""
import base64,hashlib,io,json,lzma,pathlib,sys,tarfile,time
from huggingface_hub import HfApi
a=HfApi(); D=pathlib.Path(__file__).parent/"jobs"; D.mkdir(exist_ok=True)
if sys.argv[1]=="launch":
    name,flavor,timeout,command,*files=sys.argv[2:]
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode="w:xz") as t:
        for f in files: t.add(f,filter=lambda i:None if "__pycache__" in i.name else i)
    B=base64.b64encode(b.getvalue()).decode(); assert len(B)<120000,len(B)
    cmd=r'''set -eo pipefail
mkdir -p /w; cd /w; printf %s "$BUNDLE" | base64 -d | python -c "import sys,tarfile,io;tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())).extractall('.')"
pip install -q --break-system-packages --root-user-action=ignore transformers==5.27.1 accelerate protobuf sentencepiece pillow 2>&1 | tail -5
python -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,'cuda',torch.cuda.is_available());assert torch.cuda.is_available()"
export HF_HUB_DISABLE_PROGRESS_BARS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
'''+command+r'''
python - <<'P'
import base64,hashlib,lzma
z=lzma.compress(open('/w/out.json','rb').read()); s=base64.b64encode(z).decode(); n=2000
c=[s[i:i+n] for i in range(0,len(s),n)]
for i,x in enumerate(c): print(f"@@{i}:{x}",flush=True)
print(f"@@END:{len(c)}:{hashlib.sha256(z).hexdigest()}",flush=True)
P'''
    j=a.run_job(image="pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",command=["bash","-c",cmd],env={"BUNDLE":B},flavor=flavor,timeout=timeout)
    (D/f"{name}.json").write_text(json.dumps({"id":j.id,"url":j.url,"flavor":flavor,"timeout":timeout,"command":command,"files":files},indent=1)); print("launched",name,j.id)
else:
    name,out=sys.argv[2:4]; jid=json.loads((D/f"{name}.json").read_text())["id"]; t0=time.time(); last=None
    while True:
        st=a.inspect_job(job_id=jid).status
        if st.stage!=last: print(f"{name} {time.time()-t0:.0f}s {st.stage} {st.message or ''}",flush=True); last=st.stage
        if st.stage in("COMPLETED","ERROR","CANCELED","DELETED"): break
        if st.stage=="SCHEDULING" and time.time()-t0>900: sys.exit(f"QUEUED TOO LONG: {name} still waiting after 15 min, job left in queue")
        if time.time()-t0>3000: a.cancel_job(job_id=jid); print("cancelled: over 50 min",flush=True); break
        time.sleep(8)
    n=-1
    for _ in range(6):
        L=[l.rstrip("\n") for l in a.fetch_job_logs(job_id=jid)]
        if len(L)==n: break
        n=len(L); time.sleep(3)
    (D/f"{name}.log").write_text("\n".join(L)); ch={};end=None
    for l in L:
        if l.startswith("@@END:"): end=l.split(":")
        elif l.startswith("@@"): i,x=l[2:].split(":",1); ch[int(i)]=x.strip()
    print("\n".join(l[:300] for l in L if not l.startswith("@@"))[-5000:])
    if not end: sys.exit("NO RESULTS")
    z=base64.b64decode("".join(ch[i] for i in range(int(end[1])))); assert hashlib.sha256(z).hexdigest()==end[2].strip()
    pathlib.Path(out).write_bytes(lzma.decompress(z)); print("saved",out)
