import sys,time,base64,hashlib,lzma,json
from huggingface_hub import HfApi
a=HfApi(); jid,out=sys.argv[1:3]; t0=time.time(); last=None
while True:
    st=a.inspect_job(job_id=jid).status
    if st.stage!=last: print(f"{time.time()-t0:.0f}s",st.stage,st.message or "",flush=True); last=st.stage
    if st.stage in("COMPLETED","ERROR","CANCELED","DELETED"): break
    if time.time()-t0>1500: a.cancel_job(job_id=jid); print("cancelled: too long"); break
    time.sleep(8)
for attempt in range(4):
    ch={};end=None;other=[]
    for l in a.fetch_job_logs(job_id=jid):
        l=l.strip("\n")
        if l.startswith("@@END:"): end=l.split(":")
        elif l.startswith("@@"): i,x=l[2:].split(":",1); ch[int(i)]=x.strip()
        else: other.append(l)
    if end and len(ch)==int(end[1]): break
    time.sleep(5)
print("\n".join(x[:260] for x in other[-95:]))
if not end: sys.exit("no results in logs")
z=base64.b64decode("".join(ch[i] for i in range(int(end[1]))))
assert hashlib.sha256(z).hexdigest()==end[2].strip(),"checksum mismatch"
open(out,"wb").write(lzma.decompress(z)); d=json.load(open(out))
print("saved",out,"| repeat identical",d["baseline_repeat_identical"],"| empty",d["empty_responses"],"|",d["device"],d["versions"])
