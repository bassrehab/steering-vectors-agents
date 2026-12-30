import json,os,subprocess as sp,sys,time,urllib.request,pathlib
P=pathlib.Path(__file__).parent; OUT=P/"out"; OUT.mkdir(exist_ok=True); t0=time.time()
say=lambda *a:print(f"[{time.time()-t0:.0f}s]",*a,flush=True)
def gql(q):
    r=urllib.request.Request("https://api.runpod.io/graphql",data=json.dumps({"query":q}).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"],"User-Agent":"python-client"})
    for k in range(5):
        try: return json.load(urllib.request.urlopen(r,timeout=45))
        except Exception as e:
            err=e; time.sleep(5)
    raise RuntimeError(f"RunPod API: {type(err).__name__} {err}")
pub=(P/"key.pub").read_text().strip(); pod=None
for gpu in("NVIDIA A100-SXM4-80GB","NVIDIA A100 80GB PCIe","NVIDIA RTX PRO 6000 Blackwell Server Edition"):
    d=gql('mutation{podFindAndDeployOnDemand(input:{cloudType:SECURE,gpuCount:1,volumeInGb:20,containerDiskInGb:120,minVcpuCount:8,minMemoryInGb:40,gpuTypeId:%s,name:"steering-checkpoint1",imageName:"runpod/pytorch:3.1.1-cu1281-torch291-ubuntu2404",ports:"22/tcp",volumeMountPath:"/workspace",startSsh:true,env:[{key:"PUBLIC_KEY",value:%s}]}){id costPerHr}}'%(json.dumps(gpu),json.dumps(pub)))
    pod=(d.get("data")or{}).get("podFindAndDeployOnDemand")
    if pod: say("created",gpu,pod); break
    say("no",gpu,json.dumps(d.get("errors"))[:200])
if not pod: sys.exit("NO GPU AVAILABLE, nothing created")
pid=pod["id"]; (P/"pod_id").write_text(pid); ok=False
def ssh(cmd,**k): return sp.run(["ssh",*opt,"-p",str(port),f"root@{ip}",cmd],capture_output=True,text=True,timeout=k.get("timeout",90))
opt=["-i",str(P/"key"),"-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=accept-new","-o",f"UserKnownHostsFile={P/'known_hosts'}","-o","ConnectTimeout=15","-o","LogLevel=ERROR"]
try:
    ip=None
    while time.time()-t0<900:
        r=(gql('query{pod(input:{podId:"%s"}){runtime{ports{ip isIpPublic privatePort publicPort}}}}'%pid)["data"]["pod"]or{}).get("runtime")
        x=[p for p in (r or{}).get("ports")or[] if p["privatePort"]==22 and p["isIpPublic"]]
        if x:
            ip,port=x[0]["ip"],x[0]["publicPort"]
            try:
                if ssh("echo up").stdout.strip()=="up": break
            except sp.TimeoutExpired: pass
            ip=None
        time.sleep(8)
    if not ip: raise RuntimeError("pod never became reachable")
    say("connected"); e="ssh "+" ".join(opt)+f" -p {port}"
    c=sp.run(f"tar -C {P} -cf - repo | {e} root@{ip} 'mkdir -p /workspace && tar -C /workspace --no-same-owner -xf -'",shell=True,capture_output=True,text=True,timeout=300); assert c.returncode==0,c.stderr[-400:]
    ssh("nohup sh -c 'sleep 6000; runpodctl stop pod $RUNPOD_POD_ID || runpodctl pod stop $RUNPOD_POD_ID' >/dev/null 2>&1 & nohup bash /workspace/repo/run.sh >/workspace/run.log 2>&1 &"); say("started")
    last=""
    while time.time()-t0<5400:
        time.sleep(20)
        try: r=ssh("cd /workspace/out 2>/dev/null; ls DONE FAILED 2>/dev/null; grep -hE '^(none|prompt_|steer_).*s$|Error' *.log | tail -40 | cut -c1-200")
        except sp.TimeoutExpired: continue
        if r.stdout!=last: last=r.stdout; say("progress:",last.replace("\n"," | ")[-700:])
        if "DONE" in r.stdout.split(): break
    else: say("time limit reached, collecting what exists")
finally:
    try:
        if ip:
            c=sp.run(f"{e} root@{ip} 'cd /workspace && cp run.log out/ && tar -cf - out' | tar -C {P} -xf -",shell=True,capture_output=True,text=True,timeout=600)
            v=sp.run(["shasum","-a","256","-c","SHA256SUMS"],cwd=OUT,capture_output=True,text=True); say("checksums:",v.stdout.replace("\n"," "),v.stderr[-200:]); ok=c.returncode==0 and v.returncode==0
    except Exception as x: say("download problem",type(x).__name__,str(x)[:300])
    if ok or not ip: say("terminating",gql('mutation{podTerminate(input:{podId:"%s"})}'%pid))
    else: say("NOT DELETED: download unverified, stopping pod to keep files",gql('mutation{podStop(input:{podId:"%s"}){id desiredStatus}}'%pid))
    time.sleep(5); say("account now",gql("query{myself{clientBalance currentSpendPerHr pods{id name desiredStatus}}}")["data"]["myself"])
print("RESULT","ok" if ok else "FAILED"); print((OUT/"FAILED").read_text() if (OUT/"FAILED").exists() else "no failures reported by the pod")
