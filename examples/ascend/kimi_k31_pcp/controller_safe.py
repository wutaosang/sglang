import subprocess,json,time,urllib.request,urllib.error,os,shlex,traceback,hashlib
from pathlib import Path
R=Path(__file__).parent
ADDR={209:'192.168.25.209:31920',217:'192.168.25.217:31921'}
def save(name,data):
 (R/name).write_text(json.dumps(data,indent=2))
def ssh(h,cmd):
 p=subprocess.run(['ssh','-o','ConnectTimeout=15',f'192.168.25.{h}',cmd],text=True,capture_output=True,timeout=120)
 if p.returncode:raise RuntimeError(p.stdout+p.stderr)
 return p.stdout
def http(host,path,body=None,timeout=15):
 req=urllib.request.Request('http://'+host+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as f:
  raw=f.read()
  try:return json.loads(raw)
  except ValueError:return raw.decode()
def stop(h):
 print('STOP',h,flush=True);print(ssh(h,f'docker exec sglang-wt python3 {R}/shutdown.py'),flush=True)
def launch(h,role,v):
 model='/home/w00948925/k31_layer_split_pd209212/model20' if h==209 else '/home/w00948925/k31_pd212217_20l_prefix90_32k_repeat_20261121/model20'
 env=dict(K31_RUN_ROOT=str(R),RUN_SOURCE=str(R/('src' if h==217 else 'src_safe')),ROLE=role,PP_SIZE=1,CP_SIZE=16 if h==209 else 1,TP_SIZE=16,NNODES=1,NODE_RANK=0,DIST_ADDR=f'192.168.25.{h}:{24660 if h==209 else 24661}',NODE_HOST=f'192.168.25.{h}',KV_TOKENS=196608,MEM_FRACTION=0.98,MAMBA_SLOTS=8,MODEL_PATH=model,LAYER_SPLIT=int(v!='A' and h==209),CHUNK_SIZE=16384)
 if h==209:env.update(W0_PROF_DIR=str(R/'profiles'/v/'prefill'),W0_PROF_STAGE='prefill',W0_PROF_BS=1,W0_PROF_STEPS=4)
 flags=' '.join(f'-e {k}={shlex.quote(str(val))}' for k,val in env.items())
 cmd=f'docker exec -d {flags} sglang-wt bash -c '+shlex.quote(f'exec bash {R}/start.sh > {R}/{v}_{role}.log 2>&1')
 save(f'{v}_{role}_launch.json',dict(env=env,command=cmd));ssh(h,cmd)
 print('LAUNCH',v,role,flush=True)
def ready(h,v,role):
 for i in range(360):
  try:http(ADDR[h],'/ready',timeout=3);print('READY',h,flush=True);return
  except Exception:
   if i%6==0:
    tail=ssh(h,f'tail -c 1500 {R}/{v}_{role}.log')
    if 'Traceback (most recent call last)' in tail or 'ValueError:' in tail or 'RuntimeError:' in tail:raise RuntimeError(tail)
   time.sleep(5)
 raise TimeoutError('ready '+str(h))
def snapshot(v):
 for h in [209,217]:
  d=http(ADDR[h],'/server_info');save(f'{v}_{h}_server_info.json',d);a=d.get('server_args',d)
  assert a['enable_dsa_cache_layer_split']==(h==209 and v!='A'),a
  assert a['disable_radix_cache'],a
  if h==209:assert a['enable_prefill_cp'] and a['attn_cp_size']==16,a
  else:assert a['attn_cp_size']==1,a
  save(f'{v}_{h}_npu.txt',ssh(h,'npu-smi info'))
def request(v,tag):
 body=dict(input_ids=[1000]*65536,sampling_params=dict(temperature=0,max_new_tokens=16,ignore_eos=True),stream=False)
 t=time.perf_counter()
 for i in range(120):
  try:d=http('192.168.25.217:6898','/generate',body,timeout=900);break
  except urllib.error.HTTPError as e:
   if e.code!=503:raise
   time.sleep(2)
  except urllib.error.URLError as e:
   if isinstance(e.reason,TimeoutError):raise
   time.sleep(2)
 else:raise RuntimeError('router unavailable')
 result=dict(elapsed_s=time.perf_counter()-t,response=d,input_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest())
 save(f'{v}_{tag}.json',result)
 m=d['meta_info'];assert m['prompt_tokens']==65536 and m['completion_tokens']==16 and m.get('cached_tokens',0)==0,m
 print('PASS',v,tag,result['elapsed_s'],m['completion_tokens'],flush=True)
 return result
def main():
 save('status.json',dict(stage='launch'))
 launch(217,'decode','A');launch(209,'prefill','E');ready(217,'A','decode');ready(209,'E','prefill')
 ssh(217,f'docker exec -d -e K31_RUN_ROOT={R} sglang-wt bash -c '+shlex.quote(f'exec bash {R}/route.sh > {R}/router.log 2>&1'))
 for v in ['E']:
  if v!='E':launch(209,'prefill',v);ready(209,v,'prefill')
  snapshot(v);save('status.json',dict(stage='profile',variant=v));request(v,'profile_request')
  for i in range(180):
   log=ssh(209,f'grep "PROF_DONE steps=4 reason=complete" {R}/{v}_prefill.log || true')
   if log.count('PROF_DONE steps=4 reason=complete')>=16:break
   time.sleep(5)
  else:raise RuntimeError('profile incomplete '+log)
  save(v+'_profile_markers.json',log)
  request(v,'warmup_request')
  for j in range(8):request(v,f'repeat_{j}')
  stop(209);time.sleep(10)
 save('status.json',dict(stage='collected_safe'));print('COLLECTION_COMPLETE',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failure.json',dict(error=repr(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
 finally:
  for h in [209,217]:
   try:stop(h)
   except Exception as e:print('STOP_ERROR',h,repr(e),flush=True)
