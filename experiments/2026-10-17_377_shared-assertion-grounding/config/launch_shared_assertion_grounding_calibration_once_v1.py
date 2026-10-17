import hashlib,json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/teacher-factory/20261014/natural-restart';O=B/'shared-assertion-grounding-calibration-owned-attempt-v1';J=B/'shared-assertion-grounding-calibration-v1';P=B/'prepare_shared_assertion_grounding_calibration_v1.py'
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def group_gone(pid):
 try:os.killpg(pid,0);return False
 except ProcessLookupError:return True
assert hashlib.sha256(P.read_bytes()).hexdigest()=='1a7f38a102a892538bb509f7218901f2a784b52b18e3118f39a06e5a55082cb2' and not (O/'owned-preparer.json').exists() and not J.exists();started=time.perf_counter();timed=False
with (O/'preparer-stdout.log').open('xb') as out,(O/'preparer-stderr.log').open('xb') as err:
 child=subprocess.Popen([sys.executable,'-B',str(P)],cwd=R,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),stdout=out,stderr=err,start_new_session=True)
 stat=Path('/proc',str(child.pid),'stat').read_text();save(O/'owned-preparer.json',{'pid':child.pid,'pgid':child.pid,'startticks':int(stat[stat.rfind(')')+2:].split()[19]),'preparer_sha256':hashlib.sha256(P.read_bytes()).hexdigest()})
 try:code=child.wait(timeout=7350)
 except subprocess.TimeoutExpired:
  timed=True
  if (J/'owned-process.json').exists():
   owned=json.loads((J/'owned-process.json').read_bytes());proc=Path('/proc',str(owned['pid']))
   if proc.exists():
    stat=(proc/'stat').read_text();assert int(stat[stat.rfind(')')+2:].split()[19])==owned['startticks'];assert str(J/'controller.py').encode() in (proc/'cmdline').read_bytes();os.killpg(owned['pgid'],signal.SIGTERM)
  os.killpg(child.pid,signal.SIGTERM)
  try:code=child.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait(timeout=20)
emergency=[]
if (J/'owned-process.json').exists():
 owned=json.loads((J/'owned-process.json').read_bytes());proc=Path('/proc',str(owned['pid']))
 if proc.exists():
  stat=(proc/'stat').read_text();assert int(stat[stat.rfind(')')+2:].split()[19])==owned['startticks'];assert str(J/'controller.py').encode() in (proc/'cmdline').read_bytes();os.killpg(owned['pgid'],signal.SIGKILL);emergency.append(owned['pgid'])
save(O/'exit.json',{'completed_at_utc':datetime.now(timezone.utc).isoformat(),'pid':child.pid,'pgid':child.pid,'returncode':code,'timed_out':timed,'whole_wall_seconds':time.perf_counter()-started,'proc_absent':not Path('/proc',str(child.pid)).exists(),'group_absent':group_gone(child.pid),'emergency_controller_groups_killed':emergency})
print(json.dumps({'returncode':code,'timed_out':timed}),flush=True);raise SystemExit(code)
