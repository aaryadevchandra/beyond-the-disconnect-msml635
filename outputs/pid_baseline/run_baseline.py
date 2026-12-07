import os
os.environ['JSBSIM_DEBUG']='0'
import jsbsim, numpy as np, json,csv,itertools, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
D=.1
def setup():
 f=jsbsim.FGFDMExec(None); f.set_debug_level(0); assert f.load_model('c172p'); f.set_dt(1/120)
 f['ic/h-sl-ft']=5000; f['ic/vc-kts']=100; assert f.run_ic(); f['propulsion/set-running']=-1; f['simulation/do_simple_trim']=1
 return f,np.array([f['fcs/'+s+'-cmd-norm'] for s in ['aileron','elevator','rudder','throttle']])
def run(g,c,name,save=False,frozen=False):
 f,tr=setup(); base=f['attitude/theta-deg']; integ=np.zeros(2); deriv=np.zeros(2); prev=None; si=0; rows=[]
 for i in range(600):
  target=np.array(c[min(i//100,5)])+np.array([0,base]); angle=np.array([f['attitude/phi-rad'],f['attitude/theta-rad']]); rate=np.array([f['velocities/p-rad_sec'],f['velocities/q-rad_sec']])
  desired=np.clip(g[0]*(np.radians(target)-angle),[-.6,-.25],[.6,.25]); desired[1]*=math.cos(angle[0]); e=desired-rate
  deriv=.7*deriv+.3*(np.zeros(2) if prev is None else (rate-prev)/D); prev=rate.copy(); kp=np.array(g[1:]); candidate=np.clip(integ+D*e,-.4,.4); u=kp*(e+.25*candidate-.015*deriv)
  integ=np.where((abs(u)<.95)|(u*e<0),candidate,integ); u=kp*(e+.25*integ-.015*deriv)
  si=np.clip(si+(100-f['velocities/vc-kts'])*D,-30,30)
  a=np.clip(tr+np.array([u[0],-u[1],.6*f['aero/beta-rad']-.08*f['velocities/r-rad_sec'],.025*(100-f['velocities/vc-kts'])+.003*si]),[-1,-1,-1,0],[1,1,1,1])
  if frozen:a=tr.copy()
  for s,v in zip(['aileron','elevator','rudder','throttle'],a): f['fcs/'+s+'-cmd-norm']=float(v)
  peak=-1e9; stall=0; outside=0
  for j in range(12):
   assert f.run(); peak=max(peak,f['accelerations/Nz']); stall=max(stall,f['systems/stall-warn-norm']); outside+=int(abs(f['attitude/phi-deg'])>45 or f['attitude/theta-deg']>25 or f['attitude/theta-deg']< -20 or f['systems/stall-warn-norm']>0)
  rows.append([(i+1)*D,*target,f['attitude/phi-deg'],f['attitude/theta-deg'],f['velocities/vc-kts'],f['position/h-sl-ft'],peak,stall,outside/120,*a])
  if not np.isfinite(rows[-1]).all() or f['position/h-agl-ft']<100:break
 x=np.array(rows); rms=np.sqrt(np.mean((x[:,3:5]-x[:,1:3])**2,axis=0))
 m=dict(name=name,roll_rmse_deg=float(rms[0]),pitch_rmse_deg=float(rms[1]),duration_s=len(x)*D,peak_g=float(max(x[:,7])),stall_warning_s=float(sum(x[:,8]>0)*D),outside_envelope_s=float(sum(x[:,9])),altitude_change_ft=float(x[-1,6]-5000),min_cas_kt=float(min(x[:,5])),max_cas_kt=float(max(x[:,5])),surface_saturation_fraction=float(np.mean(abs(x[:,10:13])>=.999)),action_total_variation=float(abs(np.diff(x[:,10:],axis=0)).sum()))
 if save:
  with (O/(name+'.csv')).open('w',newline='') as h:
   w=csv.writer(h);w.writerow(['time_s','roll_target_deg','pitch_target_deg','roll_deg','pitch_deg','cas_kt','altitude_ft','peak_g_interval','stall_warning_interval_max','outside_envelope_interval_s','aileron','elevator','rudder','throttle']);w.writerows(rows)
 return m,x

def main():
 train=[[(0,0),(15,0),(-15,0),(0,3),(10,-3),(0,0)],[(0,0),(-10,2),(10,-2),(-20,0),(0,4),(0,0)]]; trials=[]
 for g in itertools.product([1.,1.8],[.5,1.,1.5],[.6,1.2,1.8]):
  mm=[run(g,c,'tune')[0] for c in train];score=float(np.mean([m['roll_rmse_deg']+2*m['pitch_rmse_deg']+100*(60-m['duration_s'])+m['outside_envelope_s'] for m in mm]));trials.append(dict(gains=g,score=score))
 best=min(trials,key=lambda z:z['score'])['gains'];print('Selected',best,flush=True)
 cases={'trim_hold':[(0,0)]*6,'roll_steps':[(0,0),(20,0),(-20,0),(30,0),(-30,0),(0,0)],'pitch_steps':[(0,0),(0,5),(0,-5),(0,3),(0,-3),(0,0)],'combined_steps':[(0,0),(25,4),(-25,-4),(15,3),(-15,-3),(0,0)]}
 rng=np.random.default_rng(20261026)
 for n in range(20):cases[f'heldout_{n:02d}']=[(0,0)]+[(float(rng.uniform(-30,30)),float(rng.uniform(-5,5))) for _ in range(4)]+[(0,0)]
 results=[];arrays={}
 for name,c in cases.items():
  m,x=run(best,c,name,True);results.append(m);arrays[name]=x
 m,x=run(best,[(0,0)]*6,'open_loop_trim',True,True);results.append(m)
 repeat,_=run(best,cases['combined_steps'],'repeat');assert repeat['roll_rmse_deg']==results[3]['roll_rmse_deg']
 with (O/'metrics.csv').open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 (O/'configuration.json').write_text(json.dumps(dict(jsbsim_version=jsbsim.__version__,physics_hz=120,control_hz=10,seed=20261026,gains=best,tuning_trials=trials,commands=cases,deterministic_repeat_passed=True),indent=2))
 fig,axes=plt.subplots(4,3,figsize=(14,12))
 for row,name in enumerate(list(cases)[:4]):
  x=arrays[name]
  for col,(act,tar,label) in enumerate([(3,1,'Bank (deg)'),(4,2,'Pitch (deg)')]):
   ax=axes[row,col];ax.plot(x[:,0],x[:,tar],'--',label='target');ax.plot(x[:,0],x[:,act],label='response');ax.set_ylabel(label);ax.grid(alpha=.3);ax.legend()
  ax=axes[row,2]
  for j,label in enumerate(['aileron','elevator','rudder','throttle']):ax.plot(x[:,0],x[:,10+j],label=label)
  ax.set_ylim(-1.05,1.05);ax.legend(fontsize=7);ax.grid(alpha=.3);axes[row,0].set_title(name)
 for ax in axes[-1]:ax.set_xlabel('Time (s)')
 fig.suptitle('C172P fixed-gain PID nominal held-out tracking');fig.tight_layout();fig.savefig(O/'tracking.png',dpi=150)
 print(json.dumps(results[:4],indent=2),flush=True)
if __name__=='__main__':main()
