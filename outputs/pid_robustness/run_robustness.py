"""Frozen nominal PID evaluated in three off-nominal families; no evaluation-time tuning."""
import sys,json,csv,hashlib,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pid_baseline'))
from run_baseline import setup,jsbsim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
G=json.loads((O.parent/'pid_baseline/configuration.json').read_text())['gains']
class Controller:
 def __init__(self,tr):self.tr=tr;self.integ=np.zeros(2);self.deriv=np.zeros(2);self.prev=None;self.si=0
 def act(self,f,target):
  angle=np.array([f['attitude/phi-rad'],f['attitude/theta-rad']]);rate=np.array([f['velocities/p-rad_sec'],f['velocities/q-rad_sec']])
  desired=np.clip(G[0]*(np.radians(target)-angle),[-.6,-.25],[.6,.25]);desired[1]*=math.cos(angle[0]);e=desired-rate
  self.deriv=.7*self.deriv+.3*(np.zeros(2) if self.prev is None else (rate-self.prev)/.1);self.prev=rate.copy();kp=np.array(G[1:]);candidate=np.clip(self.integ+.1*e,-.4,.4);u=kp*(e+.25*candidate-.015*self.deriv)
  self.integ=np.where((abs(u)<.95)|(u*e<0),candidate,self.integ);u=kp*(e+.25*self.integ-.015*self.deriv)
  self.si=np.clip(self.si+(100-f['velocities/vc-kts'])*.1,-30,30)
  return np.clip(self.tr+np.array([u[0],-u[1],.6*f['aero/beta-rad']-.08*f['velocities/r-rad_sec'],.025*(100-f['velocities/vc-kts'])+.003*self.si]),[-1,-1,-1,0],[1,1,1,1])
def payload(f,w,x):
 f['inertia/pointmass-weight-lbs[2]']=w
 for axis,v in [('X',x),('Y',0),('Z',24)]:f['inertia/pointmass-location-'+axis+'-inches[2]']=v

def episode(c,save=True):
 f,tr=setup();base=f['attitude/theta-deg'];nominal_weight=f['inertia/weight-lbs'];nominal_cg=f['inertia/cg-x-in']
 f['simulation/randomseed']=c['seed'];f['atmosphere/randomseed']=c['seed']
 if c['family']=='upset':
  alpha=f['aero/alpha-deg'];f['ic/phi-deg']=c['bank'];f['ic/theta-deg']=c['pitch'];f['ic/alpha-deg']=alpha;f['ic/beta-deg']=0;f['ic/vc-kts']=100
  for p in ['p','q','r']:f['ic/'+p+'-rad_sec']=0
  assert f.run_ic();f['propulsion/set-running']=-1
  for s,v in zip(['aileron','elevator','rudder','throttle'],tr):f['fcs/'+s+'-cmd-norm']=float(v)
 if c['family']=='loading' and c.get('event_s',0)==0:
  if 'payload_lb' in c:payload(f,c['payload_lb'],c['payload_x'])
  if 'pilot_x' in c:f['inertia/pointmass-location-X-inches']=c['pilot_x']
 if c['family']=='turbulence':
  f['atmosphere/turb-type']=3;f['atmosphere/turbulence/milspec/windspeed_at_20ft_AGL-fps']=75;f['atmosphere/turbulence/milspec/severity']=c['severity']
 initial=[f['attitude/phi-deg'],f['attitude/theta-deg'],f['velocities/vc-kts'],f['position/h-sl-ft']]
 ctl=Controller(tr);rows=[];samples=[];peak=-1e9;ming=1e9;stall_s=0;envelope_s=0;overspeed_s=0;minh=5000;dwell=0;recovered=None;event_applied=False;stop='completed';post_dwell=0;return_time=None
 for i in range(600):
  t=i*.1
  if c.get('event_s',0)>0 and t>=c['event_s'] and not event_applied:payload(f,c['payload_lb'],c['payload_x']);event_applied=True
  target=np.array([0,0] if c['family']=='upset' else ([0,base] if c['family']=='loading' else [[0,base],[20,base],[-20,base],[0,base+3],[0,base-3],[0,base]][min(i//100,5)]))
  action=ctl.act(f,target)
  for s,v in zip(['aileron','elevator','rudder','throttle'],action):f['fcs/'+s+'-cmd-norm']=float(v)
  for j in range(12):
   if not f.run():stop='simulator_failure';break
   phi,theta,v,h,n,sw,sh=[f[k] for k in ['attitude/phi-deg','attitude/theta-deg','velocities/vc-kts','position/h-sl-ft','accelerations/Nz','systems/stall-warn-norm','aero/stall-hyst-norm']]
   if not np.isfinite([phi,theta,v,h,n]).all():stop='nonfinite';break
   tm=t+(j+1)/120;peak=max(peak,n);ming=min(ming,n);minh=min(minh,h);stalled=sw>0 or sh>0;stall_s+=stalled/120
   envelope_s+=(abs(phi)>45 or theta>25 or theta< -20 or stalled)/120;overspeed_s+=(v>163)/120
   dwell=dwell+1/120 if abs(phi)<=10 and abs(theta)<=10 else 0
   if dwell>=5-1e-8 and recovered is None:recovered=tm
   if c.get('event_s',0)>0 and event_applied:
    post_dwell=post_dwell+1/120 if abs(phi-target[0])<=2 and abs(theta-target[1])<=2 and abs(v-100)<=5 else 0
    if post_dwell>=5-1e-8 and return_time is None:return_time=tm-c['event_s']
   samples.append([tm,phi-target[0],theta-target[1]])
   if f['position/h-agl-ft']<=0 or any(f['gear/unit[%d]/WOW'%k]>0 for k in range(3)):stop='ground_contact';break
  rows.append([t+(j+1)/120,*target,phi,theta,v,h,n,sw,sh,f['inertia/weight-lbs'],f['inertia/cg-x-in'],*action])
  if stop!='completed':break
 x=np.array(rows);ss=np.array(samples);rmse=np.sqrt(np.mean(ss[:,1:]**2,axis=0)) if len(ss) else [float('nan')]*2
 success=recovered is not None and stall_s==0 and peak<=3.8 and stop=='completed'
 m=dict(name=c['name'],family=c['family'],seed=c['seed'],severity=c.get('severity',''),initial_bank_deg=initial[0],initial_pitch_deg=initial[1],initial_cas_kt=initial[2],duration_s=float(x[-1,0]),termination=stop,roll_rmse_deg=float(rmse[0]),pitch_rmse_deg=float(rmse[1]),attitude_recovery_time_s=recovered,strict_recovery_success=bool(success) if c['family']=='upset' else None,peak_g=float(peak),min_g=float(ming),stall_s=float(stall_s),outside_envelope_s=float(envelope_s),above_163kt_s=float(overspeed_s),max_altitude_loss_ft=float(5000-minh),final_altitude_change_ft=float(x[-1,6]-5000),weight_after_first_step_lb=float(x[0,10]),cg_after_first_step_in=float(x[0,11]),final_weight_lb=float(x[-1,10]),final_cg_in=float(x[-1,11]),nominal_weight_lb=nominal_weight,nominal_cg_in=nominal_cg,return_after_event_s=return_time,action_total_variation=float(abs(np.diff(x[:,12:],axis=0)).sum()))
 if save:
  with (O/(c['name']+'.csv')).open('w',newline='') as h:
   w=csv.writer(h);w.writerow(['time_s','roll_target_deg','pitch_target_deg','roll_deg','pitch_deg','cas_kt','altitude_ft','g_end_interval','stall_warning_end_interval','stall_hyst_end_interval','weight_lb','cg_x_in','aileron','elevator','rudder','throttle']);w.writerows(rows)
 return m,x

def main():
 rng=np.random.default_rng(20261027);cases=[]
 for i in range(100):cases.append(dict(name=f'upset_{i:03}',family='upset',seed=1000+i,bank=float(rng.choice([-1,1])*rng.uniform(90,135)),pitch=float(rng.uniform(-35,35))))
 cases.append(dict(name='loading_control',family='loading',seed=2000))
 for pct in [.2,.25]:
  for x in [35,95,140]:cases.append(dict(name=f'loading_plus{int(pct*100)}_x{x}',family='loading',seed=2000,payload_lb=1880*pct,payload_x=x))
 for x in [0,140]:cases.append(dict(name=f'cg_pilot_x{x}',family='loading',seed=2000,pilot_x=x))
 cases.append(dict(name='payload_step250',family='loading',seed=2000,payload_lb=250,payload_x=140,event_s=30))
 for severity in [0,1,2,3,4,5,6,7]:
  for seed in range(20):cases.append(dict(name=f'turb_s{severity}_{seed:02}',family='turbulence',severity=severity,seed=3000+seed))
 metrics=[];examples={}
 for c in cases:
  m,x=episode(c);metrics.append(m)
  if c['name'] in ['upset_000','upset_001','loading_plus25_x140','payload_step250','turb_s0_00','turb_s7_00']:examples[c['name']]=x
 with (O/'metrics.csv').open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
 (O/'configuration.json').write_text(json.dumps(dict(jsbsim_version=jsbsim.__version__,gains=G,physics_hz=120,controller_hz=10,cases=cases),indent=2))
 repeat,_=episode(cases[-1],False);original=metrics[-1];assert repeat==original, (repeat,original)
 (O/'verification.json').write_text(json.dumps(dict(turbulence_repeat_exact=True,nominal_controller_source_sha256=hashlib.sha256((O.parent/'pid_baseline/run_baseline.py').read_bytes()).hexdigest()),indent=2))
 fig,axes=plt.subplots(len(examples),3,figsize=(14,17))
 for row,(name,x) in enumerate(examples.items()):
  for col,(inds,label) in enumerate([([3,4],'Attitude (deg)'),([5],'CAS (kt)'),([6],'Altitude (ft)')]):
   for j in inds:axes[row,col].plot(x[:,0],x[:,j],label={3:'bank',4:'pitch',5:'CAS',6:'altitude'}[j])
   axes[row,col].grid(alpha=.3);axes[row,col].set_ylabel(label);axes[row,col].legend(fontsize=7)
  axes[row,0].set_title(name)
 for ax in axes[-1]:ax.set_xlabel('Time (s)')
 fig.suptitle('Frozen nominal PID: off-nominal examples (selected by case ID before evaluation)');fig.tight_layout();fig.savefig(O/'examples.png',dpi=130)
 print('Episodes',len(metrics));print('Upset strict successes',sum(m['strict_recovery_success'] is True for m in metrics));print('Repeating seeded turbulence: exact match')
if __name__=='__main__':main()

