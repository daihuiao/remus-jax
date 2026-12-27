import type { DashboardData, EvalResult, TrajectoryData } from './types'

export const colors = ['#22d3ee', '#a78bfa', '#fbbf24', '#34d399', '#fb7185', '#60a5fa', '#f9a8d4']
export const names: Record<string,string> = {
  steady_karman: '稳态卡门涡街', unsteady_karman: '时变卡门涡街',
  no_current: '无洋流对照', domain_rand: '随机起终点泛化',
  physics_v2_matched: 'v2 同舵效对照', physics_v2_fossen: 'v2 Fossen 原始舵效',
  sonar_docking_3d: '三维声纳对接', pomdp_blind_current: '隐藏洋流观测',
}
export const num = (v: number | undefined, n=2) => v != null && Number.isFinite(v) ? v.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n}) : '—'
export const signed = (v:number,n=2) => (v>0?'+':'')+num(v,n)
export const pct = (v:number) => num(v*100,1)+'%'
export const clamp = (n:number,min=0,max=1) => Math.min(max,Math.max(n,min))
export const deg = (r:number) => r*180/Math.PI
export const scenarioKeys = (d:DashboardData) => [...new Set([...Object.keys(names),...Object.keys(d.scenarios)])].filter(k=>Object.hasOwn(d.scenarios,k))
export interface Policy extends EvalResult { id:string; label:string; short:string; color:string }
export type Track = Policy & {trajectory:TrajectoryData}
export const hasTrack = (p:Policy):p is Track => !!p.trajectory?.step.length
export function policies(d:DashboardData,k:string) {
  const s=d.scenarios[k], list:Policy[]=[]
  function add(id:string,label:string,short:string,color:string,e?:EvalResult) {
    if(e) list.push({...e,id,label,short,color})
  }
  const recurrent=k==='pomdp_blind_current'
  add('ppo',recurrent?'GRU-PPO':'PPO 收敛策略',recurrent?'GRU-PPO':'PPO','#34d399',s.ppo)
  add('mlp_ppo','MLP-PPO 无记忆对照','MLP-PPO','#a78bfa',s.mlp_ppo?.eval)
  const showdown=d.sac_showdown?.[k]
  add('sac','SAC','SAC','#22d3ee',showdown?.eval)
  if(showdown?.ppo && k==='steady_karman') add('paired_ppo','SAC 配对 PPO','配对 PPO','#f9a8d4',showdown.ppo.eval)
  add('ppo_early','PPO 早期 (15%)','PPO Early','#a78bfa',s.ppo_early)
  Object.entries(s.pid).sort(([a],[b])=>b.localeCompare(a,undefined,{numeric:true})).forEach(([id,e],i)=>{
    const rpm=id.replace(/^pid_/,'')
    add(id,'PID @ '+rpm+' RPM','PID '+rpm,({pid_600:'#fb7185',pid_450:'#fbbf24',pid_300:'#38bdf8'} as Record<string,string>)[id] ?? colors[i%7],e)
  })
  add('random','随机策略','Random','#b1bfd3',s.random)
  add('ablation','消融 · 无流 PPO 迁入涡街','PPO 迁入','#e879f9',d.ablations?.['no_current_policy_in_'+k])
  return list
}
export function atStep(t:TrajectoryData,step:number) {
  let l=0,r=t.step.length
  while(l<r){const m=(l+r)>>>1;if(t.step[m]<=step) l=m+1;else r=m}
  return l-1
}
function check(ok:unknown,key:string):asserts ok {
  if(!ok) throw new Error('缺少字段或数据格式有误 · '+key)
}
const vector=(v:unknown,n:number)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite)
const ordered=(v:number[])=>v.every((x,i)=>Number.isFinite(x)&&(!i||x>v[i-1]))
function validateEval(e:EvalResult) {
  const m=e?.metrics
  check(m && m.termination && [m.mean_length,m.mean_return,m.mean_distance,m.mean_total_rpm,m.mean_total_rpm_sq,m.mean_speed,m.mean_current_assist,m.success_rate,m.unfinished,...Object.values(m.termination)].every(Number.isFinite),'metrics')
  const t=e.trajectory
  if(!t) return
  const n=t.step?.length
  check(Array.isArray(t.step)&&ordered(t.step)&&t.valid?.length===n&&t.done?.length===n&&t.reward_terms,'trajectory.step / valid')
  for(const [key,w] of Object.entries({eta:6,nu:6,state_dot:12,current_ned:3,nu_c:6,goal:3,action:3,control:3,u_actual:3})){
    const a=t[key as keyof TrajectoryData] as number[][]
    check(Array.isArray(a)&&a.length===n&&a.every(row=>vector(row,w)),'trajectory.'+key)
  }
  for(const a of [t.reward,t.reason,t.delta_d,t.step_distance,t.current_assist,...Object.values(t.reward_terms)]) check(vector(a,n),'trajectory / reward_terms')
  if(t.sonar_dists){
    check(t.sonar_dists.length===n && t.sonar_dists.every(row=>vector(row,16)&&row.every(x=>x>=0&&x<=1)),'sonar_dists')
    check(e.obstacles?.every(row=>vector(row,3)&&row[2]>0),'obstacles')
    check(e.sonar_directions?.length===16 && e.sonar_directions.every(row=>vector(row,3)) && (e.sonar_max_range??0)>0,'sonar_directions')
  }
  // Older fixed-length exports can include scan padding. Keep the terminal row.
  let end=t.valid.indexOf(false)
  if(end<0) end=n
  const done=t.done.indexOf(true)
  if(done>=0) end=Math.min(done+1,end)
  if(end<n) for(const a of [...Object.values(t),...Object.values(t.reward_terms)]) if(Array.isArray(a)) a.length=end
}
export function parseData(raw:unknown):DashboardData {
  const d=raw as DashboardData
  check(d && Number.isFinite(d.step_seconds)&&d.step_seconds>0&&d.config&&d.dynamics?.cases&&Array.isArray(d.devices)&&d.scenarios&&Object.keys(d.scenarios).length,'dashboard_data.json')
  const f=d.flow
  check(f?.x?.length>1&&f.y?.length>1&&ordered(f.x)&&ordered(f.y)&&vector(f.extent,4)&&vector(f.cylinder,3)&&f.cylinder[2]>0&&f.extent[1]>f.extent[0]&&f.extent[3]>f.extent[2]&&f.frames>0&&f.dt_frame>0,'flow')
  const n=f.u?.length
  check(n>0&&(!f.frame_indices||(vector(f.frame_indices,n)&&ordered(f.frame_indices)&&f.frame_indices[n-1]<(f.total_source_frames??f.frames))),'flow.frame_indices')
  for(const cube of [f.u,f.v,f.vorticity]) check(cube?.length===n&&cube.every(a=>a.length===f.y.length&&a.every(row=>vector(row,f.x.length))),'flow [T][ny][nx]')
  for(const s of Object.values(d.scenarios)){
    check(s.pid&&Number.isFinite(s.current_scale)&&(!s.training||Array.isArray(s.training.curve)),'scenarios')
    for(const e of [s.ppo,s.ppo_early,s.mlp_ppo?.eval,s.random,...Object.values(s.pid)]) if(e) validateEval(e)
  }
  for(const [key,s] of Object.entries(d.sac_showdown??{})){
    validateEval(s.eval)
    if(s.ppo)validateEval(s.ppo.eval)
    if(s.scene && !Object.hasOwn(d.scenarios,key)){
      d.scenarios[key]={...s.scene,pid:{},ppo:s.ppo?.eval}
    }
  }
  for(const e of Object.values(d.ablations??{})) validateEval(e)
  if(d.benchmarks){
    check(d.benchmarks.numpy_cpu_physics?.sps>0&&d.benchmarks.jax,'benchmarks')
    for(const b of Object.values(d.benchmarks.jax)) check([...(b.ppo_scaling??[]),b.ppo,...b.physics,...b.rollout].every(p=>p?.envs>0&&p.sps>0),'benchmarks.jax')
  }
  return d
}
