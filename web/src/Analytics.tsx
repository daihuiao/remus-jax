import { useState } from 'react'
import { Activity, ArrowLeftRight, ChartNoAxesCombined, Cpu, Database, Gauge, ShieldCheck, Table2, Waves } from 'lucide-react'
import { Chart, useCursor, type Point, type Series } from './Chart'
import { colors, deg, hasTrack, names, num, pct, policies, scenarioKeys, signed, type Track } from './data'
import type { BenchPoint, DashboardData, EvalMetrics, TrainingPoint, TrajectoryData } from './types'
import { Dot, Empty, Scenario, Segments, Select } from './ui'

type Props={d:DashboardData}
const hint='悬停读数 · 拖选放大 · 双击还原'
function ref(name:string,color:string,v:number,end:number,start=0):Series{
  return {name,color,points:[[start,v],[end,v]],ref:true,dash:true}
}
function Evaluation({d,k}:Props&{k:string}){
  const s=d.scenarios[k],ppo=s.ppo?.metrics
  const order=['random','pid_300','pid_450','pid_600','ppo_early','mlp_ppo','paired_ppo','sac','ppo','ablation']
  const vals=policies(d,k).sort((a,b)=>(order.indexOf(a.id)+1||99)-(order.indexOf(b.id)+1||99))
  const metrics=['mean_length','mean_total_rpm','mean_total_rpm_sq','mean_current_assist'] as const
  return <section className="panel">
    <div className="bar"><h2><Table2/>{names[k]??k} · {d.eval_episodes} 回合配对评估</h2><small>转速与平方和按回合累计</small></div>
    {ppo&&['450','600'].map(r=>{
      const base=s.pid['pid_'+r]?.metrics
      return base&&<div className="badges" key={r}><b>PPO 对比 PID {r}</b>{metrics.map((key,i)=>{
        const delta=(ppo[key]-base[key])/Math.abs(base[key])*(i===3?1:-1)
        return <span key={key}>{['航时缩短','总转速节省','Σn² 节省','助力提升'][i]} <b className={delta<0?'coral':'green'}>{base[key]===0?'—':signed(100*delta,1)+'%'}</b></span>
      })}</div>
    })}
    <div className="scroll"><table><thead><tr>{['策略','成功率','回报','步数','航时 s','Σn','Σn²','航程 m','均速 m/s','助力 m²/s²','未结束','到达','越界','碰撞','姿态超限','超时'].map(v=><th key={v}>{v}</th>)}</tr></thead>
      <tbody>{vals.map(({id,color,label,metrics:m})=><tr key={id} className={id==='ppo'?'highlight':''}><td><Dot color={color}/>{label}</td>
        {[pct(m.success_rate),num(m.mean_return),num(m.mean_length,1),num(m.mean_length*d.step_seconds,1),num(m.mean_total_rpm,0),num(m.mean_total_rpm_sq,0),num(m.mean_distance),num(m.mean_speed),signed(m.mean_current_assist,4),pct(m.unfinished),...[m.termination.goal,m.termination.out_of_bounds,m.termination.collision,m.termination.attitude,m.termination.timeout].map(pct)].map((v,i)=><td key={i}>{v}</td>)}</tr>)}</tbody></table></div>
    {!vals.length&&<Empty>无配对评估数据</Empty>}
  </section>
}
function Ablation({d}:Props){
  const rows:[string,string,EvalMetrics|undefined][]=[['涡街训练 → 稳态涡街',colors[3],d.scenarios.steady_karman?.ppo?.metrics],['静水训练 → 稳态涡街',colors[1],d.ablations?.no_current_policy_in_steady_karman?.metrics],['静水训练 → 静水',colors[0],d.scenarios.no_current?.ppo?.metrics]]
  const max=Math.max(1e-8,...rows.map(r=>Math.abs(r[2]?.mean_current_assist??0)))
  const a=rows[0][2],b=rows[1][2]
  return <section className="panel"><div className="bar"><h2><Waves/>洋流助力消融</h2><small>平均 v·v꜀　m²/s²</small></div>
    <div className="ablate">{rows.map(([name,color,m])=><div key={name}><span>{name}</span><div className="diverge"><i style={{background:color,width:Math.abs(m?.mean_current_assist??0)/max*50+'%',[(m?.mean_current_assist??0)<0?'right':'left']:'50%'}}/></div><b style={{color}}>{m?signed(m.mean_current_assist,4):'—'}</b><small>成功率 {m?pct(m.success_rate):'—'}</small></div>)}</div>
    <p className="note">{a&&b?'在相同的稳态涡街中，涡街训练策略相对静水迁入策略的平均助力差为 '+signed(a.mean_current_assist-b.mean_current_assist,4)+' m²/s²。':'缺少稳态策略或迁入评估，暂时无法计算助力差。'} 正值表示流速在航行方向上有正投影。请结合成功率、航时和 Σn² 判断节能效果。</p>
  </section>
}
function Comparisons({d}:Props){
  const ab=d.physics_comparison,sweep=d.pareto,sac=d.sac_showdown
  const sacKeys=Object.keys(sac??{})
  const [sacScene,setSacScene]=useState(sacKeys[0]??'')
  const [sacLogX,setSacLogX]=useState('对数步数')
  const activeSac=sacKeys.includes(sacScene)?sacScene:sacKeys[0]??''
  const lines:Series[]=[]
  if(sweep){
    const all=[...sweep.ppo_points,...sweep.pid_points]
    const front=new Set(sweep.frontier)
    const ok=(list:typeof all)=>list.filter(p=>p.success_rate>=1).sort((a,b)=>a.mean_time_s-b.mean_time_s)
    const ppoOk=ok(sweep.ppo_points),pidOk=ok(sweep.pid_points)
    const frontPts:Point[]=all.filter(p=>front.has(p.label))
      .map((p):Point=>[p.mean_time_s,p.mean_total_rpm_sq]).sort((a,b)=>a[0]-b[0])
    if(frontPts.length)lines.push({name:'非支配帕累托前沿 ('+frontPts.length+')',color:'#34d399',points:frontPts})
    if(ppoOk.length)lines.push({name:'PPO 能耗权重扫描',color:'#22d3ee',dash:true,points:ppoOk.map(p=>[p.mean_time_s,p.mean_total_rpm_sq])})
    if(pidOk.length)lines.push({name:'PID 固定转速基线',color:'#fbbf24',dash:true,points:pidOk.map(p=>[p.mean_time_s,p.mean_total_rpm_sq])})
  }
  const sacPair=activeSac?sac?.[activeSac]:undefined
  const sacLines=(field:'episode_return'|'success_rate'):Series[]=>{
    if(!sacPair)return []
    const toPts=(curve:TrainingPoint[]|undefined):Point[]=>{
      const pts:Point[]=[]
      for(const p of curve??[]){
        if(!p.completed)continue
        const x=(p.env_steps??0)/1e6,y=p[field]
        if(Number.isFinite(x)&&x>0&&Number.isFinite(y))pts.push([x,field==='success_rate'?y*100:y])
      }
      return pts
    }
    return [
      {name:'Pure-JAX SAC',color:'#22d3ee',points:toPts(sacPair.training?.curve)},
      {name:'配对 PPO',color:'#a78bfa',dash:true,points:toPts(sacPair.ppo?.training?.curve)},
    ]
  }
  if(!ab&&!sweep&&!sacKeys.length)return null
  return <>
    {(ab||sweep)&&<div className="charts">
      {ab&&<Chart title="相同指令下的物理差异 · v2 − v1" axis="航时 (s)" lines={[
        {name:'位置误差 (m)',color:colors[0],points:ab.time_s.map((t,i)=>[t,ab.position_error_m[i]])},
        {name:'累计 Σn² 差值 · 右轴',color:colors[2],right:true,points:ab.time_s.map((t,i)=>[t,ab.energy_delta[i]])}
      ]}/>}
      {sweep&&<Chart title="航时与二次能耗帕累托前沿 · Σn²" axis="平均航时 (s)" lines={lines}/>}
    </div>}
    {sacPair&&<div className="charts">
      <Chart key={'sac-ret-'+activeSac+sacLogX} title={'SAC vs PPO 样本效率 · 回合回报 ('+(names[activeSac]??activeSac)+')'} axis="环境步数 (M)" logX={sacLogX==='对数步数'} lines={sacLines('episode_return')}
        actions={<div className="row">{sacKeys.length>1&&<Select label="对决场景" value={activeSac} options={sacKeys.map(k=>[k,names[k]??k])} onChange={setSacScene}/>}<Segments values={['对数步数','线性步数']} value={sacLogX} change={setSacLogX}/></div>}/>
      <Chart key={'sac-succ-'+activeSac+sacLogX} title={'SAC vs PPO 样本效率 · 成功率 (%)'} axis="环境步数 (M)" logX={sacLogX==='对数步数'} yDomain={[0,100]} lines={sacLines('success_rate')}/>
    </div>}
    {sweep&&<section className="panel">
      <div className="bar"><h2><Table2/>航时–能耗帕累托扫描明细</h2><small>仅 100% 成功策略进入非支配前沿（共 {sweep.frontier.length} 项）</small></div>
      <div className="scroll"><table><thead><tr>{['策略','前沿','成功率','平均航时 s','Σn² 能耗','平均回报','洋流助力 m²/s²'].map(v=><th key={v}>{v}</th>)}</tr></thead>
        <tbody>{[...sweep.ppo_points,...sweep.pid_points].map(p=>{
          const isFront=sweep.frontier.includes(p.label)
          return <tr key={p.label} className={isFront?'highlight':''}>
            <td><Dot color={p.label.startsWith('PID')?'#fbbf24':'#22d3ee'}/>{p.label}</td>
            <td>{isFront?'★ 前沿':'—'}</td><td>{pct(p.success_rate)}</td><td>{num(p.mean_time_s,1)}</td>
            <td>{num(p.mean_total_rpm_sq,0)}</td><td>{num(p.mean_return)}</td><td>{p.mean_current_assist!=null?signed(p.mean_current_assist,4):'—'}</td>
          </tr>
        })}</tbody></table></div>
    </section>}
  </>
}
export function Training({d}:Props){
  const keys=scenarioKeys(d),[k,set]=useState(keys[0]),[axis,axisSet]=useState('环境步数 (M)'),[diag,setDiag]=useState('value_loss')
  const chosen=k==='all'?keys:[k],s=d.scenarios[k],wall=axis.includes('耗时')
  const abscissa=(p:TrainingPoint)=>wall?p.wall_seconds??NaN:(p.env_steps??p.update*d.config.num_envs*d.config.num_rollout_steps)/1e6
  const end=chosen.reduce((max,key)=>Math.max(max,...(d.scenarios[key].training?.curve.map(abscissa).filter(Number.isFinite)??[])),0)||1
  function lines(key:keyof TrainingPoint,name:string,c:number,right=false):Series[]{
    const out:Series[]=[]
    const toPts=(curve:TrainingPoint[]|undefined):Point[]=>{
      const pts:Point[]=[]
      for(const p of curve??[]){
        if(!p.completed&&['episode_return','episode_length','success_rate'].includes(key))continue
        const x=abscissa(p),v=p[key]
        if(Number.isFinite(x)&&v!=null&&Number.isFinite(v))pts.push([x,v*(key==='success_rate'?100:1)])
      }
      return pts
    }
    chosen.forEach((scene,i)=>{
      const isGru=scene==='pomdp_blind_current'
      const tag=chosen.length>1?(names[scene]??scene)+' ':isGru?'GRU-PPO ':''
      out.push({name:tag+name,color:colors[chosen.length>1?i%7:c],points:toPts(d.scenarios[scene].training?.curve),right,dash:right})
      if(chosen.length===1&&isGru&&d.scenarios[scene].mlp_ppo?.training?.curve&&!right){
        out.push({name:'MLP-PPO '+name,color:colors[1],points:toPts(d.scenarios[scene].mlp_ppo?.training?.curve),dash:true})
      }
    })
    return out
  }
  const ret=lines('episode_return','PPO',0)
  for(const scene of chosen)for(const rpm of [450,600]){
    const m=d.scenarios[scene].pid['pid_'+rpm]?.metrics
    if(m)ret.push(ref((chosen.length>1?names[scene]+' ':'')+'PID@'+rpm,rpm===450?colors[2]:colors[4],m.mean_return,end))
  }
  const common={axis,domain:[0,end] as Point}
  return <div className="stack">
    <div className="pagebar"><h2><ChartNoAxesCombined/>训练与消融复盘</h2><Scenario d={d} value={k} onChange={set} all/><div className="spacer"/><small>{hint}</small><Segments values={['环境步数 (M)','训练耗时 (s)']} value={axis} change={axisSet}/></div>
    <div className="charts" key={k+axis}>
      <Chart {...common} title="回合回报 · Episode Return" lines={ret}/>
      <Chart {...common} title="成功率 · Success Rate (%)" lines={lines('success_rate','成功率',3)} yDomain={[0,100]}/>
      <Chart {...common} title="回合长度与推进器转速" lines={[...lines('episode_length','步数',0),...lines('rpm','RPM 右轴',2,true)]}/>
      <Chart {...common} title="PPO 诊断" lines={lines(diag as keyof TrainingPoint,diag,1)} actions={<Select label="诊断指标" value={diag} options={['value_loss','approx_kl','entropy'].map(v=>[v,v])} onChange={setDiag}/>}/>
    </div>
    <div className="note">回合统计跳过未完结任何回合的更新。{wall?'耗时按训练块末尾记录，同块更新共用时间戳。':''} {s?.training&&<>训练耗时 {num(s.training.seconds_including_compile)} s　含编译 {num(s.training.sps_including_compile,0)} SPS　稳态 {num(s.training.steady_sps,0)} SPS</>}</div>
    <Comparisons d={d}/>
    {chosen.map(scene=><Evaluation key={scene} d={d} k={scene}/>)}<Ablation d={d}/>
  </div>
}
function duration(sps:number){
  const s=1e8/sps
  return s>=3600?num(s/3600,1)+' h':s>=60?num(s/60,1)+' min':num(s,1)+' s'
}
export function Bench({d}:Props){
  const [mode,set]=useState('对数'),b=d.benchmarks
  const lines:Series[]=[],rows:{point:BenchPoint;name:string;color:string}[]=[]
  const base=b?.numpy_cpu_physics.sps??0
  const cards:{label:string;value:string;caption:string;color:string}[]=[]
  const sizes:number[]=[]
  for(const [key,device] of Object.entries(b?.jax??{})){
    const gpu=key==='gpu'
    const ppo=[...(device.ppo_scaling??[])]
    if(!ppo.some(v=>v.envs===device.ppo.envs&&v.sps===device.ppo.sps))ppo.push(device.ppo)
    const sets=[device.physics,device.rollout,ppo]
    sets.forEach((points,i)=>{
      const name='JAX '+(gpu?device.device.replace('NVIDIA GeForce ',''):key.toUpperCase())+' '+['Physics','Rollout','PPO'][i]
      const color=(gpu?[colors[0],colors[3],colors[1]]:[colors[5],colors[2],colors[4]])[i]
      const sorted=[...points].sort((a,b)=>a.envs-b.envs)
      for(const point of sorted){sizes.push(point.envs);rows.push({point,name,color})}
      if(gpu||i<2)lines.push({name,color,points:sorted.map(p=>[p.envs,p.sps]),dash:!gpu})
      if(gpu){
        const peak=sorted.reduce<BenchPoint|undefined>((a,p)=>!a||p.sps>a.sps?p:a,undefined)
        cards.push({label:['物理仿真峰值','Rollout 峰值','端到端 PPO 峰值'][i],color,value:num(peak?.sps,0),caption:peak?peak.envs+' 环境 · 1 亿步约 '+duration(peak.sps):'无采样点'})
      }
    })
  }
  const peak=Math.max(0,...(b?.jax.gpu?.physics.map(p=>p.sps)??[]))
  if(!cards.length)for(const label of ['物理仿真峰值','Rollout 峰值','端到端 PPO 峰值'])cards.push({label,value:'—',caption:'本次未提供 GPU 基准',color:colors[0]})
  cards.push({label:'相对 NumPy 单核加速',value:peak&&base?num(peak/base,1)+'×':'—',color:colors[2],caption:base?'NumPy 1 亿步约 '+duration(base):'缺少 NumPy 基线'})
  const max=Math.max(2,...sizes)
  if(base)lines.unshift(ref('NumPy 1-Env CPU','#a3b9cf',base,max,1))
  return <div className="stack"><div className="pagebar"><h2><Cpu/>JAX 并行基准</h2><small>{b?.jax.gpu?.device??'GPU 不可用'}　·　JAX {d.jax_version}</small><div className="spacer"/><small>{hint}</small></div>
    <div className="metrics">{cards.map(({label,value,color,caption},i)=><section key={label} className="panel"><span>{label}</span><strong style={{color}}>{value}{i<3&&<small> SPS</small>}</strong><small>{caption}</small></section>)}</div>
    {b&&rows.length?<><Chart key={mode} title="并行规模与稳态吞吐 · SPS" large axis="并行环境数" lines={lines} log={mode==='对数'} logX={mode==='对数'} domain={[1,max]} actions={<Segments value={mode} values={['对数','线性']} change={set}/>}/>
    <p className="note">只有 Physics 与 NumPy 的计算范围相同。Rollout 还包括采样、奖励和重置，PPO 再计入 GAE 与优化。按峰值 SPS 推算 1 亿步，不含编译。旧版 Gazebo 缺少同口径计时，未计算相对倍数。</p>
    <section className="panel"><div className="bar"><h2><Gauge/>XLA 编译与稳态执行</h2><small>基线 {num(base,0)} SPS</small></div>
      <div className="scroll tall"><table><thead><tr>{['设备与任务','并行环境','编译 s','稳态 s','步数','重复','SPS','SPS / NumPy'].map(x=><th key={x}>{x}</th>)}</tr></thead>
        <tbody>{rows.sort((a,b)=>a.point.envs-b.point.envs).map(({point:p,name,color},i)=><tr key={i}><td><Dot color={color}/>{name}</td><td>{p.envs}</td><td>{num(p.compile_seconds,4)}</td><td>{num(p.seconds,6)}</td><td>{num(p.transitions,0)}</td><td>{p.repeats}</td><td>{num(p.sps,0)}</td><td className="cyan">{num(p.sps/base,2)}×</td></tr>)}</tbody></table></div></section></>:<section className="panel"><Empty>本次导出未包含设备压测结果</Empty></section>}
    <section className="panel"><div className="bar"><h2><ShieldCheck/>6-DOF 动力学精度验真</h2><small>双精度 NumPy 对照 · 最大绝对误差 {d.dynamics.max_abs_error.toExponential(4)}</small></div>
      <div className="cases">{Object.entries(d.dynamics.cases).map(([key,v])=>{
        const rpm=Number(key.split('_').at(-1))
        return <div key={key}><small>{key.startsWith('fossen')?'Fossen 原系数':key.startsWith('maneuverable')?'机动系数':key}　{isFinite(rpm)?(rpm>0?'正转':rpm<0?'反转':'零速')+' '+rpm+' RPM':''}</small><b className={v<3.3e-5?'green':'coral'}>{v.toExponential(5)} {v<3.3e-5?'<':'≥'} 3.3e−5</b></div>
      })}</div></section>
  </div>
}

export function Inspector({d}:Props){
  const [k,set]=useState(scenarioKeys(d)[0]),tracks=policies(d,k).filter(hasTrack)
  const [main,select]=useState('ppo'),[compare,overlay]=useState('default')
  const p=tracks.find(t=>t.id===main)??tracks[0],others=tracks.filter(t=>t!==p)
  const other=compare==='default'?others.find(t=>t.id==='pid_600')??others.find(t=>t.id==='pid_450'):others.find(t=>t.id===compare)
  const link=useCursor()
  const options=(list:Track[]):[string,string][]=>list.map(t=>[t.id,t.label])
  const plotted=[p,other].filter((t):t is Track=>!!t)
  const end=Math.max(1,...plotted.map(t=>t.trajectory.step.at(-1)!))*d.step_seconds
  const shared={axis:'时间 (s)',domain:[0,end] as Point,link}
  function lines(labels:string[],read:(t:TrajectoryData,i:number)=>number[],right=-1){
    return plotted.flatMap((o,j)=>{
      const t=o.trajectory,values=t.step.map((_,i)=>read(t,i))
      return labels.map((label,i):Series=>({name:o.short+' · '+label,color:[colors[0],colors[3],colors[1],colors[2]][i],dash:!!j,right:i===right,points:t.step.map((v,n)=>[v*d.step_seconds,values[n][i]])}))
    })
  }
  function reset(){link.zoom(undefined);link.move(undefined)}
  return <div className="stack"><div className="pagebar">
    <h2><Activity/>6-DOF 遥测深析</h2>
    <Scenario d={d} value={k} onChange={v=>{set(v);select('ppo');overlay('default');reset()}}/>
    {p&&<><Select label="主策略" icon={<Database size={14}/>} value={p.id} options={options(tracks)} onChange={v=>{select(v);if(other?.id===v)overlay('');reset()}}/>
      <ArrowLeftRight size={16}/><Select label="对比策略" value={other?.id??''} onChange={v=>{overlay(v);reset()}} options={[[ '', '不叠加'],...options(others)]}/></>}
    <div className="spacer"/><small>{hint}</small></div>
    {p?<><div className="charts">
      <Chart {...shared} title="空间位置与目标距离 · m" lines={lines(['x','y','z','Δd'],(t,i)=>[...t.eta[i].slice(0,3),t.delta_d[i]])}/>
      <Chart {...shared} title="欧拉姿态角 · deg" lines={[...lines(['Roll φ','Pitch θ','Yaw ψ'],(t,i)=>t.eta[i].slice(3).map(deg)),ref('+60°',colors[4],60,end),ref('−60°',colors[4],-60,end)]}/>
      <Chart {...shared} title="机体速度与海流 · m/s" lines={lines(['u','v','w','|v꜀|'],(t,i)=>[...t.nu[i].slice(0,3),Math.hypot(...t.current_ned[i])])}/>
      <Chart {...shared} title="执行器与洋流助力" lines={lines(['δr °','δs °','v·v꜀ m²/s²','n RPM 右轴'],(t,i)=>[deg(t.u_actual[i][0]),deg(t.u_actual[i][1]),t.current_assist[i],t.u_actual[i][2]],3)}/>
    </div><p className="note">实线为主策略，虚线为对比策略。±60° 安全界线仅适用于横滚和俯仰。洋流助力表示对地速度与洋流的点积。点击图例可单独隐藏曲线。</p></>:<section className="panel"><Empty>本场景没有可用轨迹</Empty></section>}
  </div>
}
