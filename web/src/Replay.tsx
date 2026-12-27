import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { Activity, ChartBar, Check, ChevronDown, Crosshair, Expand, Layers, LocateFixed, Maximize2, Minus, Pause, Play, Plus, RotateCcw, SkipBack, SkipForward, SlidersHorizontal, Waves } from 'lucide-react'
import { atStep, clamp, deg, hasTrack, num, policies, signed, type Track } from './data'
import { Ocean, type Frame, type Layer, type Paint } from './ocean'
import { Dot, Empty, Scenario, Select } from './ui'
import type { DashboardData } from './types'

function Viewport({frame}:{frame:Frame}) {
  const canvas=useRef<HTMLCanvasElement>(null),engine=useRef<Ocean|null>(null),data=useRef(frame)
  const drag=useRef<[number,number]|null>(null)
  useEffect(()=>{data.current=frame},[frame])
  useEffect(()=>{
    const el=canvas.current!, ocean=engine.current=new Ocean(el)
    let raf=0,last=0
    function draw(now:number){
      if(now-last>=1000/45){ocean.draw(data.current,Math.min(.06,(now-last)/1000));last=now}
      raf=requestAnimationFrame(draw)
    }
    raf=requestAnimationFrame(draw)
    function wheel(e:WheelEvent){if(e.ctrlKey||e.metaKey){e.preventDefault();ocean.magnify(Math.exp(-e.deltaY*.008))}}
    el.addEventListener('wheel',wheel,{passive:false})
    return ()=>{cancelAnimationFrame(raf);el.removeEventListener('wheel',wheel)}
  },[])
  const curl=frame.layer==='curl',ppm=frame.paint==='rpm'
  return <div className="viewport">
    <canvas ref={canvas} aria-label="REMUS 100 卡门涡街轨迹，悬停读取局部流速，放大后拖动平移"
      onPointerDown={e=>{drag.current=[e.clientX,e.clientY];e.currentTarget.setPointerCapture(e.pointerId)}}
      onPointerUp={()=>{drag.current=null}} onPointerCancel={()=>{drag.current=null}}
      onPointerMove={e=>{
        const ocean=engine.current
        if(!ocean)return
        if(drag.current){ocean.pan(e.clientX-drag.current[0],e.clientY-drag.current[1]);drag.current=[e.clientX,e.clientY];ocean.point=undefined}
        else ocean.point=[e.nativeEvent.offsetX,e.nativeEvent.offsetY]
      }} onPointerLeave={()=>{if(engine.current)engine.current.point=undefined}} onDoubleClick={()=>engine.current?.reset()}/>
    <div className="mapLegend">
      {frame.scale!==0&&(curl||frame.layer==='speed')&&<div><b>{curl?'ωz  (s⁻¹)':'|v|  (m/s)'}</b><span className={curl?'curl':'speed'}><i/>{curl?'−0.72':'0'}<em>{curl?'0':'0.63'}</em>{curl?'+0.72':'1.25'}</span></div>}
      {frame.paint!=='policy'&&<div><b>{ppm?'n (RPM)':'v·v꜀'}</b><span className={frame.paint}><i/>{ppm?'0':'−0.5'}<em>{ppm?'300':'0'}</em>{ppm?'600':'+0.5'}</span></div>}
      {!frame.scale&&<b>静水 · 洋流关闭</b>}
    </div>
    <div className="zoom"><button title="放大" onClick={()=>engine.current?.magnify(1.35)}><Plus/></button><button title="缩小" onClick={()=>engine.current?.magnify(1/1.35)}><Minus/></button><button title="恢复视野" onClick={()=>engine.current?.reset()}><LocateFixed/></button></div>
  </div>
}

function Instruments({rpm,yaw}:{rpm:number;yaw:number}){
  return <div className="instruments">
    <div><svg viewBox="0 0 158 124" aria-label="推进器仪表">
      <defs><radialGradient id="rg"><stop stopColor="#fbbf24" stopOpacity=".1"/><stop offset="1" stopColor="#fbbf24" stopOpacity="0"/></radialGradient></defs>
      <circle cx="79" cy="66" r="61" fill="url(#rg)"/>
      {Array.from({length:61},(_,i)=><line key={i} x1="79" y1="9" x2="79" y2="18" transform={'rotate('+(i*4.5-135)+' 79 66)'} stroke={rpm>=i*10?'#fbbf24':'#2a3e52'} strokeWidth="2.75"/>)}
      {Array.from({length:13},(_,i)=><line key={i} x1="79" y1="22" x2="79" y2={i%3===0?28:25} transform={'rotate('+(i*22.5-135)+' 79 66)'} stroke="#8798af"/>)}
      <text x="79" y="71" fill="var(--gold)" fontSize="27" fontWeight="650">{num(rpm,0)}</text><text x="79" y="87" fontSize="11">RPM</text>
      <text x="37" y="117">0</text><text x="122" y="117">600</text>
    </svg><span>推进器转速 <em>n</em></span></div>
    <div><svg viewBox="0 0 158 124" aria-label="航向角仪表">
      <circle cx="79" cy="62" r="56" stroke="#28485d" fill="#0a1d30"/>
      {Array.from({length:72},(_,i)=><line key={i} x1="79" y1="8" x2="79" y2={i%3===0?15:11} transform={'rotate('+i*5+' 79 62)'} stroke={i%18===0?'#22d3ee':'#50809b'} strokeWidth={i%3===0?1.35:1}/>)}
      <g fontSize="10"><text x="79" y="27" fill="var(--cyan)">N</text><text x="119" y="66">E</text><text x="79" y="105">S</text><text x="39" y="66">W</text></g>
      <circle cx="79" cy="62" r="31" fill="none" stroke="#244258" strokeDasharray="2 3"/>
      <g transform={'rotate('+yaw+' 79 62)'}><path d="M79 31 90 73 79 66 68 73Z" fill="#22d3ee"/><path d="M79 31 79 66 68 73Z" fill="#b6fbff"/></g>
    </svg><span>航向角 ψ <b>{num(yaw,1)}°</b></span></div>
  </div>
}
const types:Record<string,string>={progress:'距离进度',heading:'航向误差',thruster:'推进器',thruster_sq:'二次能耗',goal:'目标达成',pitch_error:'俯仰误差',pitch:'俯仰',roll:'横滚',angular_rate:'角速度',distance:'目标距离',time:'时间',action:'动作',out_of_bounds:'越界',collision:'碰撞',attitude:'姿态',timeout:'超时',sonar:'声纳净距',dock_align:'对接减速与对准'}
const reasons=['航行中','已抵达','越界','碰撞','姿态超限','超时']
function HUD({p,tracks,focus,step}:{p:Track;tracks:Track[];focus:(id:string)=>void;step:number}){
  const [more,setMore]=useState(false)
  const t=p.trajectory,i=atStep(t,step),initial=p.initial
  const vector=(key:'nu'|'current_ned'|'u_actual'|'eta')=>t[key][i]??(Array.isArray(initial?.[key])?initial[key] as number[]:key==='eta'?t.eta[0]:[0,0,0])
  const e=vector('eta'),v=vector('nu'),cur=vector('current_ned'),rpm=vector('u_actual')[2]
  const dist=t.delta_d[i]??Math.hypot(...(initial?.goal??t.goal[0]).map((g,j)=>e[j]-g))
  const energy=useMemo(()=>{let sum=0;return t.u_actual.map(a=>sum+=a[2]**2)},[t])
  const keys=Object.keys(t.reward_terms).sort((a,b)=>Object.keys(types).indexOf(a)-Object.keys(types).indexOf(b))
  const value=(k:string)=>t.reward_terms[k][i]??0
  const max=Math.max(1e-8,...keys.map(k=>Math.abs(value(k))))
  const rows:[string,string,string[],number[]][]=[['位置','m',['x','y','z'],e],['姿态','°',['φ','θ','ψ'],e.slice(3).map(deg)],['速度','m/s',['u','v','w'],v],['洋流','m/s',['u꜀','v꜀','w꜀'],cur]]
  return <aside>
    <section className="panel hud">
      <div className="bar"><h2><Activity/>实时遥测</h2><Select label="焦点策略" value={p.id} icon={<Dot color={p.color}/>} options={tracks.map(o=>[o.id,o.label])} onChange={focus}/></div>
      <Instruments rpm={rpm} yaw={deg(e[5])}/>
      <div className="readouts">{rows.map(([l,u,k,a])=><div key={l} className="matrix"><div>{l} <small>{u}</small></div>{k.map((v,j)=><span key={v}><i>{v}</i>{num(a[j],2)}</span>)}</div>)}</div>
      <div className="summaries">
        <div><span>目标距离 Δd</span><b>{num(dist)}<small> m</small></b></div>
        <div><span>洋流助力 v·v꜀</span><b className={(t.current_assist[i]??0)<0?'coral':'green'}>{signed(t.current_assist[i]??0,3)}<small> m²/s²</small></b></div>
        <div title={'累计转速平方和 = '+num(energy[i]??0,0)+' RPM²'}><span>累计能耗 Σn²</span><b className="gold">{num((energy[i]??0)/1e6)}<small> M</small></b></div>
      </div>
      {t.dock_speed_ok&&t.dock_heading_ok&&i>=0&&<div className="summaries">
        <div><span>对接速度 ≤0.70</span><b className={t.dock_speed_ok[i]?'green':'coral'}>{t.dock_speed_ok[i]?'达标':'过快'}</b></div>
        <div><span>对接航向 90°±40°</span><b className={t.dock_heading_ok[i]?'green':'coral'}>{t.dock_heading_ok[i]?'对准':'偏航'}</b></div>
        <div><span>最近声纳</span><b>{t.sonar_dists?.[i]?num(Math.min(...t.sonar_dists[i])*(p.sonar_max_range??15),2):'—'}<small> m</small></b></div>
      </div>}
    </section>
    <section className="panel reward">
      <div className="bar"><h2><ChartBar/>分项奖励</h2><span className="total">本步合计 <b className={t.reward[i]<0?'coral':'green'}>{signed(t.reward[i]??0,4)}</b></span></div>
      <div className="terms">{keys.filter((k,j)=>more||j<5||(['collision','out_of_bounds','timeout','attitude'].includes(k)&&!!value(k))).map(k=>{
        const v=value(k),width=Math.abs(v)/max*50
        return <div className="term" key={k} title={types[k]+' · '+v}><span>{k}</span><div><i style={{left:(v<0?50-width:50)+'%',width:width+'%',background:v<0?'var(--coral)':'var(--green)'}}/></div><b className={v===0?'':v>0?'green':'coral'}>{signed(v,4)}</b></div>
      })}</div>
      {keys.length>5&&<button className="more" aria-expanded={more} onClick={()=>setMore(!more)}>{more?'收起':'展开全部 '+keys.length+' 项'}<ChevronDown size={14}/></button>}
    </section>
  </aside>
}
export function Replay({d,initial}:{d:DashboardData;initial:string}){
  const [scene,setScene]=useState(initial),s=d.scenarios[scene]
  const tracks=useMemo(()=>policies(d,scene).filter(hasTrack),[d,scene])
  const [enabled,setEnabled]=useState(['ppo','pid_450']),[id,setId]=useState('ppo')
  const active=tracks.filter(p=>enabled.includes(p.id)),p=tracks.find(p=>p.id===id)??active[0]??tracks[0]
  const limit=Math.max(0,...[...active,...(p?[p]:[])].map(p=>p.trajectory.step.at(-1)!))
  const [cursor,setStep]=useState(Math.round((p?.trajectory.step.at(-1)??0)*.56)),step=Math.min(limit,cursor)
  const [running,play]=useState(false),[rate,setRate]=useState('1')
  const [layer,setLayer]=useState<Layer>('curl'),[paint,setPaint]=useState<Paint>('policy'),[particles,toggle]=useState(true),[expanded,expand]=useState(false)
  const pos=useRef(step)
  const seek=(n:number)=>{play(false);setStep(clamp(n,0,limit))}
  useEffect(()=>{pos.current=step},[step])
  useEffect(()=>{
    if(!running)return
    const start=performance.now(),first=pos.current
    let raf=0
    function tick(now:number){
      const n=first+Math.floor((now-start)*Number(rate)/(d.step_seconds*1000))
      setStep(Math.min(n,limit))
      if(n>=limit)play(false);else raf=requestAnimationFrame(tick)
    }
    raf=requestAnimationFrame(tick)
    return ()=>cancelAnimationFrame(raf)
  },[running,rate,d.step_seconds,limit])
  useEffect(()=>{
    const escape=(e:KeyboardEvent)=>{if(e.key==='Escape')expand(false)}
    window.addEventListener('keydown',escape);return ()=>window.removeEventListener('keydown',escape)
  },[])
  function sceneChange(k:string){
    const list=policies(d,k).filter(hasTrack)
    const defaults=list.filter(t=>['ppo','pid_450'].includes(t.id)).map(t=>t.id)
    setScene(k);setEnabled(defaults.length?defaults:list.slice(0,1).map(o=>o.id));setId(list[0]?.id??'')
    play(false);setStep(Math.round((list[0]?.trajectory.step.at(-1)??0)*.56))
  }
  function focus(key:string){
    setId(key);if(!enabled.includes(key))setEnabled([...enabled,key])
  }
  const idx=p?atStep(p.trajectory,step):-1
  const phase=Number(p?.initial?.flow_phase??0)
  return <div className="replay">
    <div className="left">
      <section className={'panel studio'+(expanded?' expanded':'')}>
        <div className="bar tools">
          <h2><Waves/>流场回放</h2>
          <Scenario d={d} value={scene} onChange={sceneChange}/>
          <div className="spacer"/>
          <Select label="流场底图" icon={<Layers size={15}/>} value={layer} options={[[ 'curl','涡量云图 ωz'],['speed','流速幅值 |v|'],['vector','纯矢量箭头'],['off','关闭底图']]} onChange={v=>setLayer(v as Layer)}/>
          <button className="switch" role="switch" aria-checked={particles&&s.current_on} disabled={!s.current_on} onClick={()=>toggle(!particles)}>流场粒子<i/></button>
          <button className="square" title={expanded?'退出全屏':'全屏查看'} onClick={()=>expand(!expanded)}>{expanded?<Expand/>:<Maximize2/>}</button>
        </div>
        <Viewport key={scene} frame={{flow:d.flow,scale:s.current_on?s.current_scale:0,time:s.time_varying?step*d.step_seconds+phase*d.step_seconds:0,paint,layer,particles,tracks:active,focus:p,step}}/>
        {p?<div className="scrubber">
          <div className="transport">
            <button title="重置" onClick={()=>seek(0)}><RotateCcw/></button>
            <button title="后退一步" onClick={()=>seek(step-1)}><SkipBack/></button>
            <button title={running?'暂停':'播放'} className="play" onClick={()=>{if(step>=limit)setStep(0);play(!running)}}>{running?<Pause/>:<Play/>}</button>
            <button title="前进一步" onClick={()=>seek(step+1)}><SkipForward/></button>
          </div>
          <span className="time">{num(step*d.step_seconds,1)} <small>s</small></span>
          <input aria-label="回放时间轴" type="range" min="0" max={limit} value={step} style={{'--progress':100*step/(limit||1)+'%'} as CSSProperties} onChange={e=>seek(+e.target.value)}/>
          <span className="counter">{step} <small>/ {limit} 步</small></span>
          <Select label="播放倍速" value={rate} options={['0.25','0.5','1','2','4'].map(x=>[x,x+'×'])} onChange={setRate}/>
        </div>:<Empty>该场景未导出回放轨迹，可在训练页查看评估指标。</Empty>}
      </section>
      {tracks.length>0&&<section className="panel overlays">
        <div className="bar"><h2><SlidersHorizontal/>策略叠加</h2><Select label="轨迹着色" value={paint} options={[[ 'policy','按策略配色'],['rpm','按转速 RPM'],['assist','按洋流助力']]} onChange={v=>setPaint(v as Paint)}/></div>
        <div className="checks">{tracks.map(o=><label key={o.id} style={{'--accent':o.color} as CSSProperties}><input type="checkbox" checked={enabled.includes(o.id)} onChange={e=>{
          const next=e.target.checked?[...enabled,o.id]:enabled.filter(k=>k!==o.id)
          setEnabled(next);if(!next.includes(id)&&next.length)setId(next[0])
        }}/><i><Check size={12} strokeWidth={3}/></i>{o.label}</label>)}</div>
      </section>}
    </div>
    {p?<HUD {...{p,tracks,focus,step}}/>:<section className="panel"><Empty>当前场景没有遥测记录</Empty></section>}
    <footer><span><Crosshair size={14}/>{'回放 #'+d.replay_index}　·　Δt {d.step_seconds} s　·　{p&&idx>=0?reasons[p.trajectory.reason[idx]]:'初始状态'}</span><span>网格 {d.flow.x.length} × {d.flow.y.length}　 /　{d.flow.u.length} 帧　 /　NED</span></footer>
  </div>
}
