import { Component, useEffect, useRef, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, ChartNoAxesCombined, CircuitBoard, Cpu, FileClock, FileUp, Gauge, Info, Layers3, Radio, RefreshCw, Target, Waves, X } from 'lucide-react'
import { num, parseData, pct, scenarioKeys } from './data'
import type { DashboardData } from './types'
import { Replay } from './Replay'
import { Training, Inspector, Bench } from './Analytics'
import { Audit } from './Audit'
import './style.css'

const tabs=['涡街仿真回放','训练与消融复盘','JAX 并行基准','6-DOF 遥测深析','旧工程审计与重构复盘']
const icons=[Waves,ChartNoAxesCombined,Cpu,Activity,FileClock]
type Run={data:DashboardData;file:string;id:number}
class Boundary extends Component<{children:ReactNode},{bad:boolean}> {
  state={bad:false}
  static getDerivedStateFromError(){return {bad:true}}
  render(){return this.state.bad?<div className="panel empty">数据字段异常，无法显示该视图。请检查导出文件或重新导入。</div>:this.props.children}
}
function Header({run,tab,setTab,pick,reload}:{run?:Run;tab:number;setTab:(n:number)=>void;pick:()=>void;reload:()=>void}){
  const [show,setShow]=useState(false)
  const d=run?.data,gpu=d?.benchmarks?.jax.gpu,device=gpu?.device.replace(/^NVIDIA (GeForce )?/,'').replace(' 示例','')??d?.devices[0]??'GTX 1080 Ti'
  const s=d?.scenarios.steady_karman??Object.values(d?.scenarios??{})[0]
  const peak=Math.max(0,...(gpu?.physics.map(p=>p.sps)??[]))
  const kpis=[
    {label:'并行环境',value:num(d?.config.num_envs,0),icon:Layers3,color:'var(--cyan)'},
    {label:'物理吞吐',value:peak?(peak/1e6).toFixed(2)+'M':'—',unit:'SPS',icon:Gauge,color:'var(--cyan)'},
    {label:'评估回合',value:num(d?.eval_episodes,0),icon:Radio,color:'var(--violet)'},
    {label:d?.scenarios.steady_karman?'稳态成功率':'PPO 成功率',value:s?.ppo?pct(s.ppo.metrics.success_rate):'—',icon:Target,color:'var(--green)'},
  ]
  return <header><div className="wrap top">
    <div className="brand"><img src="./mark.svg" alt=""/><div><h1>REMUS <em>100</em></h1><small>海洋机器人遥测工作台</small></div></div>
    <div className="device" title={d?.devices.join(' · ')}><CircuitBoard size={18}/>{device} · JAX {d?.jax_version}</div>
    <div className="kpis">{kpis.map(({icon:I,label,value,unit,color})=><div className="kpi" key={label}><I size={19} style={{color}}/><div><small>{label}</small><strong style={{color}}>{value} <small>{unit}</small></strong></div></div>)}</div>
    <button className="import" onClick={pick}><FileUp size={16}/>导入 JSON</button>
  </div>
  <div className="navline"><div className="wrap navbar"><nav>{tabs.map((v,i)=>{const I=icons[i];return <button aria-current={tab===i?'page':undefined} onClick={()=>setTab(i)} key={v}><I size={17}/>{v}</button>})}</nav>
  {run&&<div className="source"><button onClick={()=>setShow(!show)} className="connected" aria-expanded={show}><Info size={14}/>实验数据已载入</button>
    {show&&<div className="popover"><b>{run.file}</b><p>{('JAX '+d?.jax_version+' · Seed '+d?.seed+' · 回放 #'+d?.replay_index)}</p><p>默认读取 <code>public/data/dashboard_data.json</code>。也可导入本地文件，数据仅在浏览器中处理。</p><button className="outline" onClick={()=>{setShow(false);reload()}}><RefreshCw size={14}/>重新加载默认文件</button></div>}</div>}
  </div></div></header>
}
function App(){
  const params=new URLSearchParams(window.location.search)
  const initTab=Math.min(tabs.length-1,Math.max(0,Number(params.get('tab')??0)||0))
  const initScene=params.get('scene')??''
  const dataUrl=params.get('data')||'./data/dashboard_data.json'
  const input=useRef<HTMLInputElement>(null),serial=useRef(0)
  const [run,setRun]=useState<Run>(),[error,setError]=useState(''),[tab,setTab]=useState(initTab),[busy,setBusy]=useState(true)
  async function load(file?:File){
    const id=++serial.current
    setBusy(true);setError('')
    try {
      let raw
      if(file)raw=JSON.parse(await file.text())
      else {
        const res=await fetch(dataUrl,{cache:'no-store'})
        if(!res.ok||res.headers.get('content-type')?.includes('text/html'))throw Error('未找到 '+dataUrl)
        if(dataUrl.endsWith('.gz')&&'DecompressionStream' in window&&res.body){
          raw=await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).json()
        } else {
          raw=await res.json()
        }
      }
      const data=parseData(raw)
      if(id===serial.current)setRun({data,file:file?.name??dataUrl.split('/').pop()??'dashboard_data.json',id})
    } catch(err){
      const message=err instanceof SyntaxError?'文件不是有效的 JSON':err instanceof Error?err.message:'读取文件失败'
      if(id===serial.current)setError(message+(run?'，已保留原数据。':''))
    } finally {if(id===serial.current)setBusy(false)}
  }
  useEffect(()=>{void load()},[])
  const d=run?.data
  const defaultScene=d?(initScene&&Object.hasOwn(d.scenarios,initScene)?initScene:scenarioKeys(d)[0]):''
  return <><Header {...{run,tab,setTab,pick:()=>input.current?.click(),reload:()=>load()}}/>
    <input hidden ref={input} type="file" accept=".json,application/json" onChange={e=>{const f=e.target.files?.[0];if(f)void load(f);e.target.value=''}}/>
    <main className="wrap">
      {error&&run&&<div className="notice" role="alert">{error}<button aria-label="关闭错误" onClick={()=>setError('')}><X size={16}/></button></div>}
      {busy&&<div className="loading">正在读取实验遥测数据 …</div>}
      {!run&&!busy&&(tab===4?<Audit/>:<section className="panel missing"><Waves size={46}/><h2>{error||'尚未载入实验数据'}</h2>
        <p>将导出文件放入 <code>web/public/data/dashboard_data.json</code>，或从本机导入 JSON。旧工程审计页可直接查看。</p>
        <div className="row"><button className="import" onClick={()=>input.current?.click()}><FileUp size={16}/>导入 JSON</button><button className="outline" onClick={()=>load()}><RefreshCw size={16}/>重试</button></div></section>)}
      {run&&d&&<Boundary key={run.id+'-'+tab}>
        {tab===0?<Replay d={d} initial={defaultScene}/>:tab===1?<Training d={d}/>:tab===2?<Bench d={d}/>:tab===3?<Inspector d={d}/>:<Audit/>}
      </Boundary>}
    </main>
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
