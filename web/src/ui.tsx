import { ChevronDown, Database } from 'lucide-react'
import type { ReactNode } from 'react'
import type { DashboardData } from './types'
import { names, scenarioKeys } from './data'

export function Select({label,value,options,onChange,icon,tint,disabled}:{
  label:string; value:string; options:[string,string][]; onChange:(v:string)=>void; icon?:ReactNode; tint?:string; disabled?:boolean
}){
  return <label className="select" style={{color:tint}}>{icon}<select aria-label={label} value={value} disabled={disabled} onChange={e=>onChange(e.target.value)}>
    {options.map(([k,v])=><option key={k} value={k}>{v}</option>)}
  </select><ChevronDown size={14}/></label>
}
export function Scenario({d,value,onChange,all=false}:{d:DashboardData;value:string;onChange:(k:string)=>void;all?:boolean}){
  const options:[string,string][]=scenarioKeys(d).map(k=>[k,names[k]??k])
  if(all) options.unshift(['all','四场景总览对比'])
  return <Select label="仿真场景" {...{options,value,onChange}}/>
}
export function Segments({values,value,change}:{values:string[];value:string;change:(v:string)=>void}){
  return <div className="segments">{values.map(s=><button key={s} aria-pressed={s===value} onClick={()=>change(s)}>{s}</button>)}</div>
}
export function Empty({children}:{children:ReactNode}){
  return <div className="empty"><Database size={23}/>{children}</div>
}
export function Dot({color}:{color:string}){return <i className="dot" style={{background:color,color}}/>}
