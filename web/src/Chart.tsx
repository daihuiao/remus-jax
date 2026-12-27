import { useId, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { ScanLine, ZoomOut } from 'lucide-react'
import { clamp, num } from './data'
import { Empty } from './ui'

export type Point=[number,number]
export type Series={name:string;color:string;points:Point[];dash?:boolean;right?:boolean;ref?:boolean}
type Range=[number,number]
export function useCursor(){
  const [hover,move]=useState<number>(),[range,zoom]=useState<Range>()
  return {hover,move,range,zoom}
}
function extent(input:number[],fixed?:Range):Range {
  if(fixed)return fixed
  let lo=Infinity,hi=-Infinity
  for(const v of input)if(Number.isFinite(v)){lo=Math.min(v,lo);hi=Math.max(v,hi)}
  if(!isFinite(lo))return [0,1]
  const pad=(hi-lo||Math.abs(hi)||1)*.075
  return [lo-pad,hi+pad]
}
function nearest(points:Point[],x:number) {
  let l=0,r=points.length
  while(l<r){const m=(l+r)>>>1;if(points[m][0]<x)l=m+1;else r=m}
  const a=points[l-1],b=points[l]
  return !b||(a&&x-a[0]<b[0]-x)?a:b
}
function short(v:number){
  const a=Math.abs(v)
  if(a>=1e6)return +(v/1e6).toFixed(2)+'M'
  if(a>=1e4)return +(v/1e3).toFixed(1)+'k'
  if(a>0&&a<.001)return v.toExponential(1)
  return String(+v.toPrecision(4))
}
export function Chart({title,lines,axis,actions,log=false,logX=false,domain,yDomain,link,large=false}:{
  title:string;lines:Series[];axis:string;actions?:ReactNode;log?:boolean;logX?:boolean;domain?:Range;yDomain?:Range;link?:ReturnType<typeof useCursor>;large?:boolean
}){
  const own=useCursor(),{hover,move,range,zoom}=link??own,uid=useId()
  const [hidden,hide]=useState<string[]>([]),[inside,setInside]=useState(false),[drag,setDrag]=useState<Range>(),[mouseY,setY]=useState(0)
  const svg=useRef<SVGSVGElement>(null)
  const data=lines.filter(s=>s.points.length)
  const active=data.filter(l=>!hidden.includes(l.name))
  const w=large?1140:620,h=large?322:240,L=61,R=w-(lines.some(l=>l.right)?53:23),T=15,B=h-31
  const tx=(v:number)=>logX?Math.log2(v):v,fx=(v:number)=>logX?2**v:v
  const ty=(v:number)=>log?Math.log10(v):v,fy=(v:number)=>log?10**v:v
  const minX=domain?.[0]??Math.min(...data.map(l=>l.points[0][0])),maxX=domain?.[1]??Math.max(...data.map(l=>l.points.at(-1)![0]))
  const [x0,x1]=range??[minX,maxX===minX?minX+1:maxX]
  const x=(v:number)=>L+(tx(v)-tx(x0))/(tx(x1)-tx(x0))*(R-L)
  const inv=(a:number)=>fx(tx(x0)+clamp((a-L)/(R-L))*(tx(x1)-tx(x0)))
  const bounds=[false,true].map(right=>extent(active.filter(l=>!!l.right===right).flatMap(l=>l.points.map(p=>ty(p[1]))),right?undefined:yDomain))
  const y=(v:number,right=false)=>{const [a,b]=bounds[+right];return B-(ty(v)-a)/(b-a)*(B-T)}
  const rows=hover===undefined?[]:active.flatMap(l=>{
    if(hover<l.points[0][0]-1e-8||hover>l.points.at(-1)![0]+1e-8)return []
    const p=nearest(l.points,hover)
    if(!l.ref&&logX&&l.points.length<=12&&Math.abs(p[0]-hover)>1e-4)return []
    return [{...l,p}]
  })
  const pointer=(e:PointerEvent)=>{
    const rect=svg.current!.getBoundingClientRect()
    setY(clamp((e.clientY-rect.top)*h/rect.height,T,B))
    const px=clamp((e.clientX-rect.left)*w/rect.width,L,R),v=inv(px)
    if(drag)setDrag([drag[0],px])
    let nearestX=v,best=Infinity
    for(const l of active)if(!l.ref){
      const a=nearest(l.points,v)[0],diff=Math.abs(x(a)-px)
      if(diff<best){nearestX=a;best=diff}
    }
    move(clamp(nearestX,x0,x1))
  }
  const ticks=Array.from({length:6},(_,i)=>i/5)
  const ticksX=logX?Array.from({length:Math.max(1,Math.floor(tx(x1))-Math.ceil(tx(x0))+1)},(_,i)=>2**(Math.ceil(tx(x0))+i)):ticks.map(t=>inv(L+t*(R-L)))
  const px=hover===undefined?-1:x(hover)
  return <section className={'panel chart'+(large?' large':'')}>
    <div className="bar"><h2><ScanLine/>{title}</h2><div className="row">{range&&<button title="重置缩放" onClick={()=>zoom(undefined)}><ZoomOut size={16}/></button>}{actions}</div></div>
    {data.some(l=>!l.ref)?<>
      <div className="legend">{data.map(l=><button key={l.name} aria-pressed={!hidden.includes(l.name)} onClick={()=>hide(hidden.includes(l.name)?hidden.filter(n=>n!==l.name):[...hidden,l.name])}><i style={{borderColor:l.color,borderTopStyle:l.dash?'dashed':'solid'}}/>{l.name}</button>)}<small>{axis}</small></div>
      <div className="graph"><svg viewBox={'0 0 '+w+' '+h} ref={svg} onPointerEnter={()=>setInside(true)} onPointerMove={pointer}
        onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);const a=clamp(e.nativeEvent.offsetX*w/e.currentTarget.getBoundingClientRect().width,L,R);setDrag([a,a]);pointer(e)}}
        onPointerUp={()=>{if(drag&&Math.abs(drag[1]-drag[0])>12)zoom([inv(Math.min(...drag)),inv(Math.max(...drag))]);setDrag(undefined)}}
        onDoubleClick={()=>zoom(undefined)}
        onPointerLeave={()=>{move(undefined);setInside(false);setDrag(undefined)}} onPointerCancel={()=>setDrag(undefined)}>
        <defs><clipPath id={uid}><rect x={L-3} y={T-3} width={R-L+6} height={B-T+6}/></clipPath></defs>
        {ticks.map(t=><g key={t}><line x1={L} y1={B-t*(B-T)} x2={R} y2={B-t*(B-T)}/>{bounds.map(([lo,hi],i)=>(!i||active.some(l=>l.right))&&<text key={i} x={i?R+8:L-9} y={B-t*(B-T)+4} textAnchor={i?'start':'end'}>{short(fy(lo+(hi-lo)*t))}</text>)}</g>)}
        {ticksX.map(v=><g key={v}><line x1={x(v)} x2={x(v)} y1={T} y2={B}/><text x={x(v)} y={B+21} textAnchor="middle">{short(v)}</text></g>)}
        <g clipPath={'url(#'+uid+')'}>{active.map(l=><g key={l.name}>
          <path stroke={l.color} strokeWidth={l.ref?1.2:1.85} strokeDasharray={l.dash?'5 4':undefined} fill="none" d={l.points.map(([a,b],i)=>(i&&!(l.name.includes('Yaw')&&Math.abs(b-l.points[i-1][1])>180)?'L':'M')+x(a).toFixed(2)+' '+y(b,l.right).toFixed(2)).join(' ')}/>
          {!l.ref&&l.points.length<=24&&l.points.map(([a,b],j)=><circle key={j} cx={x(a)} cy={y(b,l.right)} r="3.3" fill={l.color}/>)}
        </g>)}
        {px>=L&&px<=R&&<g className="cross"><line x1={px} x2={px} y1={T} y2={B}/>{inside&&<line x1={L} x2={R} y1={mouseY} y2={mouseY}/>}{rows.map(r=><circle key={r.name} cx={r.ref?px:x(r.p[0])} cy={y(r.p[1],r.right)} r={3.5} fill={r.color} stroke="#e0faff"/>)}</g>}
        {drag&&<rect x={Math.min(...drag)} width={Math.abs(drag[1]-drag[0])} y={T} height={B-T} fill="#22d3ee28"/>}</g>
      </svg>
      {hover!==undefined&&inside&&!drag&&<div className="tooltip" style={px>w/2?{right:(1-px/w)*100+2+'%'}:{left:px/w*100+2+'%'}}><b>{axis}　{+hover.toPrecision(7)}</b>{rows.map(r=><div key={r.name}><span style={{color:r.color}}>{r.name}</span><strong>{Math.abs(r.p[1])>=10000?num(r.p[1],1):+r.p[1].toPrecision(6)}</strong></div>)}</div>}
      </div>
    </>:<Empty>暂无可绘制的数据</Empty>}
  </section>
}
