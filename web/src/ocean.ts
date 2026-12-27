import { atStep, clamp, num, type Track } from './data'
import type { Flow } from './types'

export type Layer = 'curl'|'speed'|'vector'|'off'
export type Paint = 'policy'|'rpm'|'assist'
export interface Frame {
  flow:Flow; time:number; scale:number; layer:Layer; paint:Paint; particles:boolean
  tracks:Track[]; focus?:Track; step:number
}
type XY = [number,number]
type Ctx = CanvasRenderingContext2D
type Particle = { x:number; y:number; life:number; trail:XY[] }
const tau = Math.PI*2
const mix=(a:number,b:number,t:number)=>a+(b-a)*t

// The export may decimate time unevenly. The wrap gap is a real interval too.
export function phaseAt(f:Flow,seconds:number) {
  const n=f.u.length, count=f.total_source_frames??f.frames
  const phase=(seconds/f.dt_frame)%count, frame=(i:number)=>f.frame_indices?.[i]??i*count/n
  let a=n-1
  while(a>=0&&frame(a)>phase) a--
  if(a<0) a=n-1
  const b=(a+1)%n, span=frame(b)-frame(a)+(b===0?count:0)
  return {a,b,t:a===b?0:((phase-frame(a)+count)%count)/span}
}
export function sampler(f:Flow,time:number,scale:number) {
  const {a,b,t}=phaseAt(f,time), w=f.x.length,h=f.y.length
  const sx=(w-1)/(f.x[w-1]-f.x[0]), sy=(h-1)/(f.y[h-1]-f.y[0])
  const plane=(d:number[][][])=>d[a].map((row,j)=>row.map((v,i)=>scale*mix(v,d[b][j][i],t)))
  const u=plane(f.u),v=plane(f.v),omega=plane(f.vorticity)
  function get(x:number,y:number){
    const gx=clamp((x-f.x[0])*sx,0,w-1),gy=clamp((y-f.y[0])*sy,0,h-1)
    const ix=Math.min(gx|0,w-2),iy=Math.min(gy|0,h-2),tx=gx-ix,ty=gy-iy
    const bilinear=(p:number[][])=>mix(mix(p[iy][ix],p[iy][ix+1],tx),mix(p[iy+1][ix],p[iy+1][ix+1],tx),ty)
    return [bilinear(u),bilinear(v),bilinear(omega)]
  }
  return {get,u,v,omega,sx,sy}
}
const neg=[[7,21,38],[10,43,88],[14,72,157],[25,107,227],[66,160,255],[141,219,255]]
const pos=[[7,21,38],[56,29,60],[131,38,78],[217,54,93],[252,100,118],[255,187,170]]
const velocity=[[7,21,38],[18,45,93],[9,94,157],[8,157,188],[46,213,190],[232,238,141]]
function palette(stops:number[][],t:number){
  const k=clamp(t)*4.9999,i=k|0
  return stops[i].map((v,j)=>mix(v,stops[i+1][j],k-i))
}
const lut=(stops:number[][])=>Array.from({length:257},(_,i)=>palette(stops,(i/256)**.69))
const blue=lut(neg),red=lut(pos),speed=lut(velocity)
export function pathColor(paint:Paint,track:Track,i:number) {
  if(paint==='policy'||i<0) return track.color
  const t=track.trajectory
  const f=paint==='rpm'?clamp(t.u_actual[i][2]/600):clamp(.5+t.current_assist[i])
  return 'hsl('+ (paint==='rpm'?187-183*f:345-190*f)+' 94% 64%)'
}
function line(c:Ctx,x:number,y:number,x2:number,y2:number) {
  c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.stroke()
}
function circle(c:Ctx,x:number,y:number,r:number,fill?:string|CanvasGradient) {
  c.beginPath();c.arc(x,y,r,0,tau)
  if(fill){c.fillStyle=fill;c.fill()} else c.stroke()
}
function arrow(c:Ctx,x:number,y:number,u:number,v:number,color:string,base=3) {
  if(Math.hypot(u,v)<.5)return
  c.save();c.translate(x,y);c.rotate(Math.atan2(-v,u))
  const len=Math.hypot(u,v)
  c.strokeStyle=color;c.fillStyle=color;line(c,0,0,len,0)
  c.beginPath();c.moveTo(len+1,0);c.lineTo(len-base*1.6,-base);c.lineTo(len-base*1.6,base);c.fill();c.restore()
}
function label(c:Ctx,s:string,x:number,y:number,color:string,align:CanvasTextAlign='center'){
  c.save();c.font='600 11px ui-monospace, Menlo, monospace';c.textAlign=align;c.textBaseline='middle'
  c.shadowBlur=4;c.shadowColor='#020711';c.lineWidth=3;c.strokeStyle='#04101de0';c.strokeText(s,x,y);c.fillStyle=color;c.fillText(s,x,y);c.restore()
}
function vessel(c:Ctx,x:number,y:number,psi:number,rpm:number,dr:number,ds:number,color:string,s:number){
  c.save();c.translate(x,y);c.rotate(-psi);c.scale(s,s)
  const wake=10+Math.abs(rpm)*.047
  const glow=c.createLinearGradient(-17-wake,0,-14,0)
  glow.addColorStop(0,color+'00');glow.addColorStop(.75,color+'88');glow.addColorStop(1,'#efffff')
  c.fillStyle=glow;c.beginPath();c.moveTo(-16,-2.5);c.lineTo(-18-wake,-5);c.lineTo(-18-wake,5);c.lineTo(-16,2.5);c.fill()
  c.strokeStyle=color+'aa';c.lineWidth=.9;line(c,-17,0,-17-wake,0)
  c.shadowColor=color;c.shadowBlur=10
  c.fillStyle=color;c.strokeStyle='#02121f';c.lineWidth=1.2
  c.beginPath();c.moveTo(-8,0);c.lineTo(-16,-9);c.lineTo(-19,-9);c.lineTo(-16,0);c.lineTo(-19,9);c.lineTo(-16,9);c.closePath();c.fill();c.stroke()
  c.shadowBlur=0
  const metal=c.createLinearGradient(0,-5,0,5)
  metal.addColorStop(0,'#91adbc');metal.addColorStop(.35,'#ffffff');metal.addColorStop(.7,color);metal.addColorStop(1,'#235573')
  c.fillStyle=metal;c.beginPath();c.moveTo(-17,-1.7);c.quadraticCurveTo(-9,-5,4,-4.6);c.bezierCurveTo(12,-4.6,19,-2.5,20,0);c.bezierCurveTo(19,2.5,12,4.6,4,4.6);c.quadraticCurveTo(-9,5,-17,1.7);c.closePath();c.fill();c.stroke()
  c.fillStyle='#0b2436';c.fillRect(8,-4,2.5,8);c.fillRect(-10,-3,2,6)
  c.fillStyle=color;c.fillRect(3,-4,3,8)
  c.lineWidth=1.6;c.strokeStyle='#f1fcff';line(c,-14,0,-22,12*dr);line(c,-12,0,-18,-12*ds)
  c.restore()
}
// Project the measured slant ranges with the same Rz(psi) Ry(theta) Rx(phi)
// used by the simulator. Never stretch an elevated beam to its full range in XY.
export function sonarEndpoints(track:Track,i:number){
  const t=track.trajectory,distances=t.sonar_dists?.[i],dirs=track.sonar_directions
  if(!track.sonar_enabled || !distances || !dirs || !track.sonar_max_range)return []
  const [x,y,,roll,pitch,yaw]=t.eta[i],range=track.sonar_max_range
  return dirs.map(([u,v,w],j)=>{
    const lateral=Math.cos(roll)*v-Math.sin(roll)*w
    const forward=Math.cos(pitch)*u+Math.sin(pitch)*(Math.sin(roll)*v+Math.cos(roll)*w)
    const d=distances[j]*range
    return {x:x+d*(Math.cos(yaw)*forward-Math.sin(yaw)*lateral),
            y:y+d*(Math.sin(yaw)*forward+Math.cos(yaw)*lateral),hit:distances[j]<1}
  })
}
export class Ocean {
  private canvas:HTMLCanvasElement
  private c:Ctx
  private raster=document.createElement('canvas')
  private particles:Particle[]=[]
  private field?:ReturnType<typeof sampler>
  private cacheKey=''
  private flow?:Flow
  private last=0
  private zoom=1
  private targetZoom=1
  private dx=0
  private dy=0
  private metres=1
  private center:XY=[0,0]
  point?:XY
  constructor(canvas:HTMLCanvasElement){
    this.canvas=canvas
    this.c=canvas.getContext('2d')!
  }
  magnify(factor:number){this.targetZoom=clamp(this.targetZoom*factor,1,5)}
  pan(x:number,y:number){this.dx+=x;this.dy+=y}
  reset(){this.targetZoom=1;this.dx=this.dy=0}
  private prepare(frame:Frame) {
    const {flow:f,layer,time,scale}=frame
    const key=[layer,time,scale].join('/')
    if(this.flow===f&&key===this.cacheKey)return
    if(this.flow!==f||this.flow&&Math.abs(time-this.last)>.6) this.particles=[]
    this.flow=f;this.cacheKey=key;this.last=time
    const field=this.field=sampler(f,time,scale)
    if(!scale||layer==='off'||layer==='vector')return
    const w=this.raster.width=f.x.length,h=this.raster.height=f.y.length
    const rc=this.raster.getContext('2d')!,im=rc.createImageData(w,h)
    for(let j=0;j<h;j++)for(let i=0;i<w;i++){
      const val=layer==='curl'?field.omega[j][i]/.72:Math.hypot(field.u[j][i],field.v[j][i])/1.25
      const rgb=(layer==='speed'?speed:val<0?blue:red)[Math.round(clamp(Math.abs(val))*256)]
      const k=((h-1-j)*w+i)*4
      im.data[k]=rgb[0];im.data[k+1]=rgb[1];im.data[k+2]=rgb[2];im.data[k+3]=255
    }
    rc.putImageData(im,0,0)
  }
  private advect(c:Ctx,f:Flow,dt:number,X:(x:number)=>number,Y:(y:number)=>number){
    const [xmin,xmax,ymin,ymax]=f.extent,[a,b,r]=f.cylinder, get=this.field!.get
    const outside=(x:number,y:number)=>x<xmin||x>xmax||y<ymin||y>ymax||(x-a)**2+(y-b)**2<r*r
    const spawn=():Particle=>{
      let x=0,y=0
      for(let i=0;i<10;i++){
        x=mix(xmin,xmax,Math.random());y=mix(ymin,ymax,Math.random())
        if(!outside(x,y))break
      }
      const trail:XY[]=[]
      let rx=x,ry=y
      for(let i=0;i<18&&!outside(rx,ry);i++){
        trail.unshift([rx,ry]);const [u,v]=get(rx,ry);rx-=u*.17;ry-=v*.17
      }
      return {x,y,life:.4+Math.random()*10,trail}
    }
    for(let i=0;i<450;i++){
      let p=this.particles[i]
      if(!p||outside(p.x,p.y)||p.life<0)p=this.particles[i]=spawn()
      const [u,v]=get(p.x,p.y)
      p.x+=u*dt*3;p.y+=v*dt*3;p.life-=dt
      const last=p.trail.at(-1)
      if(!last||Math.hypot(p.x-last[0],p.y-last[1])>.085){
        p.trail.push([p.x,p.y]);if(p.trail.length>20)p.trail.shift()
      }
      c.lineWidth=i%4===0?1.35:.88
      const opacity=(.28+.46*((i*37)%101)/100)*clamp(p.life*2)
      for(let part=0;part<4;part++){
        const start=Math.floor(p.trail.length*part/4),end=Math.floor(p.trail.length*(part+1)/4)
        c.strokeStyle='rgba(161,226,255,'+(opacity*(part+1)/4)+')';c.beginPath()
        for(let j=start;j<=end;j++){
          const [x,y]=p.trail[j]??[p.x,p.y]
          c.lineTo(X(x),Y(y))
        }
        c.stroke()
      }
    }
  }
  draw(frame:Frame,dt:number){
    this.prepare(frame)
    const c=this.c,canvas=this.canvas, f=frame.flow,field=this.field!
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1
    if(!w||!h) return
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)
    }
    c.setTransform(dpr,0,0,dpr,0,0)
    const [xmin,xmax,ymin,ymax]=f.extent
    this.zoom=mix(this.zoom,this.targetZoom,.2)
    if(Math.abs(this.zoom-this.targetZoom)<.001)this.zoom=this.targetZoom
    const compact=w<550,pad=compact?12:24
    const m=this.metres=Math.min((w-2*pad)/(xmax-xmin),(h-pad)/(ymax-ymin))*this.zoom
    const mx=w*(this.zoom-1)*.5,my=h*(this.zoom-1)*.5
    this.dx=clamp(this.dx,-mx,mx);this.dy=clamp(this.dy,-my,my)
    this.center=[w/2+this.dx-(xmin+xmax)*m/2,(h-pad*.42)/2+this.dy+(ymin+ymax)*m/2]
    const X=(x:number)=>this.center[0]+x*m,Y=(y:number)=>this.center[1]-y*m
    c.fillStyle='#071526';c.fillRect(0,0,w,h)
    if(frame.scale&&(frame.layer==='curl'||frame.layer==='speed')){
      c.imageSmoothingEnabled=true;c.imageSmoothingQuality='high'
      c.drawImage(this.raster,X(f.x[0]-.5/field.sx),Y(f.y.at(-1)!+.5/field.sy),m*f.x.length/field.sx,m*f.y.length/field.sy)
    }
    c.save()
    c.font=(compact?9:11)+'px ui-monospace,Menlo,monospace';c.textBaseline='middle'
    const grid=m>25?2:5
    for(let axis=0;axis<2;axis++){
      const lo=axis?ymin:xmin,hi=axis?ymax:xmax
      for(let n=Math.ceil(lo/grid);n<=hi/grid;n++){
        const p=n*grid,a=axis?Y(p):X(p)
        if(a<(axis?16:26)||a>(axis?h-25:w-25))continue
        c.lineWidth=1;c.strokeStyle=p===0?'#7ba8ca50':'#6798ba25'
        if(axis)line(c,0,a,w,a);else line(c,a,0,a,h-22)
        c.fillStyle='#87a3bc';c.textAlign=axis?'right':'center'
        c.fillText(String(p),axis?(compact?19:27):a,axis?a:h-14)
      }
    }
    c.fillStyle='#9fb6cd';c.fillText('Y (m)',compact?19:27,13);c.textAlign='right';c.fillText('X (m)',w-10,h-14)
    c.restore()
    c.save();c.beginPath();c.rect(Math.max(30,X(xmin)),Math.max(1,Y(ymax)),Math.min(w-32,m*(xmax-xmin)),Math.min(h-26,m*(ymax-ymin)));c.clip()
    if(frame.scale&&frame.particles)this.advect(c,f,dt,X,Y)
    if(frame.scale&&frame.layer==='vector'){
      for(let i=46;i<w;i+=32)for(let j=24;j<h;j+=29){
        const [u,v]=field.get((i-X(0))/m,(Y(0)-j)/m)
        arrow(c,i,j,u*23,v*23,'#5de5f1ba')
      }
    }
    c.restore()
    const tracks=frame.tracks,anchor=frame.focus??tracks[0]
    for(const [cx,cy,r] of anchor?.obstacles??[f.cylinder]){
      // Metallic shell, exclusion ring and centre mark.
      c.save();c.translate(X(cx),Y(cy))
      const R=m*r
      c.strokeStyle='#ffb962b0';c.lineWidth=1.3;c.setLineDash([5,5]);circle(c,0,0,R+(anchor?.safety_radius??.56)*m);c.setLineDash([])
      const rim=c.createLinearGradient(-R,-R,R,R)
      ;['#677e94','#def2ff','#344961','#87a5bd','#213b57'].forEach((col,i)=>rim.addColorStop(i/4,col))
      circle(c,0,0,R,rim)
      const body=c.createRadialGradient(-R*.35,-R*.5,0,0,0,R)
      body.addColorStop(0,'#31465b');body.addColorStop(1,'#101e30')
      circle(c,0,0,Math.max(0,R-2),body)
      c.save();c.clip();c.strokeStyle='#b0d7f219';c.lineWidth=1
      for(let i=-2*R;i<R*2;i+=7) line(c,i-R,R,i+R,-R)
      c.restore()
      c.strokeStyle='#809bb2a0';circle(c,0,0,R*.91);line(c,-5,0,5,0);line(c,0,-5,0,5)
      if(R>33){label(c,'圆柱障碍物',0,R+21,'#c5d5e6');label(c,'R = '+num(r,1)+' m',0,R+38,'#93aac0')}
      c.restore()
    }
    if(anchor){
      const i=atStep(anchor.trajectory,frame.step)
      const endpoints=sonarEndpoints(anchor,i)
      if(endpoints.length){
        const [x,y]=anchor.trajectory.eta[i]
        c.save();c.shadowBlur=7;c.shadowColor='#22d3ee'
        endpoints.forEach((p,j)=>{
          c.strokeStyle=p.hit?'#63fff3e6':j<12?'#44edff63':'#b8acff96'
          c.lineWidth=p.hit?1.7:1
          line(c,X(x),Y(y),X(p.x),Y(p.y))
          if(p.hit)circle(c,X(p.x),Y(p.y),2.7,'#d6fffa')
        })
        c.restore()
      }
    }
    if(anchor){
      const a=anchor.initial?.eta??anchor.trajectory.eta[0],g=anchor.initial?.goal??anchor.trajectory.goal[0]
      c.save()
      for(const isGoal of [true,false]){
        const [x,y]=isGoal?g:a,px=X(x),py=Y(y),color=isGoal?'#4af1bb':'#a4eaff'
        c.strokeStyle=color;c.lineWidth=1.5
        if(isGoal){
          const radius=m*(anchor.tol??1)
          c.setLineDash([4,3]);circle(c,px,py,radius,'#34d39919');circle(c,px,py,radius);c.setLineDash([])
        }
        circle(c,px,py,7,'#092c39');circle(c,px,py,7);circle(c,px,py,3.1,color)
        label(c,isGoal?'目标点':'起点',px+(isGoal?m:7)+9,py,color,'left')
      }
      c.restore()
    }
    for(const p of tracks){
      const t=p.trajectory,i=atStep(t,frame.step),start=p.initial?.eta??t.eta[0]
      c.save();c.lineJoin='round';c.lineCap='round'
      c.beginPath();c.moveTo(X(start[0]),Y(start[1]))
      for(const e of t.eta)c.lineTo(X(e[0]),Y(e[1]))
      c.lineWidth=1.45;c.setLineDash([4,5]);c.strokeStyle=p.color+'75';c.stroke();c.setLineDash([])
      if(frame.paint==='policy'){
        c.beginPath();c.moveTo(X(start[0]),Y(start[1]))
        for(let j=0;j<=i;j++) c.lineTo(X(t.eta[j][0]),Y(t.eta[j][1]))
        c.strokeStyle=p.color;c.shadowColor=p.color;c.shadowBlur=7;c.lineWidth=2.6;c.stroke()
      }else{
        c.lineWidth=3
        for(let j=0;j<=i;j++){
          const a=t.eta[j-1]??start,b=t.eta[j]
          c.strokeStyle=pathColor(frame.paint,p,j);line(c,X(a[0]),Y(a[1]),X(b[0]),Y(b[1]))
        }
      }
      c.restore()
    }
    for(const p of [...tracks].reverse()){
      const t=p.trajectory,i=atStep(t,frame.step),e=t.eta[i]??p.initial?.eta??t.eta[0]
      const [dr,ds,rpm]=t.u_actual[i]??[0,0,0],[u,v]=t.current_ned[i]??[0,0]
      const x=X(e[0]),y=Y(e[1])
      c.save();c.lineWidth=1.65;arrow(c,x,y,u*m*3,v*m*3,'#5cefff',4)
      vessel(c,x,y,e[5],rpm,dr,ds,p.color,clamp(m/14,.65,1.55))
      const right=p.id!=='ppo'
      if(!compact&&frame.step>0)label(c,p.short,x+(right?19:-19),y-16,p.color,right?'left':'right')
      c.restore()
    }
    const shade=c.createLinearGradient(0,0,0,h)
    shade.addColorStop(0,'#02112433');shade.addColorStop(.2,'#03102300');shade.addColorStop(.82,'#03102300');shade.addColorStop(1,'#030b1930')
    c.fillStyle=shade;c.fillRect(0,0,w,h)
    if(this.point){
      const [px,py]=this.point,x=(px-X(0))/this.metres,y=(Y(0)-py)/this.metres
      if(x>=xmin&&x<=xmax&&y>=ymin&&y<=ymax){
        const [u,v,omega]=field.get(x,y)
        c.save();c.strokeStyle='#a7eaff66';c.setLineDash([3,4]);line(c,px,0,px,h);line(c,0,py,w,py)
        const tx=clamp(px+13,5,w-185),ty=clamp(py-68,5,h-68)
        c.fillStyle='#051120ee';c.beginPath();c.roundRect(tx,ty,180,59,6);c.fill()
        label(c,'x '+num(x)+'   y '+num(y)+' m',tx+10,ty+12,'#dbeafe','left')
        label(c,'u '+num(u)+'   v '+num(v)+' m/s',tx+10,ty+29,'#67e8f9','left')
        label(c,'ωz  '+num(omega,3)+' s⁻¹',tx+10,ty+46,'#efc9ff','left');c.restore()
      }
    }
  }
}
