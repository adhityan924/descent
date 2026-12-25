const clamp = (x, min, max) => Math.min(max, Math.max(min,x));
const colors = [[17,41,71],[28,74,112],[50,127,152],[141,187,177],[252,206,135],[233,131,66],[177,62,28]];

export function validate(data) {
  const {runs,grid,labels,counts}=data;
  const score=p=>Number.isFinite(p.loss)&&p.loss>0&&Number.isFinite(p.accuracy)&&p.accuracy>=0&&p.accuracy<=1;
  const unit=v=>Number.isFinite(v)&&v>=0&&v<=1;
  const epoch=p=>score(p)&&unit(p.x)&&unit(p.y)&&unit(p.valAccuracy)&&Number.isFinite(p.valLoss)&&p.valLoss>0;
  function validRun({history,test}){
    const {matrix,errors}=test;
    const expected=[[12,0,0],[0,14,0],[0,0,10]];
    const seen=new Set();
    for(const {row,actual,predicted,confidence} of errors){
      if(!Number.isInteger(row)||row<1||row>178||seen.has(row)||!unit(confidence)||
         actual===predicted||![actual,predicted].every(i=>Number.isInteger(i)&&i>=0&&i<3))return false;
      seen.add(row);
      if(--expected[actual][actual]<0)return false;
      expected[actual][predicted]++;
    }
    return history.length===101&&history.every(epoch)&&score(test)&&
      test.accuracy===(counts.test-errors.length)/counts.test&&matrix.length===3&&
      matrix.every((row,i)=>row.length===3&&row.every((n,j)=>n===expected[i][j]));
  }
  if(grid.length!==41||grid.some(row=>row.length!==41||!row.every(v=>Number.isFinite(v)&&v>=0))
    ||Math.max(...grid.flat())===Math.min(...grid.flat())||!score(data.baseline)
    ||labels.length!==3||labels.some((l,i)=>l!=='Cultivar '+(i+1))
    ||runs.length!==2||runs[0].name!=='Gradient descent'||runs[1].name!=='Momentum'
    ||counts.train!==106||counts.validation!==36||counts.test!==36
    ||!runs.every(validRun)||!Number.isFinite(data.rate)||data.rate<=0||!unit(data.momentum)){
    throw new Error('Invalid experiment');
  }
}

export function shade(t) {
  const k=clamp(t,0,1)*(colors.length-1), i=Math.min(Math.floor(k),colors.length-2);
  return 'rgb('+colors[i].map((v,j)=>Math.round(v+(colors[i+1][j]-v)*(k-i))).join(',')+')';
}

export function heightAt(grid,x,y) {
  const n=grid.length-1, u=clamp(x,0,1)*n, v=clamp(y,0,1)*n;
  const i=Math.min(Math.floor(u),n-1), j=Math.min(Math.floor(v),n-1);
  const row=k=>grid[k][i]*(i+1-u)+grid[k][i+1]*(u-i);
  return row(j)*(j+1-v)+row(j+1)*(v-j);
}

export function camera(angle,tilt,flat) {
  if(flat) return (x,y)=>[x,y,y];
  const c=Math.cos(angle), s=Math.sin(angle);
  return (x,y,z)=>[x*c-y*s,(x*s+y*c)*Math.sin(tilt)-z*.82*Math.cos(tilt),x*s+y*c];
}

export function terrain(canvas,grid) {
  const ctx=canvas.getContext('2d'), cache=document.createElement('canvas');
  const base=cache.getContext('2d');
  const n=grid.length-1, lo=Math.min(...grid.flat()), hi=Math.max(...grid.flat());
  const height=v=>Math.sqrt((v-lo)/(hi-lo));
  let angle=.44, tilt=.69, flat=false, width, heightPx, point, drag;
  let history=[], epoch=0, overhead=0, tween;
  const paint=Array.from({length:n},(_,j)=>Array.from({length:n},(_,i)=>
    shade(height(heightAt(grid,(i+.5)/n,(j+.5)/n)))));
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  function line(c,points,color,weight,fill) {
    c.beginPath();
    for(const [x,y] of points)c.lineTo(x,y);
    if(fill){c.closePath();c.fillStyle=fill;c.fill()}
    c.strokeStyle=color;c.lineWidth=weight;c.stroke();
  }
  function draw() {
    if(!point||!history.length||!width||!heightPx)return;
    ctx.clearRect(0,0,width,heightPx);
    ctx.drawImage(cache,0,0,width,heightPx);
    const track=history.slice(0,epoch+1).map(({x,y})=>point(x,y,height(heightAt(grid,x,y))));
    ctx.lineJoin=ctx.lineCap='round';
    line(ctx,track,'rgba(20,10,62,.58)',5);
    line(ctx,track,'white',2.7);
    function dot([x,y],r,color) {
      ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
      ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke();
    }
    for(let i=1;i<Math.min(20,epoch);i+=2)dot(track[i],1.6,'white');
    const start=track[0], end=track[epoch];
    function label([x,y],name,top) {
      ctx.font='600 12px Geist, sans-serif';
      const w=ctx.measureText(name).width+18;
      const left=clamp(x-w/2,4,width-w-4);
      const upper=top&&y>43||y>heightPx-45;
      const y0=upper?y-43:y+17;
      line(ctx,[[x,y],[x,upper?y0+27:y0]],'#272138',1.4);
      ctx.beginPath();ctx.roundRect(left,y0,w,26,7);ctx.fillStyle='#211d30';ctx.fill();
      ctx.fillStyle='white';ctx.fillText(name,left+9,y0+17);
    }
    if(Math.abs(end[0]-start[0])>77||Math.abs(end[1]-start[1])>76)label(start,'Start',true);
    dot(start,4,'#211d30');
    label(end,'Epoch '+epoch,false);
    ctx.shadowColor='#271779';ctx.shadowBlur=8;
    dot(end,7,'#caff66');ctx.shadowBlur=0;
  }
  function render(){
    width=canvas.clientWidth;heightPx=canvas.clientHeight;
    if(!width||!heightPx)return;
    const ratio=Math.min(2,window.devicePixelRatio||1);
    if(canvas.width!==Math.round(width*ratio))canvas.width=cache.width=Math.round(width*ratio);
    if(canvas.height!==Math.round(heightPx*ratio))canvas.height=cache.height=Math.round(heightPx*ratio);
    base.clearRect(0,0,width,heightPx);
    for(const c of [base,ctx]){c.setTransform(ratio,0,0,ratio,0,0);c.lineJoin='round'}
    const project=camera(Math.atan2(Math.sin(angle),Math.cos(angle))*(1-overhead),
                         tilt+(Math.PI/2-tilt)*overhead,overhead===1);
    const vertices=grid.flatMap((row,j)=>row.map((v,i)=>project(i/n,j/n,height(v))));
    const xs=vertices.map(p=>p[0]), ys=vertices.map(p=>p[1]);
    const left=Math.min(...xs), top=Math.min(...ys);
    const dx=Math.max(...xs)-left, dy=Math.max(...ys)-top;
    const topScale=Math.min((width-40)/dx,(heightPx-52)/dy);
    const sy=(1-overhead)*(heightPx-52)/dy+overhead*topScale;
    const sx=(1-overhead)*Math.min(width*.90,heightPx*1.78)/dx+overhead*topScale;
    point=(x,y,z)=>{
      const [u,v,d]=project(x,y,z);
      return [width/2+(u-left-dx/2)*sx,heightPx/2+(v-top-dy/2)*sy,d];
    };
    const cells=[];
    const mesh=grid.map((row,j)=>row.map((v,i)=>point(i/n,j/n,height(v))));
    for(let j=0;j<n;j++) for(let i=0;i<n;i++){
      const pts=[mesh[j][i],mesh[j][i+1],mesh[j+1][i+1],mesh[j+1][i]];
      cells.push({pts,z:pts[0][2]+pts[2][2],color:paint[j][i]});
    }
    for(const {pts,color} of cells.sort((a,b)=>a.z-b.z)){
      line(base,pts,color,1.1,color);
      line(base,[...pts,pts[0]],'rgba(255,255,255,.28)',.72);
    }
    draw();
  }
  function rotate(dx,dy){
    cancelAnimationFrame(tween);overhead=0;
    angle+=dx;tilt=clamp(tilt+dy,.22,1.25);render();
  }
  canvas.onpointerdown=e=>{
    if(flat)return;
    canvas.setPointerCapture(e.pointerId);drag=e;
  };
  canvas.onpointermove=e=>{
    if(drag?.pointerId!==e.pointerId)return;
    rotate((e.clientX-drag.clientX)*.009,(e.clientY-drag.clientY)*.007);drag=e;
  };
  canvas.onlostpointercapture=()=>drag=null;
  canvas.onkeydown=e=>{
    if(flat||!e.key.startsWith('Arrow'))return;
    e.preventDefault();
    rotate(({ArrowRight:.13,ArrowLeft:-.13})[e.key]||0,({ArrowDown:.1,ArrowUp:-.1})[e.key]||0);
  };
  new ResizeObserver(render).observe(canvas);
  return {
    lo,hi,
    show(path,step){history=path;epoch=step;draw()},
    view(topDown){
      cancelAnimationFrame(tween);
      flat=topDown;
      canvas.classList.toggle('flat',flat);
      const start=performance.now(), from=overhead, to=Number(flat);
      function move(now){
        const p=reduced.matches?1:clamp((now-start)/540,0,1);
        overhead=from+(to-from)*p*p*(3-2*p);
        render();
        if(p<1)tween=requestAnimationFrame(move);
      }
      if(from!==to)tween=requestAnimationFrame(move);
    },
    reset(){angle=.44;tilt=.69;rotate(0,0)}
  };
}
