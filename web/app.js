import {terrain,validate} from './surface.mjs?v=23';

const $=id=>document.getElementById(id);
const pct=v=>(100*v).toFixed(1)+'%';
const paths={
  book:'M12 6Q8 3 2 5V20Q8 18 12 21Q16 18 22 20V5Q16 3 12 6V21',
  database:'M3 6a9 3 0 1 0 18 0a9 3 0 1 0 -18 0M3 6v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0',
  reset:'M4 10a8 8 0 1 1 1 7M4 4v6h6',
  move:'M2 12h20m-3-3 3 3-3 3M5 9l-3 3 3 3M12 2v20m-3-3 3 3 3-3M9 5l3-3 3 3',
  route:'M2 18l6-7 6 3 7-9m-6 0h6v6',close:'M5 5l14 14M5 19 19 5',
  rewind:'M5 4v16M19 5L9 12l10 7Z',play:'M7 4l12 8-12 8Z',pause:'M6 5h4v14H6ZM14 5h4v14h-4Z'
};
function icon(name){
  const fill=['play','pause','rewind'].includes(name)?'currentColor':'none';
  return '<svg viewBox="0 0 24 24" fill="'+fill+'" aria-hidden="true" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>';
}
document.querySelectorAll('[data-icon]').forEach(i=>i.innerHTML=icon(i.dataset.icon));
$('method').onclick=()=>$('notes').showModal();

function switcher(id,change){
  const options=[...$(id).children];
  options.forEach((button,i)=>button.onclick=()=>{
    options.forEach(b=>b.setAttribute('aria-pressed',b===button));
    change(i);
  });
}

function network(){
  let links='',nodes='';
  const layers=[13,8,3].map((count,i)=>Array.from({length:count},(_,k)=>[49+i*135,76+(k-(count-1)/2)*[10,15,30][i]]));
  layers.forEach((points,i)=>{
    for(const [x,y] of points){
      for(const [u,v] of layers[i+1]||[])links+='<path d="M'+x+' '+y+'L'+u+' '+v+'"/>';
      nodes+='<circle cx="'+x+'" cy="'+y+'" r="'+[3.7,5.1,7][i]+'" fill="'+['#7ebbcf','#1c5575','#10a995'][i]+'" stroke="white"/>';
    }
    nodes+='<text x="'+points[0][0]+'" y="160">'+['13 inputs','8 hidden','3 outputs'][i]+'</text>';
  });
  $('nodes').setAttribute('viewBox','0 0 368 178');
  $('nodes').innerHTML='<g stroke="#286a92" stroke-opacity=".24" stroke-width=".9">'+links+'</g><g font-size="13" font-weight="500" text-anchor="middle" fill="#545067">'+nodes+'</g>';
}

function chart(history,epoch,accuracy){
  const host=$('curve'),w=host.clientWidth,h=host.clientHeight;
  if(!w||!h)return;
  const x=i=>40+(w-55)*i/100;
  const y=v=>12+(h-36)*(accuracy?1-v:Math.log10(1.6/v)/Math.log10(400));
  const ticks=accuracy?[0,.25,.5,.75,1]:[1,.1,.01];
  let svg='<svg width="100%" height="100%" font-size="11" fill="#736f82">';
  for(const t of ticks)svg+='<path d="M40 '+y(t)+'H'+x(100)+'" stroke="#e4e2ec"/><text text-anchor="end" x="32" y="'+(y(t)+4)+'">'+(accuracy?t*100+'%':t)+'</text>';
  for(let i=0;i<=100;i+=20)svg+='<text x="'+x(i)+'" y="'+(h-4)+'" text-anchor="middle">'+i+'</text>';
  svg+='<path d="M'+x(epoch)+' 6V'+(h-24)+'" stroke="#817c94" stroke-dasharray="3 3"/>';
  const keys=accuracy?['accuracy','valAccuracy']:['loss','valLoss'];
  keys.forEach((key,index)=>{
    const color=index?'#00786a':'#164b73';
    const path=history.map((r,i)=>x(i)+','+y(r[key])).join(' ');
    svg+='<polyline points="'+path+'" fill="none" stroke="'+color+'" stroke-width="2.3" stroke-linejoin="round" '+(index?'stroke-dasharray="5 3"':'')+'/>';
    svg+='<circle cx="'+x(epoch)+'" cy="'+y(history[epoch][key])+'" r="4.5" fill="'+color+'" stroke="white" stroke-width="1.6"/>';
  });
  host.innerHTML=svg+'</svg>';
}

function report(data,index){
  const {counts,labels,baseline,runs}=data;
  const {name,test}=runs[index];
  const comparison=[...runs,{name:'Linear baseline',test:baseline}].map(({name,test},i)=>
    '<tr class="'+(i===index?'active':'')+'"><th>'+name+'</th><td>'+pct(test.accuracy)+'</td><td>'+test.loss.toFixed(4)+'</td></tr>').join('');
  const matrix=test.matrix.map((row,i)=>'<tr><th>'+labels[i]+'</th>'+row.map((n,j)=>
    '<td class="'+(i===j?'hit':n?'miss':'')+'">'+n+'</td>').join('')+'</tr>').join('');
  const errors=test.errors.map(e=>'<p>Row '+e.row+' belongs to '+labels[e.actual]+'. The model chose '+labels[e.predicted]+' with <b>'+pct(e.confidence)+' confidence</b>.</p>').join('');
  $('report').innerHTML='<article><h2>Held-out performance</h2><p>Final weights after 100 updates, evaluated on '+counts.test+' unseen samples. Lower loss is better.</p>'+
    '<table><thead><tr><th>Model</th><th>Accuracy</th><th>Test loss</th></tr></thead><tbody>'+comparison+'</tbody></table>'+
    '<h3>Why the test losses differ</h3><p>Both networks missed the same wine. Momentum reduced training loss faster but gave the correct class less probability on that example. That raised its average test loss.</p>'+
    '<p>One sample changes accuracy by '+(100/counts.test).toFixed(2)+' percentage points. This small split cannot establish a general winner.</p></article>'+
    '<article><h2>'+name+'</h2><p>Actual classes by row, predictions by column.</p>'+
    '<table class="matrix"><thead><tr><th>Actual</th>'+labels.map(l=>'<th>'+l+'</th>').join('')+'</tr></thead><tbody>'+matrix+'</tbody></table><h3>'+
    (counts.test-test.errors.length)+' of '+counts.test+' correct</h3>'+errors+'</article>';
}

function start(data){
  const {runs,counts}=data;
  $('status').hidden=true;document.querySelector('main').hidden=false;
  const mesh=terrain($('terrain'),data.grid);
  $('low').textContent=mesh.lo.toFixed(3);$('high').textContent=mesh.hi.toFixed(2);
  $('lr').textContent=data.rate;
  $('sample').textContent='We fit the scaler on '+counts.train+' training samples and apply it unchanged to '+counts.validation+' validation and '+counts.test+' test samples. Both networks start with identical weights.';
  network();
  let optimizer=1,epoch=Number($('epoch').value),accuracy=false,evaluation=false,timer;
  function show(){
    if(evaluation){report(data,optimizer);return}
    const {history}=runs[optimizer], point=history[epoch];
    $('step').textContent=epoch;
    $('epoch').value=epoch;
    $('epoch').style.setProperty('--pct',epoch+'%');
    $('fit').textContent=accuracy?pct(point.accuracy):point.loss.toFixed(4);
    $('val').textContent=accuracy?pct(point.valAccuracy):point.valLoss.toFixed(4);
    $('coefficient').innerHTML='Momentum <b>'+(optimizer?data.momentum:0)+'</b>';
    $('summary').textContent=accuracy?'Accuracy by epoch. Dashed line shows validation.':'Cross-entropy by epoch on a log scale. Lower is better.';
    mesh.show(history,epoch);
    chart(history,epoch,accuracy);
  }
  function play(active){
    clearInterval(timer);timer=null;
    $('play').firstElementChild.innerHTML=icon(active?'pause':'play');
    $('play').setAttribute('aria-label',active?'Pause training':'Play training');
    if(!active)return;
    if(epoch===100){epoch=0;show()}
    timer=setInterval(()=>{
      epoch++;show();
      if(epoch===100)play(false);
    },135/Number($('rate').value));
  }
  function seek(i){
    play(false);epoch=Math.min(100,Math.max(0,i));show();
  }
  $('play').onclick=()=>play(!timer);
  $('rewind').onclick=()=>seek(0);
  $('epoch').oninput=e=>seek(Number(e.target.value));
  $('rate').onchange=()=>{if(timer)play(true)};
  $('curve').onclick=e=>seek(Math.round(100*(e.clientX-$('curve').getBoundingClientRect().left-40)/($('curve').clientWidth-55)));
  switcher('optimizer',i=>{play(false);optimizer=i;show()});
  switcher('metric',i=>{accuracy=Boolean(i);show()});
  switcher('mode',i=>{mesh.view(Boolean(i));$('hint').hidden=Boolean(i);$('reset').hidden=Boolean(i)});
  $('reset').onclick=mesh.reset;
  $('method').onclick=()=>{play(false);$('notes').showModal()};
  new ResizeObserver(show).observe($('curve'));
  function page(test){
    play(false);evaluation=test;
    $('lab').hidden=test;$('report').hidden=!test;
    $(test?'training':'evaluation').removeAttribute('aria-current');
    $(test?'evaluation':'training').setAttribute('aria-current','page');
    $('title').textContent=test?'Model evaluation':'Loss landscape';
    $('next').textContent=test?'Back to training':'View evaluation';
    $('summary').textContent='Fixed test set at epoch 100.';
    show();
    window.scrollTo(0,0);
  }
  $('training').onclick=()=>page(false);
  $('evaluation').onclick=()=>page(true);
  $('next').onclick=()=>page(!evaluation);
  show();
}

try{
  const response=await fetch('run.json');
  if(!response.ok)throw new Error('Experiment unavailable');
  const data=await response.json();
  validate(data);
  start(data);
}catch(error){
  document.querySelector('main').hidden=true;
  $('status').hidden=false;
  $('status').textContent='Could not load the experiment. Run python3 train.py in the project directory and reload this page.';
  console.error(error);
}
