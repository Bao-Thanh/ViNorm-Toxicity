'use strict';
const $ = id => document.getElementById(id);
const methods = {E0:'Văn bản gốc', E1:'Từ điển', E2:'BARTpho', E3:'Transformer', E4:'Quy tắc ngữ cảnh', E5:'Từ điển + ngữ cảnh'};
const examples = ['Shop tư vấn nhiệt tình, mình ko có gì để chê.', 'Sp xịn zậy mà h mới biết á :D', 'Mày nói chuyện nguuu quá, im đi!'];
const historyList = [];
let current, selected, batch=false, pending=false, statusData;
const percent = p => (p*100).toLocaleString('vi-VN',{maximumFractionDigits:2})+'%';
const time = ms => ms<1000 ? ms.toLocaleString('vi-VN')+' ms' : (ms/1000).toLocaleString('vi-VN',{maximumFractionDigits:2})+' s';
const label = value => value===1?'Độc hại':value===0?'Sạch':'Chưa phân loại';
function add(parent,tag,text,cls=''){
  const el=document.createElement(tag);
  el.className=cls;
  el.textContent=text;
  parent.append(el);
  return el;
}
function message(id,text){
  $(id).textContent=text;
  $(id).hidden=!text;
}
async function api(path,options){
  const res=await fetch('/api/'+path,options);
  const data=await res.json();
  if(!res.ok) throw Error(data.error||'Không thể kết nối với máy chủ.');
  return data;
}
function dialog(title){
  $('modalTitle').textContent=title;
  $('modalBody').replaceChildren();
  if(!$('modal').open) $('modal').showModal();
  return $('modalBody');
}
$('close').onclick=()=>$('modal').close();
function modelInfo(){
  const box=dialog('Trạng thái mô hình');
  if(!statusData){add(box,'p','Chưa kết nối được máy chủ.');return}
  for(const [id,issue] of Object.entries(statusData.issues)){
    const line=add(box,'div',id+' · '+(methods[id]||'Phân loại'));
    add(line,'p',issue||(['E0','E4'].includes(id)?'Không cần checkpoint':'Đã tìm thấy tệp checkpoint'));
  }
  add(box,'p','Đây là kiểm tra tệp. Mô hình được nạp khi phân tích lần đầu. Sau khi train lại, hãy khởi động lại ứng dụng.');
  add(box,'button','Kiểm tra lại','link').onclick=async()=>{await init();modelInfo()};
}
$('status').onclick=modelInfo;
function updateRun(){
  const ready=batch ? !!$('file').files?.length : !!$('text').value.trim();
  $('run').disabled=pending||!statusData||!ready;
}
function supported(s,id){
  return Object.hasOwn(s.issues,id)&&(!s.methods||s.methods.includes(id));
}
async function init(){
  try{
    const s=await api('status');
    const missing=Object.keys(methods).filter(id=>!supported(s,id));
    if(missing.includes('E0'))throw Error('Máy chủ thiếu E0. Hãy khởi động lại app.py.');
    statusData=s;
    const issues=Object.values(s.issues).filter(Boolean).length;
    $('statusLabel').textContent=issues?'Thiếu '+issues+' mô hình':'Đủ checkpoint';
    $('status').classList.toggle('partial',!!issues);
    $('choices').replaceChildren();
    for(const [id,name] of Object.entries(methods)){
      const row=add($('choices'),'label','','choice');
      const input=add(row,'input','');
      input.type='checkbox';
      input.value=id;
      input.checked=supported(s,id)&&!s.issues[id];
      input.disabled=!input.checked||id==='E0';
      add(row,'span',id,'code '+id);
      add(row,'span',name+(id==='E5'&&s.e5_version?' · v'+s.e5_version:''));
      add(row,'small',!supported(s,id)?'Cần khởi động lại':s.issues[id]?(id==='E5'?'Chạy train_e5.py':'Chưa có tệp'):id==='E0'?'Đối chứng':'');
    }
    const restart=missing.length?'Máy chủ chưa hỗ trợ '+missing.join(', ')+'. Dừng app.py cũ bằng Ctrl+C, chạy lại và mở đúng URL in trong terminal.':'';
    if(restart)$('statusLabel').textContent='Cần khởi động lại';
    message('warning',[restart,s.issues.PhoBERT?'Chưa có PhoBERT hoàn chỉnh. Bạn vẫn có thể xem văn bản chuẩn hóa. Hãy train Phase 2 để phân loại.':''].filter(Boolean).join(' '));
  }catch(e){
    statusData=null;
    $('statusLabel').textContent='Mất kết nối';
    message('warning',e.message);
  }finally{updateRun()}
}
$('all').onclick=()=>document.querySelectorAll('#choices input:enabled').forEach(i=>i.checked=true);
function toggle(value){
  batch=value;updateRun();
  $('single').setAttribute('aria-pressed',String(!batch));
  $('batch').setAttribute('aria-pressed',String(batch));
  $('singlePanel').hidden=batch;
  $('batchPanel').hidden=!batch;
}
$('batch').onclick=()=>toggle(true);
$('single').onclick=()=>toggle(false);
$('text').oninput=()=>{updateRun();$('length').textContent=$('text').value.length+' / 1.000'};
function setText(text){
  $('text').value=text;
  $('text').oninput();
  $('text').focus();
}
$('clear').onclick=()=>setText('');
document.querySelectorAll('.samples button').forEach((button,i)=>button.onclick=()=>setText(examples[i]));
$('file').onchange=()=>{updateRun();$('filename').textContent=$('file').files[0]?.name||'Chọn tệp CSV'};

function download(name,rows){
  function cell(value){
    let t=String(value??'');
    if(typeof value==="string"&&/^[\s\uFEFF]*[=+@-]/.test(t)) t="'"+t;
    return '"'+t.replaceAll('"','""')+'"';
  }
  const csv=rows.map(r=>r.map(cell).join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');
  a.href=url;a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),10000);
}
$('sample').onclick=()=>download('vinorm-mau.csv',[['content','label'],...examples.map(v=>[v,''])]);
$('export').onclick=()=>{
  const rows=[['id','original','method','normalized','probability','threshold','prediction','decision','method_batch_ms','total_ms','error','label','classifier_setup_ms','method_setup_ms']];
  for(const row of current.items){
    for(const m of current.methods){
      const o=row.outputs[m];
      rows.push([row.id,row.original,m,o?.text,o?.probability,current.threshold,label(o?.prediction),row.decision,
        current.ms[m],current.total_ms,current.errors[m]||current.errors.PhoBERT,row.truth,current.setup_ms?.PhoBERT,current.setup_ms?.[m]]);
    }
  }
  download('vinorm-'+Date.now()+'.csv',rows);
};
function different(row){
  const base=row.outputs.E0?.prediction;
  return base!=null&&Object.values(row.outputs).some(o=>o.prediction!=null&&o.prediction!==base);
}
function filtered(){
  const term=$('search').value.trim().toLowerCase(), f=$('filter').value;
  return current.items.filter(row=>{
    const out=Object.values(row.outputs);
    const base=row.outputs.E0?.prediction;
    const direction=different(row) && (base===0?'up':'down');
    const quality=different(row)&&row.truth!=null&&(base===row.truth?'broken':'fixed');
    const matches=f===direction||f===quality||f==='all'||(f==='todo'&&!row.decision)||(f==='diff'&&different(row))||
      (f==='toxic'&&out.some(o=>o.prediction===1))||
      (f==='clean'&&out.length===current.methods.length&&out.every(o=>o.prediction===0))||row.decision===f;
    return matches&&[String(row.id),row.original,...out.map(o=>o.text)].some(t=>t.toLowerCase().includes(term));
  });
}
function render(index=0){
  const hits=filtered();
  index=Math.min(Math.max(0,index),hits.length-1);
  selected=hits[index];
  $('outputs').replaceChildren();
  $('prev').disabled=index<=0;
  $('next').disabled=index>=hits.length-1;
  $('page').textContent=(index+1)+' / '+hits.length+' câu';
  $('review').hidden=!selected;
  if(!selected){$('summary').textContent='Không có bình luận phù hợp.';return}
  const row=selected;
  const scores=Object.values(row.outputs).filter(o=>o.prediction!=null);
  const verdict=!scores.length?'Chỉ hiển thị văn bản':scores.length===1?'Có 1 dự đoán':
    different(row)?'Có dự đoán khác E0':'Các dự đoán cùng nhãn';
  $('summary').textContent=(current.items.length>1?'Dòng '+row.id+' · ':'')+verdict+
    (current.threshold!=null?' · Ngưỡng độc hại '+percent(current.threshold):'');
  for(const [m,o] of Object.entries(row.outputs)){
    const card=add($('outputs'),'article','','output');
    const heading=add(card,'div','','line');
    add(heading,'span',m,'code '+m);
    add(heading,'strong',methods[m]);
    add(heading,'span',time(current.ms[m])+(current.items.length>1?' / lô':''));
    if(o.prediction!=null) add(heading,'span',label(o.prediction),'badge'+(o.prediction?' risk':''));
    if(m!=='E0' && o.text && o.text!==row.original) highlight(card,row.original,o.text);
    else add(card,'p',o.text||'Cảnh báo: bản chuẩn hóa rỗng. Cần kiểm tra thủ công.',o.text?'':'notice');
    if(row.truth!=null && o.prediction!=null)add(card,'small',o.prediction===row.truth?'✓ Đúng':'Sai · Nhãn thật: '+label(row.truth));
    if(o.prediction!=null){
      const line=add(card,'div','','line');
      add(line,'span','P(độc hại)');
      const track=add(line,'div','','track');
      add(track,'i','',o.prediction?'risk':'').style.width=(o.probability*100)+'%';
      add(track,'b','').style.left=(current.threshold*100)+'%';
      add(line,'strong',percent(o.probability),'prob');
      const reference=row.outputs.E0?.probability;
      if(m!=='E0'&&reference!=null){
        const delta=(o.probability-reference)*100;
        const change=delta.toLocaleString('vi-VN',{maximumFractionDigits:2,signDisplay:'exceptZero'});
        const changed=o.text===row.original?'Giữ nguyên văn bản':'Đã chuẩn hóa';
        const flip=o.prediction!==row.outputs.E0.prediction;
        if(flip)card.classList.add('flipped');
        add(card,'div',changed+' · '+change+' điểm % so với E0'+(flip?' · Đổi nhãn':''),flip?'delta flip':'delta');
      }
    }
  }
  document.querySelectorAll('.decisions button').forEach(b=>{
    b.setAttribute('aria-pressed',String(row.decision===b.textContent));
    b.onclick=()=>{
      row.decision=row.decision===b.textContent?'':b.textContent;
      render(index);
    };
  });
  $('prev').onclick=()=>render(index-1);
  $('next').onclick=()=>render(index+1);
}
$('search').oninput=$('filter').onchange=()=>render();
function show(result){
  current=result;
  dashboard(result);
  $('search').value='';$('filter').value='all';
  $('empty').hidden=true;
  $('result').hidden=false;
  $('export').disabled=false;
  $('tools').hidden=result.items.length===1;
  $('elapsed').textContent=result.items.length+' câu · '+time(result.total_ms)+' · '+result.device.toUpperCase();
  message('errors',Object.entries(result.errors).map(([k,v])=>k+' · '+v).join('\n'));
  $('note').textContent='Quyết định chỉ lưu trong phiên này.'+
    (result.max_length?' PhoBERT đọc tối đa '+result.max_length+' token. Xác suất chưa hiệu chỉnh.':'');
  render();
}
$('history').onclick=()=>{
  const box=dialog('Lịch sử phiên');
  add(box,'p','Tối đa 10 lần gần nhất. Tải lại trang sẽ xóa lịch sử và quyết định chưa xuất.');
  historyList.forEach(r=>{
    const entry=add(box,'button',r.items[0].original.slice(0,72));
    add(entry,'p',time(r.total_ms)+' · '+r.when+' · '+r.items.length+' câu · '+r.methods.join(', '));
    entry.onclick=()=>{$('modal').close();$('demoMode').click();show(r);if(r.items.length===1){toggle(false);setText(r.items[0].original)}};
  });
  if(historyList.length)add(box,'button','Xóa phiên này','link').onclick=()=>{
    if(confirm('Xóa toàn bộ lịch sử và quyết định trong phiên này?')) location.reload();
  };
};
async function analyze(){
  updateRun();
  if($('run').disabled)return;
  const methods=Array.from(document.querySelectorAll('#choices input:checked'),el=>el.value);
  pending=true;
  $('run').disabled=$('history').disabled=$('export').disabled=true;
  try{
    const payload={methods};
    if(batch){
      const file=$('file').files[0];
      if(!file)throw Error('Hãy chọn một tệp CSV.');
      if(file.size>1024*1024)throw Error('Tệp vượt 1 MB.');
      payload.csv=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    }else{
      payload.text=$('text').value;
      if(!payload.text.trim()){ $('text').focus();throw Error('Hãy nhập một bình luận.'); }
    }
    $('busy').hidden=false;
    $('empty').hidden=$('result').hidden=true;
    $('elapsed').textContent='';
    const result=await api('analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    result.methods=methods;
    result.when=new Date().toLocaleTimeString('vi-VN');
    historyList.unshift(result);
    historyList.length=Math.min(historyList.length,10);
    $('total').textContent=historyList.length;
    show(result);
    if(!$('demo').hidden&&innerWidth<=850) document.querySelector('.panel').scrollIntoView({behavior:'smooth'});
  }catch(e){
    if(current)show(current);else $('empty').hidden=false;
    add(dialog('Chưa thể phân tích'),'p',e.message);
  }finally{
    $('busy').hidden=true;
    $('history').disabled=pending=false;
    updateRun();
    $('export').disabled=!current;
  }
}
$('run').onclick=analyze;
document.addEventListener('keydown',e=>{
  if(!$('demo').hidden&&e.ctrlKey&&e.key==='Enter'&&!$('modal').open){e.preventDefault();analyze()}
});
init();

// Minimum word edits. Keep original spacing in the normalized sentence.
function highlight(card,original,text){
  const split=s=>s.match(/\S+/gu)||[];
  const a=split(original), b=split(text);
  const d=Array.from({length:a.length+1},()=>new Uint32Array(b.length+1));
  for(let i=0;i<=a.length;i++)d[i][0]=i;
  for(let j=1;j<=b.length;j++)d[0][j]=j;
  for(let i=1;i<=a.length;i++)for(let j=1;j<=b.length;j++)
    d[i][j]=a[i-1]===b[j-1]?d[i-1][j-1]:1+Math.min(d[i-1][j-1],d[i-1][j],d[i][j-1]);
  const marks=[], removed=[];
  let i=a.length,j=b.length,sub=0,ins=0;
  while(i||j){
    if(i&&j&&a[i-1]===b[j-1]){i--;j--}
    else if(i&&j&&d[i][j]===1+d[i-1][j-1]){marks[--j]='Từ gốc: '+a[--i];sub++}
    else if(j&&d[i][j]===1+d[i][j-1]){marks[--j]='Thêm';ins++}
    else removed.unshift(a[--i]);
  }
  const p=add(card,'p','');
  let k=0;
  for(const part of text.split(/(\s+)/u)){
    if(!part.trim()){p.append(part);continue}
    const tip=marks[k++];
    if(tip)add(p,'mark',part).title=tip;
    else p.append(part);
  }
  add(card,'small',sub+ins+removed.length?
    'Theo khoảng trắng · Thay '+sub+' · Thêm '+ins+' · Xóa '+removed.length+
    (removed.length?' ('+removed.join(' ')+')':''):'Chỉ đổi khoảng trắng');
}

function table(box,heads){
  const grid=add(add(box,'div','','scrollGrid'),'table','');
  const head=grid.insertRow();
  heads.forEach(h=>add(head,'th',h));
  return values=>{
    const row=grid.insertRow();
    values.forEach(v=>add(row,'td',v));
  };
}
function bars(box,entries,scale,format){
  for(const [m,v] of entries){
    const line=add(box,'div','','barrow');
    add(line,'span',m,'code '+m);
    const rail=add(line,'div','','rail');
    add(rail,'i','').style.width=(100*v/(scale||1))+'%';
    add(line,'strong',format(v));
  }
}
function metricsFor(pairs){
  const counts=[0,0,0,0];
  for(const [gold,pred] of pairs)counts[2*gold+pred]++;
  const [tn,fp,fn,tp]=counts;
  const f=n=>2*n/Math.max(1,2*n+fp+fn);
  return [(f(tn)+f(tp))/2,tp/Math.max(1,tp+fp),tp/Math.max(1,tp+fn)];
}
function dashboard(r){
  const root=$('impact');
  root.replaceChildren();
  const many=r.items.length>1;
  const box=add(root,'details','','ins');
  box.open=many;
  add(box,'summary',many?'Ảnh hưởng trên toàn bộ lô':'Biểu đồ xác suất và thời gian');
  const valid=r.methods.filter(m=>r.items.every(x=>x.outputs[m]?.prediction!=null));
  const n=r.items.length;
  if(valid.length){
    add(box,'h4',many?'Xác suất độc hại trung bình':'Xác suất độc hại');
    bars(box,valid.map(m=>[m,r.items.reduce((s,x)=>s+x.outputs[m].probability,0)/n]),1,percent);
  }
  const labeled=r.items.filter(x=>x.truth!=null);
  if(many&&valid.includes('E0')&&valid.length>1){
    add(box,'h4','Thay đổi so với E0 · '+n+' câu');
    const append=table(box,['Nhánh','Sạch → Độc','Độc → Sạch','Giữ nhãn','ΔP (điểm %)']);
    for(const m of valid.filter(m=>m!=='E0')){
      let up=0,down=0,sum=0;
      for(const x of r.items){
        const a=x.outputs.E0,b=x.outputs[m];
        if(a.prediction<b.prediction)up++;
        if(a.prediction>b.prediction)down++;
        sum+=b.probability-a.probability;
      }
      append([m,up,down,n-up-down,(100*sum/n).toLocaleString('vi-VN',{maximumFractionDigits:2,signDisplay:'exceptZero'})]);
    }
    add(box,'p','ΔP là chênh lệch trung bình có dấu. Đổi nhãn chưa cho biết dự đoán đúng hay sai.');
  }
  if(labeled.length&&valid.length){
    add(box,'h4','Đối chiếu nhãn thật · '+labeled.length+'/'+n+' câu');
    const append=table(box,['Nhánh','Macro-F1','Precision','Recall','Sai → Đúng','Đúng → Sai']);
    for(const m of valid){
      const pairs=labeled.map(x=>[x.truth,x.outputs[m].prediction]);
      const flips=ok=>m==='E0'||!valid.includes('E0')?'—':labeled.filter(x=>
        (x.outputs.E0.prediction===x.truth)===ok && x.outputs[m].prediction!==x.outputs.E0.prediction).length;
      append([m,...metricsFor(pairs).map(percent),flips(false),flips(true)]);
    }
    add(box,'p','Precision và Recall tính cho lớp độc hại. Macro-F1 tính trên hai lớp. Mẫu số 0 được tính là 0 như Phase 2.');
  }else if(many) add(box,'p','Thêm cột label (0 hoặc 1) để tính Macro-F1, Precision và Recall.');
  add(box,'h4','Thời gian xử lý '+(many?'cả lô':'một câu'));
  bars(box,Object.entries(r.ms),Math.max(0,...Object.values(r.ms)),time);
  const load=Object.values(r.setup_ms||{}).reduce((a,b)=>a+b,0);
  const rest=Math.max(0,r.total_ms-load-Object.values(r.ms).reduce((a,b)=>a+b,0));
  add(box,'p','Chuẩn bị mô hình: '+time(load)+' (PhoBERT: '+time(r.setup_ms?.PhoBERT||0)+'). Khác: '+time(rest)+'. Các thanh gồm chuẩn hóa và phân loại nếu có.');
  add($('impact'),'small','Chuẩn bị '+time(load)+' · Xử lý và phần khác '+time(Math.max(0,r.total_ms-load)));
}

$('metrics').onchange=async event=>{
  const target=$('bench');
  target.replaceChildren();
  const slot=add(target,'div','');
  for(const file of Array.from(event.target.files)){
    const block=add(slot,'section','');
    add(block,'h4',file.name);
    try{
      if(file.size>2**20)throw Error('Tối đa 1 MB mỗi tệp.');
      const data=JSON.parse(await file.text());
      if(data?.e5_version)add(block,'p','E5 v'+data.e5_version);
      const norm=!!data?.methods;
      const scores=norm?data.methods:data?.scores;
      const entries=Object.entries(scores||{}).filter(([m])=>Object.hasOwn(methods,m));
      const keys=norm?['count','edit_reduction_pct','exact_match_pct']:['n','macro_f1','precision','recall'];
      if(!entries.length||entries.some(([,v])=>!keys.every(k=>Number.isFinite(v?.[k]))))
        throw Error('Cần metrics.json do test.py của Phase 1 hoặc 2 tạo.');
      add(block,'p',norm?'ViLexNorm · '+String(data.source||'Chưa rõ tập').split(/[\\/]/).pop()+' · Kiểm tra số mẫu để xác định phạm vi':
        'ViHOS · '+(data.split||'Chưa rõ tập')+(data.complete?' · Đầy đủ':' · Chưa xác nhận đầy đủ'));
      const row=table(block,norm?['Nhánh','N','ERR','Khớp câu']:['Nhánh','N','Macro-F1','Precision','Recall']);
      for(const [m,v] of entries)row([m,v[keys[0]],...keys.slice(1).map(k=>percent(v[k]/(norm?100:1)))]);
      const missing=Object.keys(methods).filter(m=>!scores[m]);
      if(missing.length)add(block,'p','Thiếu '+missing.join(', '));
    }catch(e){add(block,'p',e.message)}
  }
};
