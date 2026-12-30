'use strict';
const $ = id => document.getElementById(id);
const methods = {E0:'Văn bản gốc', E1:'Từ điển', E2:'BARTpho', E3:'Transformer'};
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
    add(line,'p',issue||(id==='E0'?'Luôn có sẵn':'Đã tìm thấy tệp checkpoint'));
  }
  add(box,'p','Đây là kiểm tra tệp. Mô hình được nạp khi phân tích lần đầu. Sau khi train lại, hãy khởi động lại ứng dụng.');
  add(box,'button','Kiểm tra lại','link').onclick=async()=>{await init();modelInfo()};
}
$('status').onclick=modelInfo;
async function init(){
  try{
    const s=await api('status');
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
      input.checked=!s.issues[id];
      input.disabled=!!s.issues[id]||id==='E0';
      add(row,'span',id,'code '+id);
      add(row,'span',name);
      add(row,'small',s.issues[id]?'Chưa có tệp':id==='E0'?'Đối chứng':'');
    }
    message('warning',s.issues.PhoBERT?'Chưa có PhoBERT hoàn chỉnh. Bạn vẫn có thể xem văn bản chuẩn hóa. Hãy train Phase 2 để phân loại.':'');
  }catch(e){
    $('statusLabel').textContent='Mất kết nối';
    message('warning',e.message);
  }
}
$('all').onclick=()=>document.querySelectorAll('#choices input:enabled').forEach(i=>i.checked=true);
function toggle(value){
  batch=value;
  $('single').setAttribute('aria-pressed',String(!batch));
  $('batch').setAttribute('aria-pressed',String(batch));
  $('singlePanel').hidden=batch;
  $('batchPanel').hidden=!batch;
}
$('batch').onclick=()=>toggle(true);
$('single').onclick=()=>toggle(false);
$('text').oninput=()=>{$('length').textContent=$('text').value.length+' / 1.000'};
function setText(text){
  $('text').value=text;
  $('text').oninput();
  $('text').focus();
}
$('clear').onclick=()=>setText('');
document.querySelectorAll('.samples button').forEach((button,i)=>button.onclick=()=>setText(examples[i]));
$('file').onchange=()=>{$('filename').textContent=$('file').files[0]?.name||'Chọn tệp CSV'};

function download(name,rows){
  function cell(value){
    let t=String(value??'');
    if(/^[\s\uFEFF]*[=+@-]/.test(t)) t="'"+t;
    return '"'+t.replaceAll('"','""')+'"';
  }
  const csv=rows.map(r=>r.map(cell).join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');
  a.href=url;a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),10000);
}
$('sample').onclick=()=>download('vinorm-mau.csv',[['content'],...examples.map(v=>[v])]);
$('export').onclick=()=>{
  const rows=[['id','original','method','normalized','probability','threshold','prediction','decision','method_batch_ms','total_ms','error']];
  for(const row of current.items){
    for(const m of current.methods){
      const o=row.outputs[m];
      rows.push([row.id,row.original,m,o?.text,o?.probability,current.threshold,label(o?.prediction),row.decision,
        current.ms[m],current.total_ms,current.errors[m]||current.errors.PhoBERT]);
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
    const matches=f==='all'||(f==='todo'&&!row.decision)||(f==='diff'&&different(row))||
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
    add(card,'p',o.text||'Cảnh báo: bản chuẩn hóa rỗng. Cần kiểm tra thủ công.',o.text?'':'notice');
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
    add(entry,'p',r.when+' · '+r.items.length+' câu · '+r.methods.join(', '));
    entry.onclick=()=>{$('modal').close();show(r);if(r.items.length===1){toggle(false);setText(r.items[0].original)}};
  });
  if(historyList.length)add(box,'button','Xóa phiên này','link').onclick=()=>{
    if(confirm('Xóa toàn bộ lịch sử và quyết định trong phiên này?')) location.reload();
  };
};
async function analyze(){
  if(pending)return;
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
    if(innerWidth<=850) document.querySelector('.panel').scrollIntoView({behavior:'smooth'});
  }catch(e){
    if(current)show(current);else $('empty').hidden=false;
    add(dialog('Chưa thể phân tích'),'p',e.message);
  }finally{
    $('busy').hidden=true;
    $('run').disabled=$('history').disabled=pending=false;
    $('export').disabled=!current;
  }
}
$('run').onclick=analyze;
document.addEventListener('keydown',e=>{
  if(e.ctrlKey&&e.key==='Enter'&&!$('modal').open){e.preventDefault();analyze()}
});
init();
