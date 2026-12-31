'use strict';
(() => {
  const root=$('researchReport');
  const num=n=>n.toLocaleString('vi-VN');
  const signed=n=>n.toLocaleString('vi-VN',{signDisplay:'exceptZero',maximumFractionDigits:2});
  const ids=Object.keys(methods);
  function mode(research){
    $('research').hidden=!research;
    $('demo').hidden=research;
    $('demoMode').setAttribute('aria-pressed',String(!research));
    $('testMode').setAttribute('aria-pressed',String(research));
  }
  $('demoMode').onclick=()=>mode(false);
  $('testMode').onclick=()=>mode(true);
  $('printTest').onclick=()=>window.print();

  function derive(data){
    const {rows,lexCount,hosCount}=data;
    const base=rows.E0;
    const result=ids.map(id=>{
      const r=rows[id];
      const {tn,tp,fn,fp,fixed,broken,exact,remaining}=r;
      if(tn+tp+fn+fp!==hosCount || tn+tp-base.tn-base.tp!==fixed-broken ||
         tn+fp!==base.tn+base.fp || exact>lexCount)throw Error('Dữ liệu không khớp');
      return {...r,id,correct:tp+tn,change:fixed-broken,accuracy:(tp+tn)/hosCount,
        match:exact/lexCount,err:1-remaining/base.remaining,precision:tp/(tp+fp),
        recall:tp/(tp+fn),macro:tp/(2*tp+fn+fp)+tn/(2*tn+fn+fp)};
    });
    return result.map(r=>({...r,delta:100*(r.macro-result[0].macro)}));
  }
  function section(parent,title,subtitle){
    const box=add(parent,'section','','card study');
    add(box,'h2',title);
    add(box,'p',subtitle);
    return box;
  }
  function renderStudy(data){
    const rows=derive(data);
    const best=key=>rows.reduce((a,b)=>a[key]>=b[key]?a:b);
    root.replaceChildren();
    const top=add(root,'div','','studyStats');
    for(const [title,value,sub] of [
      ['Khớp câu nhiều nhất',best('exact').id+' · '+percent(best('exact').match),num(best('exact').exact)+' / '+num(data.lexCount)+' câu ViLexNorm'],
      ['Phân loại đúng nhiều nhất',best('correct').id+' · '+percent(best('correct').accuracy),num(best('correct').correct)+' / '+num(data.hosCount)+' câu ViHOS'],
      ['Ít bỏ sót nhất',best('recall').id+' · '+best('recall').fn+' câu','Trong '+num(rows[0].tp+rows[0].fn)+' bình luận độc hại']
    ]){
      const card=add(top,'article','','card');
      add(card,'span',title);add(card,'strong',value);add(card,'small',sub);
    }
    const charts=add(root,'div','','studyGrid');
    const lex=section(charts,'01 · Chuẩn hóa','ViLexNorm · Tỷ lệ câu khớp hoàn toàn với bản chuẩn');
    bars(lex,rows.map(r=>[r.id,r.match]),1,percent);
    add(lex,'p','E0 giữ nguyên văn bản. Không câu gốc nào trong tập này khớp hoàn toàn với bản chuẩn.','caption');
    const diff=section(charts,'02 · Phân loại','ViHOS · Số dự đoán đúng tăng hoặc giảm so với E0');
    const max=Math.max(1,...rows.map(r=>Math.abs(r.change)));
    for(const r of rows){
      const line=add(diff,'div','','barrow');
      add(line,'span',r.id,'code '+r.id);
      const rail=add(line,'div','','balance');
      add(rail,'i','',r.change<0?'loss':'gain').style.width=(50*Math.abs(r.change)/max)+'%';
      add(line,'strong',signed(r.change)+' câu');
    }
    add(diff,'p','E1 và E3 chỉ chênh nhau một câu đúng. Chênh lệch nhỏ chưa đủ để kết luận phương pháp nào tốt hơn trên dữ liệu mới.','caption');

    const detail=section(root,'Phân tích từng phương pháp','Chọn một nhánh để xem tác động so với văn bản gốc.');
    const controls=add(detail,'div','','picks');
    const view=add(detail,'div','','detailView');
    const buttons=rows.map(r=>{
      const b=add(controls,'button',r.id);
      b.title=methods[r.id];
      b.onclick=()=>select(r);
      return b;
    });
    function select(r){
      buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.textContent===r.id)));
      view.replaceChildren();
      const info=add(view,'div','','insight');
      add(info,'h3',r.id+' · '+methods[r.id]+(r.id==='E5'?' v2':''));
      add(info,'p',r.id==='E0'?'Mốc đối chứng dùng bình luận gốc.':
        'Đã thay đổi '+num(r.changed)+' bình luận. So với E0, '+r.fixed+' câu chuyển từ sai sang đúng và '+r.broken+' câu chuyển từ đúng sang sai.');
      add(info,'strong',num(r.correct)+' đúng · '+num(r.fp+r.fn)+' sai');
      add(info,'p','Ngưỡng phân loại độc hại: '+percent(data.threshold));
      const matrix=add(view,'div','','matrix');
      const row=table(matrix,['Nhãn thật ↓','Đoán sạch','Đoán độc hại']);
      row(['Sạch',r.tn,r.fp]);row(['Độc hại',r.fn,r.tp]);
    }
    select(rows[5]);
    const all=section(root,'Đối chiếu E0–E5','Hai tập dữ liệu độc lập. Chuẩn hóa và phân loại được đánh giá riêng.');
    add(all,'h3','ViLexNorm · '+num(data.lexCount)+' câu');
    const norm=table(all,['Phương pháp','Khớp câu','Tỷ lệ khớp','Phép sửa còn lại','Giảm lỗi']);
    rows.forEach(r=>norm([r.id+' · '+methods[r.id],r.exact,percent(r.match),num(r.remaining),percent(r.err)]));
    add(all,'h3','ViHOS · '+num(data.hosCount)+' bình luận');
    const hos=table(all,['Nhánh','Đúng','Cảnh báo nhầm','Bỏ sót','Độ chính xác','Precision','Recall','Macro-F1','Δ so với E0']);
    rows.forEach(r=>hos([r.id,r.correct,r.fp,r.fn,percent(r.accuracy),percent(r.precision),percent(r.recall),percent(r.macro),signed(r.delta)]));
    add(all,'p','Precision và Recall tính cho lớp độc hại. Δ là chênh lệch Macro-F1 theo điểm phần trăm.','caption');
    add(root,'p','Nguồn: kết quả test đã lưu của ViLexNorm và ViHOS, không thay đổi khi nhập bình luận hoặc huấn luyện lại. ViHOS ghi nhận '+data.overlap.train+' nội dung trùng với train và '+data.overlap.dev+' với dev. Kết quả test E0–E3 đã được xem trước khi hoàn tất E5.','sourceNote');
    $('saveTest').disabled=false;
    $('saveTest').onclick=()=>download('ViNorm-test-E0-E5-v2.csv',[
      ['method','name','ViLexNorm_n','exact','remaining','ERR_pct','ViHOS_n','threshold','changed','correct','fixed','broken','TN','FP','FN','TP','accuracy','precision','recall','macro_f1','delta_pp'],
      ...rows.map(r=>[r.id,methods[r.id],data.lexCount,r.exact,r.remaining,(r.err*100).toFixed(3),data.hosCount,data.threshold,r.changed,r.correct,r.fixed,r.broken,r.tn,r.fp,r.fn,r.tp,r.accuracy,r.precision,r.recall,r.macro,r.delta])
    ]);
  }
  async function load(){
    try{
      const res=await fetch('/test-results.json');
      if(!res.ok)throw Error();
      renderStudy(await res.json());
    }catch{
      root.replaceChildren();
      add(root,'p','Không đọc được kết quả test. Hãy khởi động lại app.py sau khi cập nhật.');
      add(root,'button','Thử lại','outline').onclick=load;
    }
  }
  load();
})();
