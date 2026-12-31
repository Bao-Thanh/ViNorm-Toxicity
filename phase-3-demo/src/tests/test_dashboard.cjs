// Run with node phase-3-demo/src/tests/test_dashboard.cjs
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const file=name=>fs.readFileSync(__dirname+'/../frontend/'+name,'utf8');
function element(tag){
  return {tag,children:[],style:{},classList:{add(){}},setAttribute(k,v){this[k]=v},value:'',
    append(x){this.children.push(x)}, replaceChildren(){this.children=[]},
    insertRow(){const tr=element('tr');this.append(tr);return tr}};
}
const nodes=Object.fromEntries([...file('index.html').matchAll(/id="([^"]+)"/g)].map(m=>[m[1],element(m[1])]));
const document={getElementById:id=>nodes[id],querySelectorAll:()=>[],addEventListener(){},createElement:element};
const scope=vm.createContext({document,assert});
vm.runInContext(file('app.js').replace(/^init\(\);/m,''),scope);
vm.runInContext(`
const legacy={issues:{E0:null,E1:null,E2:null,E3:null}};
assert.equal(supported(legacy,'E4'),false);
assert.equal(supported(legacy,'E1'),true);
assert.equal(supported({issues:{E4:null},methods:['E0']},'E4'),false);
assert.equal(supported({issues:{E4:null},methods:['E0','E4']},'E4'),true);
statusData=legacy;
$('text').value='  ';updateRun();assert.equal($('run').disabled,true);
$('text').value='nhin nhu cc';updateRun();assert.equal($('run').disabled,false);
assert.equal(metricsFor([[0,0],[1,1]])[0],1);
assert.equal(metricsFor([[0,1],[1,0]])[0],0);
const rows=[0,1].map((v,i)=>({id:i+1,truth:1,original:'ko x',outputs:{
  E0:{text:'ko x',prediction:v,probability:v},E1:{text:'không x',prediction:1-v,probability:1-v}}}));
show({methods:['E0','E1'],items:rows,ms:{E0:4,E1:2},setup_ms:{PhoBERT:100},total_ms:106,device:'cpu',threshold:.4,errors:{}});
assert.ok(JSON.stringify($('outputs')).includes('Từ gốc: ko'));
assert.ok(JSON.stringify($('impact')).includes('Macro-F1'));
for(const [f,id] of [['fixed',1],['broken',2],['up',1],['down',2]]){
 $('filter').value=f;
 assert.equal(filtered().length,1);assert.equal(filtered()[0].id,id);
}
delete rows[0].truth;delete rows[1].truth;
dashboard(current);
assert.ok(!JSON.stringify($('impact')).includes('"textContent":"Macro-F1"'));
`,scope);
(async()=>{
  await nodes.metrics.onchange({target:{files:[
    {name:'1.json',text:()=>JSON.stringify({methods:{E0:{count:10,edit_reduction_pct:0,exact_match_pct:50}}})},
    {name:'2.json',text:()=>JSON.stringify({scores:{E0:{n:10,macro_f1:.5,precision:.6,recall:.4}}})}
  ]}});
  const result=JSON.stringify(nodes.bench);
  assert.ok(result.includes('ViLexNorm')&&result.includes('ViHOS')&&result.includes('60%'));
  console.log('Dashboard OK');
})();

// Exercise the saved research report independently from demo inference.
const saved=JSON.parse(file('test-results.json'));
scope.fetch=async path=>{
  assert.equal(path,'/test-results.json');
  return {ok:true,json:async()=>saved};
};
vm.runInContext(file('research.js'),scope);
setImmediate(()=>{
  nodes.testMode.onclick();
  assert.equal(nodes.demo.hidden,true);
  assert.equal(nodes.research.hidden,false);
  assert.equal(nodes.saveTest.disabled,false);
  const report=nodes.researchReport;
  const stats=JSON.stringify(report.children[0]);
  assert.ok(!stats.includes('NaN'));
  assert.ok(stats.includes('E3 · 63,92%'));
  assert.ok(stats.includes('E1 · 86,44%'));
  const detail=report.children[2];
  const picks=detail.children.find(e=>e.className==='picks');
  assert.equal(picks.children.length,6);
  picks.children[1].onclick();
  assert.ok(JSON.stringify(detail).includes('18 câu chuyển từ sai sang đúng và 8 câu chuyển từ đúng sang sai'));
  let csv;
  scope.download=(name,rows)=>{csv=rows};
  nodes.saveTest.onclick();
  assert.equal(csv.length,7);
  assert.equal(csv[6][10],15);
  assert.equal(csv[6][11],16);
  assert.equal(csv[2][9],956);
  assert.equal(csv[4][3],668);
  nodes.demoMode.onclick();
  assert.equal(nodes.demo.hidden,false);
  console.log('Saved research report OK');
});
