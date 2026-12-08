const API_BASE="https://agromultiagent.onrender.com";
const $=s=>document.querySelector(s);
const views=["overview","datasets","analysis"];
function navigate(view){
  views.forEach(v=>$("#"+v).classList.toggle("hidden",v!==view));
  document.querySelectorAll(".nav").forEach(b=>b.classList.toggle("active",b.dataset.view===view));
  $("#heading").textContent=({overview:"A clearer view of crop health.",datasets:"Dataset catalogue",analysis:"Run dataset analysis"})[view];
  if(view==="datasets")loadRegistry();
}
document.querySelectorAll("[data-view]").forEach(b=>b.addEventListener("click",()=>navigate(b.dataset.view)));
document.querySelectorAll("[data-open]").forEach(b=>b.addEventListener("click",()=>navigate(b.dataset.open)));
const esc=v=>String(v??"—").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function request(path,opts){
 const response=await fetch(API_BASE+path,opts);
 const data=await response.json().catch(()=>({detail:"Unexpected server response"}));
 if(!response.ok)throw Error(data.detail||"Request failed");
 return data;
}
function statusLabel(s){return String(s||"").replaceAll("_"," ");}
function datasetCard(d){
 const coverage=d.coverage||{};
 const fields=(d.modalities||[]).map(x=>'<span class="tag">'+esc(x.replaceAll("_"," "))+'</span>').join("");
 const state='<span class="status">'+esc(statusLabel(d.status))+'</span>';
 return '<article class="record dataset-record"><div><strong>'+esc(d.name)+'</strong><small>'+esc(d.publisher||"Publisher not confirmed")+'</small><p>'+esc((d.role||[]).join(" · "))+'</p><div class="tags">'+fields+'</div><small>Coverage: '+esc(coverage.reported_crops??coverage.crop??"Not verified")+' crops · '+esc(coverage.reported_classes??"—")+' classes · '+esc(coverage.reported_images??coverage.catalogue_reported_records??"—")+' images/records</small><br><a href="'+esc(d.url)+'" target="_blank" rel="noopener noreferrer">Open source</a></div>'+state+'</article>';
}
async function loadRegistry(){
 const box=$("#dataset-list");box.textContent="Loading dataset registry…";
 try{const r=await request("/datasets/registry");box.innerHTML=(r.datasets||[]).map(datasetCard).join("")||'<div class="empty">No registered sources.</div>';}
 catch(e){box.innerHTML='<div class="error">'+esc(e.message)+'</div>';}
}
async function loadOverview(){
 try{
  const [catalog,analysis]=await Promise.all([request("/datasets"),request("/datasets/analyse",{method:"POST"})]);
  $("#file-count").textContent=catalog.total_files??0;
  $("#usable-count").textContent=analysis.usable_datasets??0;
 }catch(e){$("#api-status").textContent="API unavailable";}
}
function renderAnalysis(d){
 const crops=(d.top_crops||[]).map(([n,c])=>'<li>'+esc(n)+' <b>'+esc(c)+'</b></li>').join("");
 const diseases=(d.top_diseases||[]).map(([n,c])=>'<li>'+esc(n)+' <b>'+esc(c)+'</b></li>').join("");
 const cards=(d.datasets||[]).map(x=>'<article class="record"><div><strong>'+esc(x.dataset)+'</strong><small>'+esc(x.records_with_crop_and_disease)+' records · '+esc(Object.keys(x.crops||{}).length)+' crops · '+esc(Object.keys(x.diseases||{}).length)+' disease labels</small><p>Environmental fields found: '+esc((x.environment_fields||[]).join(", ")||"None detected")+'</p></div><span class="status">Inspected</span></article>').join("");
 const limits=(d.limitations||[]).map(x=>'<li>'+esc(x)+'</li>').join("");
 $("#analysis-result").innerHTML='<h3>Analysis summary</h3><div class="stats"><article><small>Records with crop + disease</small><strong>'+esc(d.records_with_crop_and_disease)+'</strong></article><article><small>Crop names</small><strong>'+esc(d.crop_count)+'</strong></article><article><small>Disease labels</small><strong>'+esc(d.disease_label_count)+'</strong></article></div><div class="result-grid"><div><h3>Most common crops</h3><ol>'+crops+'</ol></div><div><h3>Most common disease labels</h3><ol>'+diseases+'</ol></div></div><h3>Dataset files</h3>'+cards+'<h3>Limitations</h3><ul>'+limits+'</ul><p class="note">This is a descriptive summary of files present on the backend. It is not a validated disease forecast or a treatment recommendation.</p>';
 $("#analysis-result").classList.remove("hidden");
}
$("#run-analysis").addEventListener("click",async()=>{
 const b=$("#run-analysis");b.disabled=true;b.textContent="Scanning datasets…";$("#analysis-result").classList.add("hidden");
 try{const d=await request("/workflow/run",{method:"POST"});renderAnalysis(d);loadOverview();}
 catch(e){$("#analysis-result").innerHTML='<div class="error">'+esc(e.message)+'</div>';$("#analysis-result").classList.remove("hidden");}
 finally{b.disabled=false;b.textContent="Scan and analyse datasets";}
});
$("#refresh-datasets").addEventListener("click",loadRegistry);
request("/health").then(d=>{$("#api-status").textContent="API: "+d.status;loadOverview();}).catch(()=>$("#api-status").textContent="API unavailable");
