const API_BASE="https://agromultiagent.onrender.com";
const $=s=>document.querySelector(s);
const views=["overview","datasets","analysis"];
function navigate(view){
 views.forEach(v=>$("#"+v).classList.toggle("hidden",v!==view));
 document.querySelectorAll(".nav").forEach(b=>b.classList.toggle("active",b.dataset.view===view));
 $("#heading").textContent=({overview:"A clearer view of crop health.",datasets:"Dataset catalogue",analysis:"Run automated analysis"})[view];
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
function statusLabel(s){return String(s||"—").replaceAll("_"," ");}
function datasetCard(d){
 const coverage=d.coverage||{};
 const tags=(d.modalities||[]).map(x=>'<span class="tag">'+esc(x.replaceAll("_"," "))+'</span>').join("");
 return '<article class="record dataset-record"><div><strong>'+esc(d.name)+'</strong><small>'+esc(d.publisher||"Publisher not confirmed")+'</small><p>'+esc((d.role||[]).join(" · "))+'</p><div class="tags">'+tags+'</div><small>Coverage: '+esc(coverage.reported_crops??coverage.crop??"Not verified")+' crops · '+esc(coverage.reported_classes??"—")+' classes · '+esc(coverage.reported_images??coverage.reported_records??coverage.catalogue_reported_records??"—")+' images/records</small><br><a href="'+esc(d.url)+'" target="_blank" rel="noopener noreferrer">Open source</a></div><span class="status">'+esc(statusLabel(d.status))+'</span></article>';
}
async function loadRegistry(){
 const box=$("#dataset-list");box.textContent="Loading dataset registry…";
 try{const r=await request("/datasets/registry");box.innerHTML=(r.datasets||[]).map(datasetCard).join("")||'<div class="empty">No registered sources.</div>';}
 catch(e){box.innerHTML='<div class="error">'+esc(e.message)+'</div>';}
}
async function loadOverview(){
 try{
  const [status,catalog]=await Promise.all([request("/workflow/status"),request("/datasets")]);
  $("#file-count").textContent=(catalog.total_files??0)+(status.dataset_images_available??0);
  $("#usable-count").textContent=status.dataset_images_available??0;
  $("#api-status").textContent="API: online";
 }catch(e){$("#api-status").textContent="API unavailable";}
}
function renderAnalysis(d){
 const results=(d.results||[]).map(x=>'<article class="record"><div><strong>'+esc(x.diagnosis?.crop||"Unclassified image")+' '+esc(x.diagnosis?.disease||"")+'</strong><small>Case '+esc(x.case_id)+' · '+esc(x.dataset_image)+'</small><p>Evidence: '+esc(statusLabel(x.evidence_status))+' · Treatment: '+esc(statusLabel(x.treatment_status))+' · Monitoring: '+esc(statusLabel(x.monitoring_status))+'</p><p>'+esc((x.messages||[]).join(" "))+'</p></div><span class="status">'+esc(statusLabel(x.status))+'</span></article>').join("");
 const limits=(d.limitations||[]).map(x=>'<li>'+esc(x)+'</li>').join("");
 $("#analysis-result").innerHTML='<h3>Dataset image run</h3><div class="stats"><article><small>Images processed</small><strong>'+esc(d.images_processed??0)+'</strong></article><article><small>Run status</small><strong>'+esc(statusLabel(d.status))+'</strong></article><article><small>Batch limit</small><strong>'+esc(d.limit??"—")+'</strong></article></div><p class="note">The system processed existing dataset images. No browser image upload was used.</p><h3>Case results</h3>'+(results||'<div class="empty">No dataset images found. Add approved images to the backend dataset folder.</div>')+'<h3>Limitations</h3><ul>'+limits+'</ul>';
 $("#analysis-result").classList.remove("hidden");
}
$("#run-analysis").addEventListener("click",async()=>{
 const b=$("#run-analysis");b.disabled=true;b.textContent="Running four agents…";$("#analysis-result").classList.add("hidden");
 try{const d=await request("/workflow/run?limit=25",{method:"POST"});renderAnalysis(d);loadOverview();}
 catch(e){$("#analysis-result").innerHTML='<div class="error">'+esc(e.message)+'</div>';$("#analysis-result").classList.remove("hidden");}
 finally{b.disabled=false;b.textContent="Run four-agent dataset analysis";}
});
$("#refresh-datasets").addEventListener("click",loadRegistry);
request("/health").then(d=>{$("#api-status").textContent="API: "+d.status;loadOverview();}).catch(()=>$("#api-status").textContent="API unavailable");
