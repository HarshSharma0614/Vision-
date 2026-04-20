"""
patch_pages.py - Adds auth topbar + dataset dropdown to all ML pages.
Run once from the ml_studio_auth directory.
"""
import os, re

PAGES = {
    "data_analysis.html": {
        "title": "📊 Analysis",
        "active": "data_analysis",
        "api_field": "dataset_name",
        "api_path": "dataset_path",
        "btn_id": "analyzeBtn",
    },
    "preprocessing.html": {
        "title": "⚙️ Preprocess",
        "active": "preprocessing",
        "api_field": "dataset_name",
        "api_path": "dataset_path",
        "btn_id": "preprocessBtn",
    },
    "augmentation.html": {
        "title": "🔄 Augment",
        "active": "augmentation",
        "api_field": "dataset_name",
        "api_path": "input_path",
        "btn_id": "augmentBtn",
    },
    "model_building.html": {
        "title": "🏗️ Build",
        "active": "model_building",
        "api_field": None,
        "btn_id": "buildBtn",
    },
    "training.html": {
        "title": "🚀 Train",
        "active": "training",
        "api_field": "dataset_name",
        "api_path": "data_path",
        "btn_id": "trainBtn",
    },
    "evaluation.html": {
        "title": "📈 Evaluate",
        "active": "evaluation",
        "api_field": "dataset_name",
        "api_path": "data_path",
        "btn_id": "evalBtn",
    },
}

TOPBAR_CSS = """
/* ── Auth Topbar ── */
.topbar{position:fixed;top:0;left:0;right:0;height:56px;background:rgba(6,13,24,.95);border-bottom:1px solid var(--border);display:flex;align-items:center;padding:0 1.5rem;gap:1rem;z-index:100;backdrop-filter:blur(10px);}
.topbar-logo{font-family:var(--font-display);font-size:.88rem;font-weight:900;color:var(--cyan);letter-spacing:.15em;text-decoration:none;flex-shrink:0;}
.topbar-logo span{color:var(--green);}
.topbar-nav{display:flex;gap:.3rem;flex:1;overflow-x:auto;}
.tnav{font-family:var(--font-mono);font-size:.64rem;color:var(--muted);text-decoration:none;padding:.3rem .6rem;border-radius:2px;transition:all .2s;white-space:nowrap;}
.tnav:hover,.tnav.active{color:var(--cyan);background:rgba(0,245,255,.06);}
.topbar-user{font-family:var(--font-mono);font-size:.68rem;color:var(--text2);flex-shrink:0;display:flex;align-items:center;gap:.5rem;}
.ubadge{background:rgba(0,245,255,.06);border:1px solid rgba(0,245,255,.15);border-radius:2px;padding:.2rem .6rem;}
.ulogout{background:rgba(255,51,85,.06);border:1px solid rgba(255,51,85,.15);color:var(--red);font-family:var(--font-mono);font-size:.66rem;padding:.25rem .7rem;border-radius:2px;cursor:pointer;}
/* ── Dataset selector bar ── */
.ds-select-bar{background:rgba(6,13,24,.85);border-bottom:1px solid var(--border);padding:.7rem 1.5rem;display:flex;align-items:center;gap:1rem;position:fixed;top:56px;left:0;right:0;z-index:99;backdrop-filter:blur(8px);flex-wrap:wrap;}
.ds-select-label{font-family:var(--font-mono);font-size:.66rem;color:var(--muted);text-transform:uppercase;letter-spacing:.1em;flex-shrink:0;}
.ds-sel{background:rgba(0,0,0,.5);border:1px solid rgba(0,245,255,.12);border-radius:2px;color:var(--text);padding:.45rem .9rem;font-family:var(--font-mono);font-size:.78rem;cursor:pointer;min-width:220px;}
.ds-sel:focus{outline:none;border-color:var(--cyan);}
.ds-sel option{background:var(--deep);}
.ds-info-chip{font-family:var(--font-mono);font-size:.65rem;color:var(--muted);}
"""

TOPBAR_HTML = """
<div class="topbar">
  <a class="topbar-logo" href="/dashboard">⚡ Low<span>Data</span> ML</a>
  <div class="topbar-nav">
    <a class="tnav" href="/datasets.html">📦 Datasets</a>
    <a class="tnav {active_da}" href="/data_analysis.html">📊 Analysis</a>
    <a class="tnav {active_pp}" href="/preprocessing.html">⚙️ Preprocess</a>
    <a class="tnav {active_au}" href="/augmentation.html">🔄 Augment</a>
    <a class="tnav {active_mb}" href="/model_building.html">🏗️ Build</a>
    <a class="tnav {active_tr}" href="/training.html">🚀 Train</a>
    <a class="tnav {active_ev}" href="/evaluation.html">📈 Evaluate</a>
    <a class="tnav" href="/prediction.html">🔮 Predict</a>
    <a class="tnav" href="/models.html">🤖 Models</a>
    <a class="tnav" href="/history.html">📜 History</a>
  </div>
  <div class="topbar-user">
    <span class="ubadge" id="__ubadge">...</span>
    <button class="ulogout" onclick="__doLogout()">LOGOUT</button>
  </div>
</div>
<div class="ds-select-bar" id="__dsBar">
  <span class="ds-select-label">Dataset:</span>
  <select class="ds-sel" id="__dsSel" onchange="__dsChanged()">
    <option value="">— Loading datasets... —</option>
  </select>
  <span class="ds-info-chip" id="__dsChip"></span>
</div>
"""

AUTH_JS = """
<script>
// ── Auth + Dataset global helpers ──────────────────────────────
(function(){
  async function __init(){
    try{
      const r=await fetch('/api/auth/me',{credentials:'include'});
      if(!r.ok){window.location.href='/';return;}
      const u=await r.json();
      const b=document.getElementById('__ubadge');
      if(b) b.textContent='@'+u.username;
    }catch(e){window.location.href='/';}
    __loadDatasets();
  }
  window.__doLogout=async function(){
    await fetch('/api/auth/logout',{method:'POST',credentials:'include'});
    window.location.href='/';
  };
  window.__loadDatasets=async function(){
    const sel=document.getElementById('__dsSel');
    const chip=document.getElementById('__dsChip');
    if(!sel) return;
    try{
      const r=await fetch('/api/datasets/list',{credentials:'include'});
      const d=await r.json();
      const ds=d.datasets||[];
      if(!ds.length){
        sel.innerHTML='<option value="">— No datasets uploaded —</option>';
        if(chip) chip.textContent='Upload a dataset first';
        return;
      }
      const saved=sessionStorage.getItem('__activeDataset')||'';
      sel.innerHTML='<option value="">— Select dataset —</option>'+
        ds.map(d=>`<option value="${d.name}" ${d.name===saved?'selected':''}>${d.name} (${d.total_images} imgs, ${(d.classes||[]).length} classes)</option>`).join('');
      if(saved&&chip) __updateChip(ds.find(d=>d.name===saved));
    }catch(e){}
  };
  window.__dsChanged=function(){
    const sel=document.getElementById('__dsSel');
    const chip=document.getElementById('__dsChip');
    const name=sel.value;
    sessionStorage.setItem('__activeDataset',name);
    fetch('/api/datasets/list',{credentials:'include'}).then(r=>r.json()).then(d=>{
      const ds=(d.datasets||[]).find(x=>x.name===name);
      __updateChip(ds);
    });
  };
  window.__updateChip=function(ds){
    const chip=document.getElementById('__dsChip');
    if(!chip) return;
    if(ds) chip.textContent=`${ds.total_images} images · ${(ds.classes||[]).join(', ')}`;
    else chip.textContent='';
  };
  window.__getSelectedDataset=function(){
    const sel=document.getElementById('__dsSel');
    return sel?sel.value:(sessionStorage.getItem('__activeDataset')||'');
  };
  __init();
})();
</script>
"""

TEMPLATE_DIR = "templates"

for fname, cfg in PAGES.items():
    fpath = os.path.join(TEMPLATE_DIR, fname)
    if not os.path.exists(fpath):
        print(f"SKIP (not found): {fname}")
        continue

    with open(fpath, "r", encoding="utf-8") as f:
        html = f.read()

    # Skip if already patched
    if "topbar-logo" in html:
        print(f"SKIP (already patched): {fname}")
        continue

    active = cfg["active"]
    active_map = {
        "data_analysis": "", "preprocessing": "", "augmentation": "",
        "model_building": "", "training": "", "evaluation": ""
    }
    active_map[active] = "active"

    topbar = TOPBAR_HTML.format(
        active_da=active_map["data_analysis"],
        active_pp=active_map["preprocessing"],
        active_au=active_map["augmentation"],
        active_mb=active_map["model_building"],
        active_tr=active_map["training"],
        active_ev=active_map["evaluation"],
    )

    # Add CSS before </style>
    html = html.replace("</style>", TOPBAR_CSS + "\n.page-content{padding-top:calc(56px + 52px + 1.5rem)!important;position:relative;z-index:10;}\n</style>", 1)

    # Add topbar after <body> and shared-bg
    if "<script src=\"shared-bg.js\">" in html:
        html = html.replace("<script src=\"shared-bg.js\">", "<script src=\"/shared-bg.js\">")
    if "<script src=\"/shared-bg.js\"></script>" in html:
        html = html.replace("<script src=\"/shared-bg.js\"></script>",
            "<script src=\"/shared-bg.js\"></script>\n" + topbar)
    elif "<body>" in html:
        html = html.replace("<body>\n", "<body>\n<script src=\"/shared-bg.js\"></script>\n" + topbar)

    # Fix existing padding on .page-wrap / main wrapper (add extra for topbar)
    html = re.sub(
        r'(padding\s*:\s*)([\d.]+)(rem\s+[\d.]+rem)',
        lambda m: m.group(0),  # leave as is, we'll use .page-content override
        html
    )

    # Patch the API call to inject dataset_name from __getSelectedDataset()
    if cfg.get("api_field"):
        # Replace dataset_path / input_path references in fetch bodies
        old_patterns = [
            r"dataset_path:\s*[^,}]+",
            r"data_path:\s*[^,}]+",
            r"input_path:\s*[^,}]+",
        ]
        for pat in old_patterns:
            html = re.sub(pat, f'{cfg["api_field"]}: __getSelectedDataset()', html)

    # Add auth JS before </body>
    html = html.replace("</body>", AUTH_JS + "\n</body>")

    with open(fpath, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"PATCHED: {fname}")

print("\nDone! All pages patched.")
