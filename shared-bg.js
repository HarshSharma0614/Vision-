/* shared-bg.js — Neural Studio ambient animations */
(function(){
  // ── Inject DOM elements ──
  document.body.insertAdjacentHTML('afterbegin',
    '<canvas id="__bgCanvas"></canvas>' +
    '<div id="__grid"></div>' +
    '<div id="__scan"></div>' +
    '<div id="__cursor"></div>' +
    '<div id="__cursor-dot"></div>' +
    '<div id="__toast"></div>'
  );

  // ── Cursor ──
  const cur = document.getElementById('__cursor');
  const dot = document.getElementById('__cursor-dot');
  let mx=0,my=0;
  document.addEventListener('mousemove', e => {
    mx=e.clientX; my=e.clientY;
    cur.style.left=mx+'px'; cur.style.top=my+'px';
    setTimeout(()=>{ dot.style.left=mx+'px'; dot.style.top=my+'px'; }, 70);
  });
  document.querySelectorAll('a,button,.btn,.stat-box,.card,.img-thumb').forEach(el=>{
    el.addEventListener('mouseenter',()=>{ cur.style.width='24px'; cur.style.height='24px'; cur.style.borderColor='var(--violet)'; });
    el.addEventListener('mouseleave',()=>{ cur.style.width='14px'; cur.style.height='14px'; cur.style.borderColor='var(--cyan)'; });
  });

  // ── Background canvas ──
  const bgc = document.getElementById('__bgCanvas');
  const bgCtx = bgc.getContext('2d');
  function resizeBg(){ bgc.width=window.innerWidth; bgc.height=window.innerHeight; }
  resizeBg(); window.addEventListener('resize', resizeBg);

  const stars = Array.from({length:160},()=>({
    x:Math.random()*bgc.width, y:Math.random()*bgc.height,
    r:Math.random()*1.4+.3, a:Math.random(), va:(Math.random()-.5)*.012
  }));
  const nebulas=[
    {x:.15,y:.25,r:.22,c:'rgba(0,245,255,.04)'},
    {x:.85,y:.7,r:.28,c:'rgba(191,95,255,.05)'},
    {x:.5,y:.05,r:.18,c:'rgba(255,45,120,.03)'},
    {x:.6,y:.9,r:.2,c:'rgba(0,255,136,.03)'},
  ];
  function drawBg(){
    bgCtx.clearRect(0,0,bgc.width,bgc.height);
    bgCtx.fillStyle='#020408'; bgCtx.fillRect(0,0,bgc.width,bgc.height);
    nebulas.forEach(n=>{
      const grd=bgCtx.createRadialGradient(n.x*bgc.width,n.y*bgc.height,0,n.x*bgc.width,n.y*bgc.height,n.r*Math.min(bgc.width,bgc.height));
      grd.addColorStop(0,n.c); grd.addColorStop(1,'transparent');
      bgCtx.fillStyle=grd; bgCtx.fillRect(0,0,bgc.width,bgc.height);
    });
    stars.forEach(s=>{
      s.a+=s.va; if(s.a>1||s.a<0) s.va*=-1;
      bgCtx.beginPath(); bgCtx.arc(s.x,s.y,s.r,0,Math.PI*2);
      bgCtx.fillStyle=`rgba(180,220,255,${s.a*.55})`; bgCtx.fill();
    });
    requestAnimationFrame(drawBg);
  }
  drawBg();

  // ── Floating particles ──
  const pcols=['#00f5ff','#bf5fff','#ff2d78','#00ff88','#ffd700'];
  for(let i=0;i<18;i++){
    const p=document.createElement('div'); p.className='fp';
    const sz=Math.random()*3+1;
    const col=pcols[Math.floor(Math.random()*pcols.length)];
    Object.assign(p.style,{
      width:sz+'px', height:sz+'px', left:Math.random()*100+'%',
      background:col, boxShadow:`0 0 ${sz*4}px ${col}`,
      animationDuration:(10+Math.random()*14)+'s',
      animationDelay:(-Math.random()*24)+'s', opacity:.7
    });
    document.body.appendChild(p);
  }

  // ── Toast helper ──
  window.__toast = function(msg, col){
    const t=document.getElementById('__toast');
    t.textContent=msg;
    t.style.borderColor=col||'var(--green)';
    t.style.color=col||'var(--green)';
    t.classList.add('show');
    setTimeout(()=>t.classList.remove('show'),3200);
  };

  // ── Parallax on scroll ──
  window.addEventListener('scroll',()=>{
    const sy=window.scrollY;
    document.querySelectorAll('.parallax-hero').forEach(el=>{
      el.style.backgroundPosition=`50% ${sy*.3}px`;
    });
    document.getElementById('__grid').style.transform=`translateY(${sy*.05}px)`;
  });

})();
