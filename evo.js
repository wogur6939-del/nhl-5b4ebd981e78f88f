/* "스스로 나아지는 중" 카드 (시장별 성적 탭 맨 아래).
   data/evolution.json(패턴 교체 현황·기록), data/lineup_accuracy.json(명단이 실제와 얼마나 맞았나)을 읽어서 붙인다.
   파일이 없거나 읽지 못하면 아무것도 붙이지 않는다. index.html 의 renderMarkets 를 감싸서 쓰므로 index.html 은 이 파일을 불러오기만 하면 된다. */
(function(){
  let EVO=null,LACC=null;
  const MK={"2way":"승패","3way":"정규시간","team25":"팀득점 2.5","team35":"팀득점 3.5","dog15":"약팀 +1.5"},VK={early:"확정 전",full:"확정 후"};
  function evoCard(){
    const c=el("div","note");c.style.marginTop="14px";
    if(!EVO&&!LACC)return c;
    const md=x=>kst(x,{month:"numeric",day:"numeric"});
    let h="<h2>"+ICON("snow")+"스스로 나아지는 중</h2>";
    if(EVO){
      const r=EVO.rules||{};
      h+="<p>모든 후보 패턴의 예측을 경기마다 기록해 두고, 경기가 끝나면 실제 결과와 맞춰 봅니다. 시장마다 지금 쓰는 패턴보다 실전에서 뚜렷하게 잘 맞는 후보가 생기면 스스로 바꿉니다. 조건은 실전 "+r.min_n+"경기 이상, 로그손실이 "+r.min_gain+" 이상 낮고 우연이 아니라고 볼 만큼 차이가 뚜렷할 때이며, 같은 시장은 "+r.cooldown_days+"일에 한 번만 바꿉니다."+(EVO.auto_switch===false?" (지금은 자동 교체가 꺼져 있습니다.)":"")+" 끝난 경기는 정답과 함께 학습 표에 쌓여 매일 다시 학습합니다.</p>";
      const rows=Object.values(EVO.markets||{}).sort((a,b)=>(a.var===b.var?Object.keys(MK).indexOf(a.mk)-Object.keys(MK).indexOf(b.mk):(a.var==="early"?-1:1)));
      h+='<div class="evo">';
      rows.forEach(w=>{
        let st;
        if(w.state==="wait")st="쌓는 중 · 실전 "+w.n+"/"+w.need+"경기";
        else if(w.state==="keep")st="지금 패턴 유지 · 실전 "+w.n+"경기"+(w.best?" · 가장 가까운 후보 "+w.best.cand+" (이득 "+(w.best.gain>=0?"+":"")+w.best.gain.toFixed(4)+")":"");
        else if(w.state==="ready")st="교체 조건 충족 "+(EVO.auto_switch===false?"(자동 교체 꺼짐)":"(쉬는 기간이 끝나면 교체)");
        else st="방금 교체됨";
        h+='<div class="r'+(w.state==="switched"?" sw":w.state==="ready"?" rd":"")+'"><b>'+VK[w.var]+" · "+MK[w.mk]+"</b><span>지금: "+w.champion+"</span><span>"+st+"</span></div>";
      });
      h+="</div>";
      const lg=(EVO.log||[]).slice(-5).reverse();
      h+="<p><b>최근 교체</b> "+(lg.length?"":"아직 없습니다.")+"</p>";
      if(lg.length)h+='<div class="evo">'+lg.map(x=>'<div class="r sw"><b>'+md(x.at)+" · "+VK[x.var]+" "+MK[x.mk]+"</b><span>"+x.from+" → "+x.to+" · 로그손실 "+x.gain.toFixed(4)+" 개선 · "+x.n+"경기</span></div>").join("")+"</div>";
    }
    if(LACC){
      const f=(k,nm)=>{const a=LACC[k];return a&&a.n?nm+": 실제 출전과 평균 "+a.mean_overlap.toFixed(1)+"명 일치 ("+a.n+"팀·경기)":nm+": 아직 끝난 경기가 없어 쌓는 중"};
      h+="<h2>"+ICON("snow")+"명단이 실제와 얼마나 맞았나</h2><p>"+f("nhl","NHL 공식 명단")+"<br>"+f("dfo","기자 라인업")+"<br>"+f("prev","직전 경기 명단")+"</p><p>기자 라인업이 30경기 이상 쌓인 뒤 평균 15명(18명 중) 미만으로 맞으면, 그 명단은 '확정' 대신 '예상'으로만 씁니다. 다시 잘 맞기 시작하면 자동으로 돌아옵니다.</p>";
    }
    c.innerHTML=h;
    return c;
  }
  if(typeof renderMarkets!=="function"||typeof el!=="function")return;
  const st=document.createElement("style");
  st.textContent=".evo{display:grid;gap:6px}.evo .r{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:9px 12px;display:grid;gap:2px;min-width:0}"+
    ".evo .r b{font-size:13.5px;color:var(--ink)}.evo .r span{font-size:12.5px;color:var(--ink2);overflow-wrap:anywhere}.evo .r.sw{border-color:var(--ok)}.evo .r.rd{border-color:var(--warn)}";
  document.head.append(st);
  const orig=renderMarkets;
  renderMarkets=function(m){orig(m);try{m.append(evoCard())}catch(e){}};
  const get=async n=>{try{const r=await fetch("data/"+n+"?t="+Date.now(),{cache:"no-store"});return r.ok?await r.json():null}catch(e){return null}};
  Promise.all([get("evolution.json"),get("lineup_accuracy.json")]).then(a=>{
    EVO=a[0];LACC=a[1];
    if((EVO||LACC)&&typeof tab!=="undefined"&&tab==="mk"&&typeof render==="function")render();
  });
})();
