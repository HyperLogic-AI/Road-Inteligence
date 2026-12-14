(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const show = (id, value) => {
    const target=el(id), text=String(value);
    if(target.textContent!==text)target.textContent=text;
  };
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  const limit = (number, min, max) => Math.min(max, Math.max(min, number));
  const names = {measured:"Measured", inferred:"Inferred", held:"Held", uncertain:"Uncertain", road_edge:"Road edges only",
    unavailable:"Unavailable", suppressed:"Withheld", withheld:"Withheld", view_changed:"View not registered",
    geometry_only:"Map only", paint_hidden:"Paint hidden",calibrated:"Map and detected paint",partial:"Map and partial paint"};
  const number = new Intl.NumberFormat("en-GB",{maximumFractionDigits:2});
  const profiles = {black:"Meridian Black",evidence:"Previous Evidence",baseline:"Crossroad"};
  const offset = value => value == null ? "—" : Math.abs(value)<.05 ? "0% centred" :
    `${Math.abs(value).toFixed(1)}% ${value<0?"left":"right"}`;
  const pages = ["home","demo","analyse","live","results"];
  const aliases = {mission:"demo",overview:"demo",scenarios:"demo",file:"analyse",performance:"results",about:"home"};
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let route, info, generation=0;
  async function request(path,options) {
    const response=await fetch(path,options);
    const payload=await response.json().catch(()=>({}));
    if(!response.ok)throw Object.assign(Error(payload.error||`Request failed (${response.status}).`),{status:response.status});
    return payload;
  }

  const hero = window.createBlackScene(el("heroScene"));
  let heroFrame=0, heroVisible=false, point=0;
  function animate(now) {
    heroFrame=0;
    if(!heroVisible||route!=="home"||document.hidden)return;
    const time=motion.matches?0:now/1000;
    hero({yaw:.42+point+Math.sin(time*.42)*.10,tilt:.48,time,phase:time*4.2,concept:true,moving:!motion.matches,reducedMotion:motion.matches});
    if(!motion.matches)heroFrame=requestAnimationFrame(animate);
  }
  function schedule() {
    if(!heroFrame&&heroVisible&&route==="home"&&!document.hidden)heroFrame=requestAnimationFrame(animate);
  }
  const observation=new IntersectionObserver(entries=>{heroVisible=entries[0].isIntersecting;schedule();});
  observation.observe(el("heroScene"));
  el("home").addEventListener("pointermove",event=>{
    const rect=event.currentTarget.getBoundingClientRect();
    point=motion.matches?0:limit((event.clientX-rect.left)/rect.width-.5,-.5,.5)*.20;
  });
  el("home").addEventListener("pointerleave",()=>{point=0;});
  document.addEventListener("visibilitychange",schedule);
  motion.addEventListener("change",schedule);

  const player=el("demoVideo"), scrubber=el("demoScrubber");
  const overlayCanvas=el("laneOverlay"), overlayContext=overlayCanvas.getContext("2d");
  const weatherButtons=[...el("weatherGrid").querySelectorAll("button")];
  const chapters=[...document.querySelectorAll("[data-chapter]")];
  const narration=[
    ["01 / OBSERVE","Where are the two lines?","Pause on the first checkpoint. Find both lane markings before revealing the model’s answer."],
    ["02 / CHALLENGE","What changes when visibility drops?","Compare another condition at the same position. Watch how the markings and the model’s evidence change."],
    ["03 / DECIDE","Would you report this estimate?","Choose whether to report a lane at this checkpoint, then compare your decision with the model."]
  ];
  let library, libraryRequest, condition, pendingSeek, frameRow, frameTime=0;
  let overlay=true, jury=false, juryRevealed=false, chapter=0, drawCall=0, previousState;
  const track=()=>library?.tracks[condition];
  const revealSpatial=()=>!jury||juryRevealed;
  const clockLabel=time=>Math.floor(time/60)+":"+String(Math.floor(time%60)).padStart(2,"0");
  const wasPlaying=()=>pendingSeek?.play??!player.paused;
  const telemetryAt=time=>{
    const current=track();
    return current?.frames[limit(Math.floor(time*current.fps+.02),0,current.frames.length-1)];
  };
  function drawLanes(){
    const rect=el("videoStage").getBoundingClientRect(), dpr=Math.min(2,devicePixelRatio||1);
    if(!rect.width||!rect.height||!overlayContext)return;
    const width=Math.round(rect.width*dpr),height=Math.round(rect.height*dpr);
    if(overlayCanvas.width!==width)overlayCanvas.width=width;
    if(overlayCanvas.height!==height)overlayCanvas.height=height;
    const ctx=overlayContext;
    ctx.clearRect(0,0,width,height);
    if(!overlay||!frameRow||player.readyState<2||pendingSeek)return;
    const scale=Math.min(width/player.videoWidth,height/player.videoHeight);
    const vw=player.videoWidth*scale,vh=player.videoHeight*scale;
    const ox=(width-vw)/2,oy=(height-vh)/2;
    const color=frameRow.state==="road_edge"?"#8be5ff":frameRow.state==="measured"?"#dfff86":"#ffca9b";
    const line=points=>{
      points.forEach(([x,y],index)=>ctx[index?"lineTo":"moveTo"](ox+x*vw,oy+y*vh));
    };
    const trim=edge=>{
      if(!edge||edge.length<3)return edge;
      const range=edge.at(-1)[1]-edge[0][1];
      const start=edge[0][1]+Math.min(.04,range*(frameRow.state==="measured" ? .08 : .16));
      const index=edge.findIndex(point=>point[1]>=start);
      if(index<=0||index>=edge.length-1)return edge;
      const [ax,ay]=edge[index-1],[bx,by]=edge[index];
      return [[ax+(bx-ax)*(start-ay)/(by-ay),start],...edge.slice(index)];
    };
    const left=trim(frameRow.left),right=trim(frameRow.right);
    ctx.save();
    ctx.beginPath();ctx.rect(ox,oy,vw,vh);ctx.clip();
    if(left?.length>1&&right?.length>1){
      ctx.beginPath();line(left);
      [...right].reverse().forEach(([x,y])=>ctx.lineTo(ox+x*vw,oy+y*vh));
      ctx.closePath();
      const gradient=ctx.createLinearGradient(0,oy+vh*.45,0,oy+vh);
      gradient.addColorStop(0,color+"00");gradient.addColorStop(1,color+"25");
      ctx.fillStyle=gradient;ctx.fill();
      const ordinate=(edge,y)=>{
        const index=edge.findIndex(point=>point[1]>=y);
        if(index<=0)return edge[0][0];
        const [ax,ay]=edge[index-1],[bx,by]=edge[index];
        return ax+(bx-ax)*(y-ay)/Math.max(by-ay,.00001);
      };
      const low=Math.max(left[0][1],right[0][1]), high=Math.min(left.at(-1)[1],right.at(-1)[1]);
      const centre=Array.from({length:15},(_,index)=>{
        const y=low+(high-low)*index/14;
        return [(ordinate(left,y)+ordinate(right,y))/2,y];
      });
      if(high>low&&frameRow.state!=="road_edge"){
        ctx.beginPath();line(centre);ctx.setLineDash([4*dpr,5*dpr]);
        ctx.strokeStyle=color+"a6";ctx.lineWidth=1.2*dpr;ctx.stroke();
      }
    }
    for(const edge of [left,right]){
      if(!edge||edge.length<2)continue;
      ctx.beginPath();line(edge);ctx.lineJoin="round";ctx.lineCap="round";
      ctx.setLineDash(frameRow.state==="measured"?[]:[6*dpr,5*dpr]);
      ctx.strokeStyle="#0009";ctx.lineWidth=4.5*dpr;ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=2.9*dpr;ctx.stroke();
    }
    ctx.restore();
  }
  function present(time,drawOverlay=true){
    frameTime=Math.max(0,Number.isFinite(time)?time:0);
    frameRow=pendingSeek||player.readyState<2?null:telemetryAt(frameTime);
    const state=revealSpatial()?(frameRow?.state||""):"blind";
    if(state!==previousState){
      show("demoState",state==="blind"?"Jury preview":names[state]||"—");
      el("demoState").dataset.state=state;previousState=state;
    }
    show("demoOffset",revealSpatial()?offset(frameRow?.offset):"—");
    const duration=Number.isFinite(player.duration)?player.duration:(track()?.duration||0);
    scrubber.value=Math.min(duration,frameTime);
    scrubber.setAttribute("aria-valuetext",clockLabel(frameTime)+" of "+clockLabel(duration));
    show("demoTime",clockLabel(frameTime)+" / "+clockLabel(duration));
    if(drawOverlay)drawLanes();
  }
  function transport(){
    const active=!player.paused&&!player.ended;
    show("demoPlay",active?"❚❚ Pause":"▶ Play");
  }
  function setOverlay(enabled){
    overlay=enabled;
    el("overlayToggle").setAttribute("aria-pressed",String(enabled));
    show("overlayToggle",enabled?"Overlay on":"Overlay off");
    el("traceEvidence").hidden=!revealSpatial();
    el("traceGuide").hidden=revealSpatial();
    present(pendingSeek?.time??player.currentTime);
  }
  function seek(time,play=wasPlaying()){
    if(!track())return;
    if(player.readyState<1){pendingSeek={time,play};return;}
    const duration=Number.isFinite(player.duration)?player.duration:time;
    player.currentTime=limit(time,0,duration);
    if(play)player.play().catch(()=>{});
  }
  function trace(current){
    const buttons=[];
    for(let index=0;index<current.frames.length;){
      const row=current.frames[index], time=index/current.fps;
      let end=index+1;
      while(end<current.frames.length&&current.frames[end].state===row.state)end++;
      const part=document.createElement("button");
      part.type="button";part.className=row.state;part.style.flexGrow=end-index;
      part.title=time.toFixed(2)+" s · "+(names[row.state]||row.state);
      part.setAttribute("aria-label",part.title);
      part.onclick=()=>{player.pause();seek(time+.001,false);};
      buttons.push(part);index=end;
    }
    el("demoTrace").replaceChildren(...buttons);
  }
  function updateMediaControls(ready){
    scrubber.disabled=!ready;el("demoPlay").disabled=!ready;el("overlayToggle").disabled=!ready;
  }
  function switchCondition(next,time=frameTime,play=wasPlaying()){
    if(!library?.tracks[next])return;
    const change=next!==condition||!player.hasAttribute("src")||Boolean(player.error);
    condition=next;
    const current=track();
    if(time>=current.duration)time=Math.max(0,current.duration-1.25);
    weatherButtons.forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.condition===next)));
    el("demo").dataset.condition=next;
    show("demoSource","CAMERA / "+current.title.toUpperCase());
    show("demoOrigin",current.synthetic?"SIMULATED CONDITION":"RECORDED CONDITION");
    show("weatherNote",current.note);
    const credit=el("weatherCredit");
    credit.hidden=!current.creditUrl;
    if(current.creditUrl){credit.href=current.creditUrl;credit.textContent=current.credit+" ↗";credit.title=current.license||"";}
    show("traceProfile",profiles[library.profile]||library.profile||"MERIDIAN");
    if(change){
      player.pause();
      pendingSeek={time,play};
      show("videoEmpty","Loading "+current.title.toLowerCase()+"…");el("videoEmpty").hidden=false;
      updateMediaControls(false);
      trace(current);
      if(current.poster)player.poster=current.poster;else player.removeAttribute("poster");
      player.src=current.source;
      present(time);
    }else seek(time,play);
  }
  function prepareDemo(){
    if(library){if(!condition)switchCondition(library.defaultTrack,0,false);else present(player.currentTime);return;}
    libraryRequest ??= request("/weather/weather-data.json").then(data=>{
      if(!data.tracks?.[data.defaultTrack]?.frames?.length)throw Error("The library has no playable tracks.");
      library=data;
      weatherButtons.forEach(button=>button.disabled=!library.tracks[button.dataset.condition]);
      if(route==="demo")switchCondition(library.defaultTrack,0,false);
    }).catch(()=>{
      libraryRequest=null;show("weatherNote","Could not open the prepared library.");
      show("videoEmpty","Prepared media unavailable. Open Drive studio again to retry.");
    });
  }
  weatherButtons.forEach(button=>button.onclick=()=>{
    const time=pendingSeek?.time??player.currentTime, play=wasPlaying();
    if(jury){juryRevealed=false;setOverlay(false);resetVote();}
    switchCondition(button.dataset.condition,time,play);
  });
  player.addEventListener("loadedmetadata",()=>{
    scrubber.max=player.duration;
    if(!pendingSeek)return;
    const {time,play}=pendingSeek;
    pendingSeek=null;
    seek(time,play&&route==="demo");
  });
  player.addEventListener("loadeddata",()=>{
    el("videoEmpty").hidden=true;updateMediaControls(true);
    if(route==="demo")present(player.currentTime);
  });
  player.addEventListener("error",()=>{
    pendingSeek=null;updateMediaControls(false);
    show("videoEmpty","This video could not be loaded. Choose another condition.");el("videoEmpty").hidden=false;
    present(0);
  });
  const usesVideoFrames=typeof player.requestVideoFrameCallback==="function";
  const renderFrame=(_,metadata)=>{
    drawCall=0;
    if(route!=="demo"||document.hidden)return;
    if(!pendingSeek)present(metadata?.mediaTime??player.currentTime);
    if(!player.paused&&!player.ended)scheduleDrive();
  };
  function scheduleDrive(){
    if(!drawCall&&route==="demo"&&!document.hidden&&!player.paused&&!player.ended)
      drawCall=usesVideoFrames?player.requestVideoFrameCallback(renderFrame):requestAnimationFrame(renderFrame);
  }
  function stopDrive(){
    if(!drawCall)return;
    if(usesVideoFrames)player.cancelVideoFrameCallback(drawCall);else cancelAnimationFrame(drawCall);
    drawCall=0;
  }
  for(const event of ["play","pause","ended"])player.addEventListener(event,()=>{
    transport();
    if(player.paused||player.ended)stopDrive();else scheduleDrive();
    if(route==="demo"&&!pendingSeek)present(player.currentTime);
  });
  player.addEventListener("seeked",()=>{if(route==="demo"&&!pendingSeek)present(player.currentTime);});
  document.addEventListener("visibilitychange",()=>document.hidden?stopDrive():scheduleDrive());
  const resizeStudio=new ResizeObserver(()=>{if(route==="demo")drawLanes();});
  resizeStudio.observe(el("videoStage"));
  el("demoPlay").onclick=()=>player.paused?player.play().catch(()=>{}):player.pause();
  scrubber.addEventListener("input",()=>seek(Number(scrubber.value)));
  scrubber.addEventListener("keydown",event=>{
    if(!track()||!(event.key==="ArrowLeft"||event.key==="ArrowRight"))return;
    event.preventDefault();
    const seconds=event.shiftKey?1:1/track().fps;
    const target=player.currentTime+(event.key==="ArrowLeft"?-seconds:seconds);
    seek(target);
  });
  el("overlayToggle").onclick=()=>{
    if(jury&&!juryRevealed){juryRevealed=true;setOverlay(true);}
    else setOverlay(!overlay);
  };

  function resetVote(){
    for(const id of ["callReport","callHold"])el(id).setAttribute("aria-pressed","false");
    show("chapterStatus","");
  }
  function selectChapter(index){
    chapter=index;player.pause();resetVote();
    juryRevealed=false;setOverlay(false);
    chapters.forEach((button,position)=>button.setAttribute("aria-pressed",String(position===index)));
    const [tag,title,body]=narration[index];
    show("chapterTag",tag);show("chapterTitle",title);show("chapterBody",body);
    show("nextChapter",index===2?"Restart demo ↺":"Next chapter →");
    seek(track()?.checkpoints?.[index]??frameTime,false);
  }
  chapters.forEach((button,index)=>button.onclick=()=>selectChapter(index));
  el("nextChapter").onclick=()=>selectChapter((chapter+1)%3);
  el("juryToggle").onclick=()=>{
    jury=!jury;
    el("juryToggle").setAttribute("aria-pressed",String(jury));el("juryPanel").hidden=!jury;
    if(jury)selectChapter(0);else setOverlay(true);
  };
  function reveal(report){
    if(!frameRow)return;
    player.pause();
    const current=frameRow, reported=current.offset!=null;
    juryRevealed=true;setOverlay(true);
    el("callReport").setAttribute("aria-pressed",String(report));
    el("callHold").setAttribute("aria-pressed",String(!report));
    show("chapterStatus","Your call: "+(report?"report":"withhold")+". Model: "+
      (names[current.state]||current.state).toLowerCase()+(reported?" · "+offset(current.offset):" · no usable offset")+
      ". "+(report===reported?"Same decision.":"Different decision."));
  }
  el("callReport").onclick=()=>reveal(true);
  el("callHold").onclick=()=>reveal(false);
  el("fullscreen").onclick=async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else await el("demo").requestFullscreen();}
    catch(_){show("weatherNote","Full screen is unavailable in this window.");}
  };
  document.addEventListener("fullscreenchange",()=>show("fullscreen",document.fullscreenElement?"Exit full screen":"Full screen ↗"));

  let file, busy=false;
  const jobKey="meridian.black.job";
  const jobVideo=el("jobVideo");
  jobVideo.addEventListener("error",()=>{
    show("jobPlaybackError","This browser could not play the result. Use Video below to download it.");
    el("jobPlaybackError").hidden=false;
  });
  function uploadControls(){
    el("analyseButton").disabled=busy||!file||!info?.ffmpeg;
    el("sampleButton").disabled=busy||!info?.sample||!info?.ffmpeg;
    for(const id of ["upload","profile","policy"])el(id).disabled=busy;
  }
  function choose(newFile){
    file=newFile;
    show("uploadName",file?.name||"Drop a dashcam clip or browse");
    show("analysisStatus",file?"Ready to analyse this file.":"Choose a video to begin.");
    uploadControls();
  }
  el("upload").onchange=()=>choose(el("upload").files[0]);
  for(const type of ["dragover","dragleave","drop"])el("dropzone").addEventListener(type,event=>{
    event.preventDefault();
    el("dropzone").classList.toggle("dragging",type==="dragover"&&!busy);
    if(type==="drop"&&!busy&&event.dataTransfer.files.length)choose(event.dataTransfer.files[0]);
  });
  function submit(media,suffix){
    return new Promise((resolve,reject)=>{
      const transfer=new XMLHttpRequest();
      transfer.open("POST","/api/upload?"+new URLSearchParams({suffix,profile:el("profile").value,uncertainty:el("policy").value}));
      transfer.responseType="json";transfer.timeout=900000;
      transfer.upload.onprogress=event=>{
        if(event.lengthComputable){el("analysisProgress").value=100*event.loaded/event.total;show("analysisStatus","Receiving the video locally…");}
      };
      transfer.onload=()=>transfer.status===202?resolve(transfer.response.id):reject(Error(transfer.response?.error||"Upload failed."));
      transfer.onerror=transfer.ontimeout=()=>reject(Error("The server connection was interrupted."));
      transfer.send(media);
    });
  }
  async function jobResult(id,title){
    const root=`/api/job/${id}`;
    for(;;){
      const job=await request(root);
      if(job.state==="error")throw Error(job.error||"Processing failed.");
      if(job.state==="done"){
        const report=job.report, counts=report.status_counts;
        const absent=(counts.unavailable||0)+(counts.suppressed||0);
        const measured=counts.measured||0;
        const estimated=report.frames-absent-measured;
        show("jobFrames",number.format(report.frames));show("jobCoverage",number.format(report.tracked_coverage_pct)+"%");
        show("jobUncertain",number.format((counts.uncertain||0)+(counts.suppressed||0)));show("jobModel",report.detector);
        show("jobEvidence",absent===report.frames
          ?"No lane estimate in this clip. Try a forward-facing road video with visible lane markings. If you selected Withhold doubtful estimates, you can also try Flag doubtful estimates."
          :`${number.format(measured)} measured · ${number.format(estimated)} inferred or uncertain · ${number.format(absent)} without an overlay. Solid marks show measured boundaries; dashed marks indicate lower confidence.`);
        el("jobPlaybackError").hidden=true;
        jobVideo.src=el("jobMp4").href=root+"/video.mp4";el("jobCsv").href=root+"/input_frames.csv";el("jobJson").href=root+"/input_summary.json";
        el("jobOutput").hidden=false;
        show("analysisStatus",(absent===report.frames?"Analysis complete with no lane estimate":"Annotated video ready")+(title?": "+title:"."));
        if(title&&!el("analyse").hidden)el("jobOutput").scrollIntoView({block:"start"});
        return;
      }
      show("analysisStatus",job.state==="encoding"?"Preparing playable video…":`Analysing ${number.format(job.frames)} frames…`);
      await pause(650);
    }
  }
  async function analyse(useSample, restoreId=null) {
    if(busy||(!restoreId&&!useSample&&!file))return;
    busy=true;uploadControls();
    el("analysisProgress").hidden=false; el("analysisProgress").removeAttribute("value");
    jobVideo.pause();el("jobOutput").hidden=true;
    show("analysisStatus",useSample?"Loading the sample…":"Preparing upload…");
    try {
      if(restoreId){await jobResult(restoreId);return;}
      let media=file;
      if(useSample){
        const sample=await fetch("/sample.mp4");
        if(!sample.ok)throw Error("The sample is unavailable.");
        media=new File([await sample.blob()],"Meridian-sample.mp4");
      }
      const suffix=media.name.match(/\.(mp4|mov|avi|mkv|webm|m4v)$/i)?.[0]?.toLowerCase();
      if(!suffix||media.size===0||media.size>4*1024**3)throw Error("Choose a supported video between 1 byte and 4 GB.");
      const id=await submit(media,suffix);
      try { sessionStorage.setItem(jobKey,id); } catch (_) {}
      el("analysisProgress").removeAttribute("value");
      await jobResult(id,media.name);
    } catch(error){
      if(restoreId&&error.status===404){try{sessionStorage.removeItem(jobKey);}catch(_){}show("analysisStatus","Choose a video to begin.");}
      else show("analysisStatus",error.message);
    }
    finally{busy=false;el("analysisProgress").hidden=true;uploadControls();}
  }
  el("analyseButton").onclick=()=>analyse(false);
  el("sampleButton").onclick=()=>analyse(true);

  const liveVideo=el("liveVideo"), canvas=document.createElement("canvas"), pixels=canvas.getContext("2d");
  let streaming=false, liveController, webcam;
  const liveMessages={connecting:"Connecting to the roadside camera…",
    reconnecting:"Roadside camera is reconnecting.",
    view_changed:"No overlay: the camera view could not be registered.",
    geometry_only:"Map only: no paint could be verified in this frame."};
  function liveButtons(){
    el("publicStart").disabled=!info?.cameras?.length;
    el("webcamStart").disabled=!navigator.mediaDevices?.getUserMedia;
    el("liveStop").disabled=!streaming;
  }
  function resetLive(message){
    ++generation;liveController?.abort();streaming=false;
    webcam?.getTracks().forEach(item=>item.stop());webcam=null;
    liveVideo.pause();liveVideo.srcObject=null;
    for(const id of ["liveRaw","liveOutput"]){el(id).removeAttribute("src");el(id).hidden=true;}
    liveVideo.hidden=true;el("liveRawEmpty").hidden=false;el("liveOutputEmpty").hidden=false;
    show("liveRawEmpty","Waiting for a source");show("liveOutputEmpty","Waiting for a result");
    for(const id of ["liveState","liveOffset","liveMs"])show(id,"—");
    delete el("liveState").dataset.state;
    show("liveStatus",message);
    liveButtons();
  }
  function jpeg(id,encoded){
    el(id).src="data:image/jpeg;base64,"+encoded;
    el(id).hidden=false;
  }
  function stats(result){
    if(result.jpeg){jpeg("liveOutput",result.jpeg);el("liveOutputEmpty").hidden=true;}
    else{
      el("liveOutput").removeAttribute("src");el("liveOutput").hidden=true;
      show("liveOutputEmpty",result.state==="view_changed"?"Overlay withheld: view not registered":"No annotated result");
      el("liveOutputEmpty").hidden=false;
    }
    el("liveState").dataset.state=result.state||"";
    show("liveState",names[result.state]||result.state||"—");show("liveOffset",offset(result.offset));show("liveMs",result.ms==null?"—":result.ms+" ms");
  }
  function clearLatest(message){
    for(const id of ["liveRaw","liveOutput"]){el(id).removeAttribute("src");el(id).hidden=true;}
    show("liveRawEmpty",message);el("liveRawEmpty").hidden=false;
    show("liveOutputEmpty","Waiting for a fresh frame");el("liveOutputEmpty").hidden=false;
    for(const id of ["liveState","liveOffset","liveMs"])show(id,"—");
    delete el("liveState").dataset.state;
  }
  function asDataURL(blob){
    return new Promise((resolve,reject)=>{
      const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(blob);
    });
  }
  async function startLive(kind){
    resetLive("Connecting…");streaming=true;liveButtons();
    const id=generation, controller=new AbortController();
    liveController=controller;
    const token=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),byte=>byte.toString(16).padStart(2,"0")).join("");
    const headers={"X-Stream-Id":token()};
    const camera=el("camera").value;
    try{
      if(kind==="webcam"){
        const stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:"environment"},width:{ideal:960},height:{ideal:540}}});
        if(id!==generation){stream.getTracks().forEach(track=>track.stop());return;}
        webcam=stream;liveVideo.srcObject=stream;await liveVideo.play();
      }
      if(id!==generation)return;
      let sequence=0, sentTime=-1, published=performance.now();
      while(id===generation){
        const start=performance.now();
        try{
          if(kind==="public"){
            const reply=await request("/api/public?"+new URLSearchParams({camera,after:sequence}),{method:"POST",headers,signal:controller.signal});
            if(id!==generation)return;
            if(reply.source){sequence=reply.sequence;jpeg("liveRaw",reply.source);el("liveRawEmpty").hidden=true;published=performance.now();}
            if(reply.source)stats(reply.result||{state:"unavailable"});
            if(performance.now()-published>5000)clearLatest("Waiting for a fresh camera frame");
            const result=reply.result;
            const message=reply.model_error||liveMessages[result?.state]||
              (result?.mapped_boundaries?`${result.mapped_boundaries} mapped paths; paint detected on ${result.boundaries}.`:
              liveMessages[reply.state]||"Waiting for a fresh camera frame.");
            if(reply.source||reply.state!=="active"||performance.now()-published>5000)
              show("liveStatus",`${reply.camera}: ${message}`);
          }else if(liveVideo.readyState>=2&&Math.abs(liveVideo.currentTime-sentTime)>.025){
            sentTime=liveVideo.currentTime;
            const scale=Math.min(1,960/liveVideo.videoWidth,720/liveVideo.videoHeight);
            canvas.width=Math.round(liveVideo.videoWidth*scale);canvas.height=Math.round(liveVideo.videoHeight*scale);
            pixels.drawImage(liveVideo,0,0,canvas.width,canvas.height);
            const body=await new Promise(resolve=>canvas.toBlob(resolve,"image/jpeg",.93));
            if(!body)throw Error("Could not read the current camera frame.");
            const result=await request("/api/live",
              {method:"POST",headers:{...headers,"Content-Type":"image/jpeg"},body,signal:controller.signal});
            const raw=await asDataURL(body);
            if(id!==generation)return;
            el("liveRaw").src=raw;el("liveRaw").hidden=false;el("liveRawEmpty").hidden=true;
            published=performance.now();
            stats(result);
            show("liveStatus","Webcam: "+result.model);
          }
        }catch(error){
          if(id!==generation)return;
          if(performance.now()-published>4000)clearLatest("Waiting for a new result");
          show("liveStatus",error.status===409?"Video analysis is using the model. Retrying…":error.message);
        }
        await pause(Math.max(40,(kind==="public"?330:145)-(performance.now()-start)));
      }
    }catch(error){
      if(id!==generation)return;
      const webcamMessage={NotAllowedError:"Camera permission was not granted.",
        NotFoundError:"No webcam was found.",NotReadableError:"The webcam could not be started."};
      resetLive(kind==="webcam"?(webcamMessage[error.name]||error.message):error.message);
    }
  }
  el("publicStart").onclick=()=>startLive("public");
  el("webcamStart").onclick=()=>startLive("webcam");el("liveStop").onclick=()=>resetLive("Feed stopped.");
  addEventListener("pagehide",()=>resetLive("Feed stopped."));

  let auditRequest, curveRequest, boundaryRequest;
  function benchmark(){
    boundaryRequest ??= request("/api/boundary-audit").then(({aggregate,missing_prediction_penalty_px:penalty})=>{
      const {raw,live_precision:live,upload_stable:upload}=aggregate;
      show("boundaryStatus",`${raw.frames} cases: ${raw.mean_with_missing_px.toFixed(2)} px per frame, ${upload.mean_with_missing_px.toFixed(2)} px after upload processing, ${live.mean_with_missing_px.toFixed(2)} px in forward-camera tracking. Missing predictions count as ${penalty} px.`);
    }).catch(()=>{boundaryRequest=null;show("boundaryStatus","The boundary audit is not available.");});
    curveRequest ??= request("/api/curve-audit").then(data=>{
      const entries=Object.values(data.holdout).slice(0,2).map(split=>split.curves);
      const frames=entries.reduce((sum,entry)=>sum+entry.old.frames,0);
      const mean=version=>entries.reduce((sum,entry)=>sum+entry[version].mean_px*entry[version].frames,0)/frames;
      show("curveStatus",`Across ${frames} held-out OpenLane curve frames where both versions returned a pair, mean line error fell from ${number.format(mean("old"))} to ${number.format(mean("new"))} px. Fitted on ${data.fit_frames} labeled frames from OpenLane and VIL-100.`);
    }).catch(()=>{curveRequest=null;show("curveStatus","The curve audit is not available.");});
    auditRequest ??= request("/api/black-audit").then(data=>{
      const rows=Object.entries(data.test).map(([label,comparison])=>{
        const old=comparison.evidence, next=comparison.black, row=document.createElement("tr");
        const score="both_boundaries_within_25px_at_1280_pct";
        const format=(key,unit)=>`${number.format(old[key])}${unit} → ${number.format(next[key])}${unit}`;
        for(const value of [label,old.eligible_frames,format(score,"%"),format("mean_center_error_px_at_1280"," px"),format("mean_offset_error_percentage_points"," pp")])
          row.insertCell().textContent=value;
        return row;
      });
      el("auditRows").replaceChildren(...rows);
      show("auditEngine",profiles[data.recommended]||"Previous Evidence");
      show("auditStatus","Previous Evidence → Meridian Black. "+data.note);
    }).catch(()=>{auditRequest=null;show("auditStatus","The comparison report is not available.");});
  }
  function navigate(){
    const hash=location.hash.slice(1);
    const next=hash==="content"?route:(aliases[hash]||hash);
    const current=pages.includes(next)?next:"home";
    if(current===route)return;
    if(route==="live"&&streaming)resetLive("Feed stopped.");
    if(route==="demo"){
      stopDrive();player.pause();
      if(pendingSeek)pendingSeek.play=false;
      if(document.fullscreenElement===el("demo"))document.exitFullscreen().catch(()=>{});
    }
    if(route==="analyse")el("jobVideo").pause();
    route=current;
    for(const name of pages)el(name).hidden=name!==route;
    for(const link of document.querySelectorAll(".bar nav a")){
      if(link.hash==="#"+route)link.setAttribute("aria-current","page");else link.removeAttribute("aria-current");
    }
    document.title=(route==="home"?"Signal Studio":route==="demo"?"The Vanishing Lane":route[0].toUpperCase()+route.slice(1))+" — Meridian";
    window.scrollTo(0,0);
    if(route==="demo")prepareDemo();
    if(route==="results")benchmark();
    if(route==="home")schedule();
  }
  addEventListener("hashchange",navigate);navigate();
  try {const previous=sessionStorage.getItem(jobKey);if(previous)analyse(false,previous);}catch(_){}
  request("/api/info").then(data=>{
    info=data;el("systemStatus").classList.add("ready");
    el("systemStatus").querySelector("span").textContent="LOCAL / ONLINE";
    el("profile").options[0].textContent="Recommended: "+(profiles[info.recommended]||"Evidence");
    el("profile").options[1].disabled=!info.black;el("profile").options[2].disabled=!info.evidence;
    el("camera").replaceChildren(...(info.cameras?.length?info.cameras.map(item=>new Option(item.title,item.id)):[new Option("No cameras available")]));
    el("camera").disabled=!info.cameras?.length;
    uploadControls();liveButtons();
  }).catch(()=>{
    el("systemStatus").querySelector("span").textContent="SERVER UNAVAILABLE";
    show("analysisStatus","The local server is unavailable.");liveButtons();
  });
})();
