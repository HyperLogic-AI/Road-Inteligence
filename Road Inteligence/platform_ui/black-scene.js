(() => {
  "use strict";
  const colors = {measured:"#dfff6e", inferred:"#ffca9b", held:"#ffca9b", uncertain:"#ffca9b",
    suppressed:"#ff8298", unavailable:"#ff8298"};
  const clamp = (value,min,max) => Math.max(min,Math.min(max,value));

  function vehicleFaces(phase,steer) {
    const faces=[];
    const face=(points,fill,stroke)=>faces.push({points,fill,stroke});
    const ring=(width,bottom,front,rear)=>[[-width,bottom,rear],[width,bottom,rear],
      [width,bottom,front],[-width,bottom,front]];
    const connect=(lower,upper,tones)=>{
      for(let side=0;side<4;side++){
        const next=(side+1)%4;
        face([lower[side],lower[next],upper[next],upper[side]],tones[side],"#20211b");
      }
    };
    const skirt=ring(.96,.35,2.36,-2.25), shoulder=ring(1.04,1.02,2.27,-2.22);
    const hood=ring(.95,1.17,2.18,-2.17), sill=ring(.88,1.19,1.23,-2.03);
    const glass=ring(.77,1.73,.69,-1.70), roof=ring(.80,1.83,.78,-1.74);
    connect(skirt,shoulder,["#595a49","#858776","#555747","#757767"]);
    connect(shoulder,hood,["#a2a28d","#9d9e8b","#888974","#868775"]);
    face(hood,"#919480","#bec0a6");
    connect(sill,glass,["#242c2b","#374746","#45504b","#283536"]);
    connect(glass,roof,["#373c36","#575e51","#54584d","#51554a"]);
    face(roof,"#666d5e","#8d9781");
    face([[-.66,1.844,-1.59],[.66,1.844,-1.59],[.66,1.844,.62],[-.66,1.844,.62]],"#424b43","#798575");
    for(const side of [-1,1]){
      const trim=1.053*side;
      face([[trim,.84,-2.04],[trim,.84,1.92],[trim,.89,1.92],[trim,.89,-2.04]],"#babaa2");
      for(const depth of [-1.46,1.53]){
        const pose=([x,y,z])=>{
          if(depth<0)return [x,y,z];
          const hub=1.0*side, cosine=Math.cos(steer),sine=Math.sin(steer);
          return [hub+(x-hub)*cosine+(z-depth)*sine,y,depth+(z-depth)*cosine-(x-hub)*sine];
        };
        const wheel=(column,radius)=>Array.from({length:20},(_,index)=>{
          const angle=index*Math.PI/10;
          return pose([column*side,.41+Math.sin(angle)*radius,depth+Math.cos(angle)*radius]);
        });
        const inner=wheel(.91,.40), outer=wheel(1.13,.40);
        for(let segment=0;segment<20;segment++){
          const next=(segment+1)%20;
          face([inner[segment],outer[segment],outer[next],inner[next]],segment<10?"#272823":"#393b31");
        }
        face(outer,"#21221e","#626557");
        face(wheel(1.137,.27),"#878c7b","#a0a28e");
        face(wheel(1.143,.21),"#34372e");
        for(let spoke=0;spoke<6;spoke++){
          const angle=spoke*Math.PI/3+phase*.65;
          const point=(radius,delta)=>pose([1.15*side,.41+Math.sin(angle+delta)*radius,depth+Math.cos(angle+delta)*radius]);
          face([point(.055,-.25),point(.23,-.12),point(.23,.12),point(.055,.25)],"#aaad98");
        }
      }
      for(const depth of [-2.231,2.30]){
        const color=depth<0?"#fc765e":"#e7f0d5";
        face([[side*.72,.87,depth],[side*1.0,.87,depth],[side*1.0,.98,depth],[side*.72,.98,depth]],color);
      }
    }
    face([[-.24,.68,-2.254],[.24,.68,-2.254],[.24,.79,-2.254],[-.24,.79,-2.254]],"#d8dbad","#373c2b");
    return faces;
  }

  const atmosphere = {
    day:   ["#0e2525","#264642","#111b1e","#102026","#6dc9bf"],
    sunny: ["#322c1c","#58523b","#191c18","#202622","#efdba0"],
    night: ["#091117","#133640","#080e15","#12222d","#75dcf1"],
    rain:  ["#111d2d","#223f55","#0b121b","#142c3d","#88bee6"],
    snow:  ["#172737","#4a6375","#293642","#243846","#d2e8ff"],
    fog:   ["#1d2a2c","#415555","#121a20","#25373b","#bbc9bf"],
    studio:["#142920","#426654","#101718","#101e21","#85d7be"],
  };
  const cameraViews = {orbit:[.50,.55,11.8],chase:[.12,.36,10.4],map:[.02,1.22,15.2]};
  const neutralStates = new Set(["suppressed","unavailable","lost"]);
  const modulo = (value,divisor)=>((value%divisor)+divisor)%divisor;
  const blend=(from,to,amount)=>from+(to-from)*amount;
  const seeded=index=>modulo(Math.sin(index*127.1+311.7)*43758.5453,1);
  const distance=(vertical)=>5.2/(vertical-.52)-5.2/.38;

  function sample(boundary,vertical){
    for(let index=1;index<boundary.length;index++){
      const [previousX,previousY]=boundary[index-1], [currentX,currentY]=boundary[index];
      if(vertical>=previousY&&vertical<=currentY&&currentY>previousY)
        return blend(previousX,currentX,(vertical-previousY)/(currentY-previousY));
    }
    return null;
  }

  function laneGeometry(row){
    if(!row||neutralStates.has(row.state)||!Array.isArray(row.left)||!Array.isArray(row.right))return null;
    const atReference=[sample(row.left,.90),sample(row.right,.90)];
    if(atReference.some(value=>!Number.isFinite(value))||atReference[1]-atReference[0]<.07)return null;
    const width=clamp((atReference[1]-atReference[0])*9.6,2.4,5.6);
    const referenceCenter=(atReference[0]+atReference[1])*.5;
    const vehicleX=Number.isFinite(row.offset)?clamp(row.offset/100*width,-width*.66,width*.66):0;
    const pairs=[];
    for(let index=0;index<=24;index++){
      const vertical=.94-index*.014;
      const left=sample(row.left,vertical), right=sample(row.right,vertical);
      if(left===null||right===null||right-left<.013)continue;
      const depth=distance(vertical);
      const scale=(depth+5.2/.38)*width/((atReference[1]-atReference[0])*5.2/.38);
      const center=clamp(((left+right)*.5-.5)*scale-(referenceCenter-.5)*width/(atReference[1]-atReference[0]),-14,14);
      const half=clamp((right-left)*scale*.5,width*.25,width*.72);
      pairs.push({depth,center,half});
    }
    if(pairs.length<3)return null;
    const centerAt=depth=>sampleDepth(pairs,depth,"center");
    const steer=clamp(Math.atan2(centerAt(4.4)-centerAt(.25),4.15),-.48,.48);
    return {
      width,vehicleX,centerAt,steer,
      heading:clamp(Math.atan2(centerAt(1.6)-centerAt(-1),2.6),-.34,.34),
      rails:[-1,1].map(side=>pairs.map(({center,half,depth})=>[center+side*half,.046,depth])),
      limit:pairs.at(-1).depth,
    };
  }

  function sampleDepth(points,depth,property){
    if(depth<=points[0].depth)return points[0][property];
    for(let index=1;index<points.length;index++){
      const previous=points[index-1],current=points[index];
      if(depth<=current.depth)return blend(previous[property],current[property],(depth-previous.depth)/(current.depth-previous.depth));
    }
    const end=points.at(-1),before=points.at(-2);
    const tangent=clamp((end[property]-before[property])/(end.depth-before.depth),-.22,.22);
    return property==="center"?end.center+tangent*Math.min(depth-end.depth,12):end[property];
  }

  window.createBlackScene = canvas => {
    const ctx=canvas.getContext("2d",{alpha:false});
    const {width,height}=canvas, unit=Math.min(width,height)/520;
    const laneCache=new WeakMap();
    let car, insertCar;
    try{car=window.makeCoachwork(width,height)}catch(_){}
    function composite(footage,row,timestamp,condition){
      const ready=footage?.readyState>=2&&footage.videoWidth&&footage.videoHeight;
      ctx.fillStyle="#090c10";ctx.fillRect(0,0,width,height);
      if(!ready)return;
      const factor=Math.min(width/footage.videoWidth,height/footage.videoHeight);
      const videoWidth=footage.videoWidth*factor,videoHeight=footage.videoHeight*factor;
      const left=(width-videoWidth)/2,top=(height-videoHeight)/2;
      ctx.drawImage(footage,left,top,videoWidth,videoHeight);
      if(!row?.left?.length||!row.right?.length||neutralStates.has(row.state))return;
      const first=Math.max(row.left[0][1],row.right[0][1]);
      const last=Math.min(row.left.at(-1)[1],row.right.at(-1)[1]);
      if(last-first<.095)return;
      const midpoint=(vertical)=>{
        const lower=sample(row.left,vertical),upper=sample(row.right,vertical);
        return Number.isFinite(lower)&&Number.isFinite(upper)&&upper>lower?[(lower+upper)/2,upper-lower]:null;
      };
      ctx.save();
      ctx.lineWidth=2*unit;ctx.lineJoin="round";ctx.lineCap="round";
      ctx.setLineDash([6*unit,5*unit]);ctx.strokeStyle="#d8ff86b8";
      ctx.beginPath();
      for(let index=0;index<=18;index++){
        const vertical=blend(first,last,index/18),point=midpoint(vertical);
        if(point)ctx[index?"lineTo":"moveTo"](left+point[0]*videoWidth,top+vertical*videoHeight);
      }
      ctx.stroke();ctx.setLineDash([]);
      const station=clamp(.794+(last-.91)*.24,first+.043,last-.022);
      const near=midpoint(station),far=midpoint(station-.038);
      if(near&&far&&near[1]>.065){
        const column=left+near[0]*videoWidth, vertical=top+station*videoHeight;
        const laneWidth=near[1]*videoWidth;
        const heading=clamp(Math.atan2((far[0]-near[0])*videoWidth,.038*videoHeight)*.85,-.83,.83);
        const spriteSize=clamp(laneWidth*1.3,24,videoWidth*.33);
        ctx.fillStyle="#03050985";ctx.beginPath();ctx.ellipse(column,vertical,laneWidth*.26,laneWidth*.064,0,0,2*Math.PI);ctx.fill();
        try{insertCar??=window.makeCoachwork(480,480)}catch(_){}
        const sprite=insertCar?.(Math.cos(heading),Math.sin(heading),.974,.225,timestamp*2.9,
                                 {focalX:2.55,focalY:2.55,cameraDepth:10.3,steer:heading*.75});
        if(sprite){
          ctx.filter=condition==="night"?"brightness(.66) saturate(.72)":condition==="fog"?"brightness(.91) contrast(.76)":"brightness(.81)";
          ctx.drawImage(sprite,column-spriteSize*.51,vertical-spriteSize*.77,spriteSize,spriteSize);
        }else{
          ctx.fillStyle="#a9b8ba";ctx.strokeStyle="#1e292d";
          ctx.beginPath();ctx.moveTo(column-laneWidth*.22,vertical);ctx.lineTo(column+laneWidth*.22,vertical);
          ctx.lineTo(column+laneWidth*.14,vertical-laneWidth*.24);ctx.lineTo(column-laneWidth*.14,vertical-laneWidth*.24);
          ctx.closePath();ctx.fill();ctx.stroke();
        }
      }
      ctx.restore();
    }
    return ({yaw,tilt,phase=0,row,concept=false,time,condition="day",reveal=true,moving=true,reducedMotion=false,view="orbit",footage}={})=>{
      const timestamp=Number.isFinite(time)?Math.max(0,time):Math.max(0,phase/11);
      if(view==="footage"){composite(footage,reveal?row:null,timestamp,condition);return;}
      const [defaultYaw,defaultTilt,cameraDepth]=cameraViews[view]||cameraViews.orbit;
      const angle=Number.isFinite(yaw)?yaw:defaultYaw;
      const elevation=Number.isFinite(tilt)?clamp(tilt,.23,1.28):defaultTilt;
      const cosine=Math.cos(angle),sine=Math.sin(angle),up=Math.sin(elevation),horizon=Math.cos(elevation);
      const focal=Math.min(width*(concept?1.11:1.04),height*1.72), originX=width*.51, originY=height*.73;
      const travel=timestamp*9.6, decorated=!reducedMotion;
      const weather=concept?"studio":(Object.hasOwn(atmosphere,condition)?condition:"day");
      const [sky,fog,asphalt,ground,light]=atmosphere[weather];
      if(row&&typeof row==="object"&&!laneCache.has(row))laneCache.set(row,laneGeometry(row));
      const geometry=reveal&&row?laneCache.get(row):null;
      const accent=concept?colors.measured:(geometry?colors[row.state]||colors.inferred:light);
      const cameraDepthOf=([column,altitude,depth])=>cameraDepth+horizon*(depth*cosine-column*sine)-up*altitude;
      const project=([column,altitude,depth])=>{
        const displaced=depth*cosine-column*sine;
        const zoom=focal/Math.max(2.8,cameraDepth+horizon*displaced-up*altitude);
        return [originX+(column*cosine+depth*sine)*zoom,originY-(altitude*horizon+displaced*up)*zoom];
      };
      function path(points,stroke,fill,lineWidth=1){
        if(!points.length)return;
        ctx.beginPath();
        points.forEach((point,index)=>ctx[index?"lineTo":"moveTo"](...project(point)));
        if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
        if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=lineWidth*unit;ctx.stroke()}
      }
      const lightX=clamp(width*(.53+Math.sin(angle)*.39),width*.08,width*.93);
      const skyGradient=ctx.createLinearGradient(0,0,0,height);
      skyGradient.addColorStop(0,"#070b0d");skyGradient.addColorStop(.44,sky);skyGradient.addColorStop(1,"#060a0b");
      ctx.fillStyle=skyGradient;ctx.fillRect(0,0,width,height);
      const skyGlow=ctx.createRadialGradient(lightX,height*.24,0,lightX,height*.29,width*.66);
      skyGlow.addColorStop(0,fog+"cf");skyGlow.addColorStop(.42,sky+"35");skyGlow.addColorStop(1,sky+"00");
      ctx.fillStyle=skyGlow;ctx.fillRect(0,0,width,height);
      const bodyLight=ctx.createRadialGradient(lightX,height*.23,0,lightX,height*.23,width*.28);
      bodyLight.addColorStop(0,light+(weather==="sunny"?"5c":"29"));bodyLight.addColorStop(1,light+"00");
      ctx.fillStyle=bodyLight;ctx.fillRect(0,0,width,height*.56);
      if(weather==="sunny"||weather==="studio"||weather==="night"){
        ctx.beginPath();ctx.arc(lightX,height*.235,height*(weather==="sunny"?.037:.022),0,2*Math.PI);
        ctx.fillStyle=light+(weather==="sunny"?"bf":"36");ctx.fill();
      }
      const poseDrift=decorated?Math.sin(timestamp*.66+.2)*.48:0;
      const bend=depth=>concept?Math.sin(depth*.073+timestamp*.26)*2.2-Math.sin(timestamp*.26)*2.2:geometry?.centerAt(depth)||0;
      const roadHalf=concept?4.85:Math.max(4.6,(geometry?.width||3.8)*1.19);
      const rightmost=concept?68:geometry?.limit??-6.8;
      const depths=Array.from({length:29},(_,index)=>-6.8+(rightmost+6.8)*index/28);
      const rail=(offset,altitude=.02)=>depths.map(depth=>[bend(depth)+offset,altitude,depth]);
      const land=ctx.createLinearGradient(0,height*.18,0,height*.8);
      land.addColorStop(0,fog+"bb");land.addColorStop(.56,ground);land.addColorStop(1,"#080d10");
      path([[-92,0,-8],[92,0,-8],[92,0,180],[-92,0,180]],null,land);
      for(let column=-46;column<=46;column+=3)path([[column,0,-8],[column,0,113]],light+"22",null,.8);
      for(let index=-6;index<94;index+=3){
        const depth=index-modulo(travel,3);
        path([[-45,.008,depth],[45,.008,depth]],light+(index<33?"1d":"12"),null,.8);
      }
      const tar=ctx.createLinearGradient(0,height*.2,0,height);
      tar.addColorStop(0,fog);tar.addColorStop(.36,asphalt);tar.addColorStop(1,"#0a0c0e");
      if(geometry||concept){
        path([...rail(-roadHalf-.55),...rail(roadHalf+.55).reverse()],null,ground);
        path([...rail(-roadHalf),...rail(roadHalf).reverse()],null,tar);
      }
      ctx.lineCap="round";ctx.lineJoin="round";
      for(const side of (geometry||concept?[-1,1]:[])){
        path(rail(side*(roadHalf+.48)),light+"57",null,1.25);
        path(rail(side*(roadHalf-.15)),light+"29",null,.85);
      }
      if(weather==="rain"||weather==="snow"){
        for(let index=0;index<25;index++){
          const depth=modulo(index*3.7-travel,89)-7;
          if(depth>rightmost)continue;
          const x=(seeded(index+21)-.5)*(roadHalf-.8)*2;
          const start=bend(depth)+x, length=.1+seeded(index+122)*1.8;
          path([[start,.036,depth],[start+length,.036,depth+.12]],light+(weather==="rain"?"37":"44"),null,1.15);
        }
      }
      for(let index=9;index>=0;index--){
        const depth=modulo(index*8.1-travel,81)-5.9;
        if(depth>rightmost)continue;
        for(const side of [-1,1]){
          const edge=side*(roadHalf+.7)+bend(depth), marker=.37+Math.max(depth,0)*.003;
          path([[edge,0,depth],[edge,marker,depth]],light+"82",null,1.4);
          path([[edge-.09,marker,depth],[edge+.09,marker,depth]],light+"b2",null,2.15);
          if(index%3||depth<2)continue;
          const base=edge+side*2.65;
          path([[base,0,depth],[base,3.25,depth],[base-side*.95,3.25,depth]],light+"43",null,1.2);
          path([[base-side*.94,3.25,depth],[base-side*1.18,3.25,depth]],light+"bf",null,2);
        }
      }
      const lanes=concept?[-1.9,1.9].map(offset=>rail(offset,.045)):geometry?.rails;
      if(lanes){
        const laneFill=ctx.createLinearGradient(0,height*.28,0,height*.88);
        laneFill.addColorStop(0,accent+"05");laneFill.addColorStop(.72,accent+"19");laneFill.addColorStop(1,accent+"2c");
        path([...lanes[0],...lanes[1].slice().reverse()],null,laneFill);
        const measured=concept||row.state==="measured";
        ctx.setLineDash(measured?[]:[7*unit,7*unit]);
        lanes.forEach(points=>path(points,accent+"23",null,measured?10:6));
        lanes.forEach(points=>path(points,accent+"6b",null,measured?4.5:2.8));
        lanes.forEach(points=>path(points,accent,null,measured?2.1:1.7));
        ctx.setLineDash([]);
        for(let index=0;index<25;index++){
          const depth=modulo(index*3.2-travel,80)-1.2;
          if(depth+1.1>(concept?72:geometry.limit))continue;
          path([[bend(depth),.057,depth],[bend(depth+1.1),.057,depth+1.1]],accent+"96",null,1.75);
        }
        const scan=1+modulo(travel,concept?30:Math.max(3,geometry.limit-1.4));
        if(decorated&&moving){
          const center=bend(scan);
          const half=concept?1.9:geometry.width*.31;
          path([[center-half,.07,scan],[center+half,.07,scan]],accent+"67",null,2.3);
        }
      }
      const x=concept?poseDrift:(geometry?.vehicleX||0);
      const heading=concept?Math.atan2(bend(4)-bend(0),4):(geometry?.heading||0);
      const steer=concept?heading:(geometry?.steer||0);
      const lift=decorated?Math.sin(travel*.9)*.023:0;
      const lean=decorated?clamp(steer*.11,-.05,.05):0;
      const z=concept&&decorated?Math.sin(timestamp*.53)*.44:0;
      const wheelSpin=timestamp*2.9;
      const rotate=(column,depth,rotation)=>[column*Math.cos(rotation)+depth*Math.sin(rotation),depth*Math.cos(rotation)-column*Math.sin(rotation)];
      const carPoint=([column,altitude,depth])=>{
        const [side,forward]=rotate(column,depth,heading);
        return [x+side,altitude*Math.cos(lean)+column*Math.sin(lean)+lift,z+forward];
      };
      const surface=([column,depth])=>{
        const [side,forward]=rotate(column,depth,heading);
        return [x+side,.062,z+forward];
      };
      const shadowPoints=(across,along)=>Array.from({length:24},(_,index)=>{
        const angle=index*Math.PI/12;return surface([across*Math.cos(angle),along*Math.sin(angle)]);
      });
      path(shadowPoints(1.72,3.1),null,"#03060766");
      path(shadowPoints(1.38,2.65),null,"#030506bd");
      if(weather==="night"||weather==="rain"||weather==="studio"){
        const beam=ctx.createLinearGradient(...project(surface([0,7.6])),...project(surface([0,2.05])));
        beam.addColorStop(0,light+"00");beam.addColorStop(1,light+"4e");
        for(const side of [-1,1])path([[side*.36,2.12],[side*.84,2.12],[side*2.3,9.1],[side*.15,9.1]].map(surface),null,beam);
      }
      if(geometry&&Number.isFinite(row.offset)&&Math.abs(x)>.10){
        path([[0,.069,-2.82],[x,.069,-2.82]],accent+"ba",null,1.65);
        path([[0,.069,-3.03],[0,.069,-2.6]],accent+"96",null,1.3);
        path([[x,.069,-3.03],[x,.069,-2.6]],accent+"dd",null,1.3);
      }
      const token=car?.(cosine,sine,horizon,up,wheelSpin,{x,z,heading,steer,lift,lean,focalX:focal*2/width,focalY:focal*2/height,cameraDepth});
      if(token)ctx.drawImage(token,0,0,width,height);
      else{
        const depthOf=points=>points.reduce((sum,point)=>sum+cameraDepthOf(point),0)/points.length;
        vehicleFaces(wheelSpin,steer).map(face=>({...face,points:face.points.map(carPoint)}))
          .sort((first,last)=>depthOf(last.points)-depthOf(first.points))
          .forEach(({points,fill,stroke})=>path(points,stroke,fill));
      }
      if(weather==="rain"||weather==="snow"){
        const rain=weather==="rain";
        ctx.beginPath();
        for(let index=0;index<(rain?75:50);index++){
          const speed=rain?.91+seeded(index+55)*.8:.09+seeded(index+55)*.14;
          const drift=decorated?timestamp:0;
          const x=modulo(seeded(index+341)+drift*(rain?.22:.035),1.08)*width;
          const y=modulo(seeded(index+89)+drift*speed,1.09)*height;
          if(rain){ctx.moveTo(x,y);ctx.lineTo(x-6*unit,y-14*unit)}
          else{ctx.moveTo(x+1.3*unit,y);ctx.arc(x,y,(.62+seeded(index+51)*.66)*unit,0,2*Math.PI)}
        }
        ctx.lineWidth=unit;ctx.strokeStyle=light+"58";ctx.fillStyle=light+"a3";
        if(rain)ctx.stroke();else ctx.fill();
      }
      const rim=ctx.createRadialGradient(width*.51,height*.57,height*.34,width*.51,height*.55,width*.61);
      rim.addColorStop(0,"#03050600");rim.addColorStop(1,"#03050694");
      ctx.fillStyle=rim;ctx.fillRect(0,0,width,height);
      if(weather==="fog"){
        const mist=ctx.createLinearGradient(0,height*.2,0,height*.75);
        mist.addColorStop(0,fog+"00");mist.addColorStop(.28,fog+"91");mist.addColorStop(1,fog+"00");
        ctx.fillStyle=mist;ctx.fillRect(0,0,width,height*.79);
      }
    };
  };
})();
