// Procedural SUV for the replay. All dimensions and detail geometry are local.
window.makeCoachwork=function(width,height,chase=false){
 const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
 const gl=canvas.getContext('webgl',{alpha:true,antialias:true,premultipliedAlpha:false});if(!gl)return null;
 const vs=chase?`attribute vec3 p,n,col;attribute float mat;uniform vec2 rot;varying vec3 P,N,C;varying float M;void main(){P=p;N=n;C=col;M=mat;float z=p.z-1.5,d=z*rot.x-p.x*rot.y,s=p.x*rot.x+z*rot.y,D=8.+d;gl_Position=vec4(s*3.25,(p.y-2.7)*5.2+1.02*D,D-2.,D);}`:`attribute vec3 p,n,col;attribute float mat;uniform vec2 rot,tilt;varying vec3 P,N,C;varying float M;void main(){P=p;N=n;C=col;M=mat;float z=p.z-2.6,d=z*rot.x-p.x*rot.y,s=p.x*rot.x+z*rot.y,D=12.+tilt.x*d-tilt.y*p.y;gl_Position=vec4(.02*D+s*880./360.,-.36*D+(tilt.x*p.y+tilt.y*d)*880./250.,D-2.,D);}`;
 const fs=`
 precision highp float;
 varying vec3 P,N,C;
 varying float M;
 uniform vec2 rot,tilt;
 void main(){
   if(M>4.5&&M<5.5&&abs(P.x)>.68&&P.y<1.0){
     vec2 arch=vec2(min(abs(P.z+.04),abs(P.z-3.06)),max(P.y-.465,0.));
     if(length(arch)<.496)discard;
   }
   vec3 normal=normalize(N+vec3(0.,.00001,0.));
   vec3 eye=normalize(vec3(12.*tilt.x*rot.y,12.*tilt.y,2.6-12.*tilt.x*rot.x)-P);
   vec3 reflection=reflect(-eye,normal);
   float key=max(dot(normal,normalize(vec3(-.52,.86,-.35))),0.);
   float fill=max(dot(normal,normalize(vec3(.58,.48,-.61))),0.);
   float back=max(dot(normal,normalize(vec3(.25,.65,.71))),0.);
   float sky=smoothstep(-.25,.7,reflection.y);
   float band=(reflection.y-.18+.065*sin(reflection.z*4.+reflection.x*2.))/.13;
   float strip=exp(-band*band);
   float fresnel=pow(1.-max(dot(normal,eye),0.),3.);
   float shine=M<.5?.1:(M<1.5?.75:(M<2.5?.98:.44));
   vec3 environment=mix(vec3(.12,.18,.19),vec3(.71,.83,.91),sky)+strip*.26;
   vec3 rgb=C*(.57+.43*key+.35*fill+.23*back)+shine*(environment*(.22+.34*fresnel)+strip*.16);
   if(M>.5&&M<1.5){
     float horizon=smoothstep(-.16,.24,reflection.y+.055*sin(8.*reflection.x+4.*reflection.z));
     rgb=mix(vec3(.039,.085,.100),vec3(.27,.42,.49),horizon)+strip*.15+fresnel*.10;
   }
   if(M>4.5)rgb+=vec3(.12,.15,.16)*strip;
   if(M>3.5&&M<4.5)rgb=C;
   if(M>5.5){
     rgb=mix(vec3(.043,.084,.103),environment,.31+.13*fresnel)+strip*.16;
     float privacy=mix(.55,.42,smoothstep(.45,.85,normal.z));
     gl_FragColor=vec4(rgb,privacy+.20*fresnel);
     return;
   }
   gl_FragColor=vec4(rgb,1.);
 }`;
 const vertex=vs.replace('void main(){P=p;N=n;C=col;M=mat;',`uniform vec3 axle,pose,projection;uniform vec2 travel,steering;
 void main(){
   vec3 pos=p,normal=n;
   if(axle.x>.5){
     float cosine=cos(axle.y),sine=sin(axle.y);
     mat2 roll=mat2(cosine,-sine,sine,cosine);
     vec2 hub=vec2(.465,axle.z);
     pos.yz=hub+roll*(pos.yz-hub);
     normal.yz=roll*normal.yz;
     if(axle.z>1.){
       float cosine=cos(steering.x),sine=sin(steering.x);
       mat2 turn=mat2(cosine,-sine,sine,cosine);
       vec2 pivot=vec2(.94*steering.y,axle.z);
       pos.xz=pivot+turn*(pos.xz-pivot);
       normal.xz=turn*normal.xz;
     }
   }
   P=p; N=normal; C=col; M=mat;
   if(projection.z>0.){
     float cosine=cos(pose.y),sine=sin(pose.y);
     vec2 position=mat2(cosine,-sine,sine,cosine)*vec2(pos.x,pos.z-1.52)+vec2(pose.x,travel.x);
     float altitude=pos.y*cos(travel.y)+pos.x*sin(travel.y)+pose.z;
     float forward=position.y*rot.x-position.x*rot.y,side=position.x*rot.x+position.y*rot.y,depth=projection.z+tilt.x*forward-tilt.y*altitude;
     gl_Position=vec4(.02*depth+side*projection.x,-.46*depth+(tilt.x*altitude+tilt.y*forward)*projection.y,depth-2.,depth);
     return;
   }`).replace(/float z=p\.z/g,'float z=pos.z').replace(/d=z\*rot\.x-p\.x/g,'d=z*rot.x-pos.x').replace(/s=p\.x\*rot\.x/g,'s=pos.x*rot.x').replace(/tilt\.y\*p\.y/g,'tilt.y*pos.y').replace(/tilt\.x\*p\.y/g,'tilt.x*pos.y').replace(/\(p\.y-2\.7\)/g,'(pos.y-2.7)');
 function shader(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}const prog=gl.createProgram();gl.attachShader(prog,shader(gl.VERTEX_SHADER,vertex));gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error('Vehicle shader link');gl.useProgram(prog);
 const v=[],sub=(a,b)=>a.map((x,i)=>x-b[i]),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],unit=a=>a.map(x=>x/(Math.hypot(...a)||1));function face(points,col,m,norm){const n=unit(cross(sub(points[1],points[0]),sub(points[2],points[0])));for(let i=1;i<points.length-1;i++)for(let j of [0,i,i+1])v.push(...points[j],...(norm?norm[j]:n),...col,m)}
 const wheels=[]; const paint=[.60,.66,.69],trim=[.09,.12,.14],roof=[.095,.132,.15],glass=[.025,.068,.082],alloy=[.59,.67,.73],tire=[.067,.071,.074],black=[.031,.04,.041];
 // Rounded horizontal sections; interpolate normals across shoulder and corner radii.
 function shell(rows,col,m){const rings=rows.map(([y,w,a,b,r])=>{const p=[];for(let k=0;k<4;k++)for(let j=0;j<=8;j++){let t=(k+j/8)*Math.PI/2;p.push([(k===0||k===3?w-r:r-w)+r*Math.cos(t),y,(k<2?b-r:a+r)+r*Math.sin(t)])}return p});let count=rings[0].length;const normals=rings.map((p,i)=>p.map((pt,j)=>unit(cross(sub(rings[Math.min(i+1,rings.length-1)][j],rings[Math.max(i-1,0)][j]),sub(p[(j+1)%count],p[(j+count-1)%count])))));for(let i=0;i<rings.length-1;i++)for(let j=0;j<count;j++){let k=(j+1)%count;let idx=[[i,j],[i+1,j],[i+1,k],[i,k]];face(idx.map(([a,b])=>rings[a][b]),col,m,idx.map(([a,b])=>normals[a][b]))}let top=rings.at(-1);face(top,col,m,top.map(()=>[0,1,0]))}
 shell([[.28,.87,-.95,3.96,.23],[.35,.965,-1,4,.21],[.57,.99,-1.02,4.04,.20]],trim,5);
 shell([[.44,.96,-.99,4.01,.2],[.52,.99,-1.02,4.04,.20],[.77,1.015,-1.03,4.06,.19],[1.12,1.026,-1.03,4.04,.175],[1.21,1.01,-1.01,4.01,.18],[1.26,.978,-.985,3.96,.19],[1.285,.90,-.94,3.90,.20]],paint,5);
 const glazingStart=v.length/10;shell([[1.28,.97,-.965,3.04,.16],[1.32,.965,-.956,3.0,.16],[1.81,.871,-.80,2.32,.14]],glass,6);const glazingEnd=v.length/10;
 shell([[1.805,.89,-.86,2.36,.145],[1.845,.915,-.90,2.37,.15],[1.898,.87,-.85,2.32,.16],[1.92,.80,-.79,2.25,.18]],roof,3);
 shell([[1.921,.72,-.52,2.04,.13],[1.928,.715,-.51,2.03,.13]],glass,1);
 for(let s of [-1,1]){function side(pts,c,m){face(pts.map(([x,y,z])=>[s*x,y,z]),c,m,pts.map(()=>[s,0,0]))}for(let z of [-.45,.65,1.74])side([[.968,1.324,z],[.874,1.804,z-.065],[.874,1.804,z+.018],[.968,1.324,z+.09]],black,1);
 for(let z of [.46,1.68,2.68]){side([[1.004,.56,z],[1.027,1.12,z+.033],[1.012,1.217,z+.028],[1.012,1.217,z+.04],[1.028,1.12,z+.045],[1.004,.56,z+.013]],trim,0);if(z<2)side([[1.025,1.145,z+.10],[1.025,1.168,z+.1],[1.025,1.168,z+.29],[1.025,1.145,z+.29]],trim,2)}
 side([[.988,.53,.49],[.988,.55,.49],[.988,.55,2.55],[.988,.53,2.55]],alloy,2);
 for(let z of [-.04,3.06]){const first=v.length/10;const wheel=(x,r,t)=>[s*x,.465+r*Math.sin(t),z+r*Math.cos(t)];const layers=[[.74,.38],[.78,.45],[.82,.464],[.98,.464],[1.002,.445],[1.012,.383],[1.013,.327],[1.015,.31],[1.001,.28]];for(let j=0;j<layers.length-1;j++)for(let i=0;i<64;i++){const a=i*Math.PI/32,b=(i+1)*Math.PI/32;let p=[wheel(...layers[j],a),wheel(...layers[j+1],a),wheel(...layers[j+1],b),wheel(...layers[j],b)];let n=[a,a,b,b].map(t=>j<4?[s*.18,Math.sin(t),Math.cos(t)]:[s,0,0]);face(p,j<6?tire:alloy,j<6?0:2,n)}face(Array.from({length:48},(_,i)=>wheel(.982,.303,i*Math.PI/24)),trim,0,Array(48).fill([s,0,0]));for(let i=0;i<10;i++){let a=i*Math.PI/5;side([[1.018,.465+.075*Math.sin(a),z+.075*Math.cos(a)],[1.019,.465+.309*Math.sin(a+.065),z+.309*Math.cos(a+.065)],[1.019,.465+.309*Math.sin(a+.21),z+.309*Math.cos(a+.21)],[1.018,.465+.075*Math.sin(a+.5),z+.075*Math.cos(a+.5)]],alloy,2)}face(Array.from({length:24},(_,i)=>wheel(1.022,.08,i*Math.PI/12)),alloy,2,Array(24).fill([s,0,0]));
 // A valve stem and inset lug heads break radial symmetry as the wheel rolls.
 for(let j=0;j<5;j++){const a=j*Math.PI*.4;const pts=Array.from({length:6},(_,k)=>[s*1.029,.465+.056*Math.sin(a)+.011*Math.sin(k*Math.PI/3),z+.056*Math.cos(a)+.011*Math.cos(k*Math.PI/3)]);face(pts,trim,2,pts.map(()=>[s,0,0]))}
 for(let j=0;j<64;j++){const a=j*Math.PI/32;for(let k=0;k<3;k++){const x=.814+k*.058,t=a+(k%2)*.035;face([wheel(x,.466,t),wheel(x+.048,.466,t+.028),wheel(x+.048,.466,t+.067),wheel(x,.466,t+.039)],[.103,.109,.108],0)}}for(let j=0;j<48;j++){const a=j*Math.PI/24;face([wheel(1.004,.434,a),wheel(1.008,.41,a+.016),wheel(1.008,.41,a+.035),wheel(1.004,.434,a+.022)],black,0,Array(4).fill([s,0,0]))}face([wheel(1.022,.266,.4),wheel(1.022,.30,.39),wheel(1.022,.30,.43),wheel(1.022,.266,.45)],black,0);wheels.push([first,v.length/10,z])}
 // Mirror housing, with depth on both exterior faces.
 for(let i=0;i<12;i++)for(let j=0;j<8;j++){let coords=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]].map(([a,b])=>{let t=a*Math.PI/6,u=(b/8-.5)*Math.PI;return [s*Math.cos(t)*Math.cos(u),Math.sin(u),Math.sin(t)*Math.cos(u)]});face(coords.map(([x,y,z])=>[s*1.03+.17*x,1.36+.077*y,2.68+.14*z]),j<4?trim:paint,3,coords)}}
 function panel(z,x,y,X,Y,c,m){face([[x,y,z],[X,y,z],[X,Y,z],[x,Y,z]],c,m,Array(4).fill([0,0,Math.sign(z)]))}panel(4.064,-.61,.866,.61,1.132,trim,0);for(let i=0;i<5;i++)panel(4.067,-.60,.882+i*.054,.60,.892+i*.054,alloy,2);panel(4.062,-.65,.52,.65,.69,black,0);for(let s of [-1,1]){panel(4.059,s*.6,1.016,s*.89,1.148,black,1);panel(4.062,s*.60,1.116,s*.89,1.136,[.91,.96,.92],4);panel(-1.038,s*.783,.70,s*.855,1.215,black,1);panel(-1.041,s*.81,.738,s*.833,1.178,[.96,.22,.16],4)}panel(-1.036,-.79,1.075,.79,1.17,trim,1);panel(-1.036,-.22,.68,.22,.806,[.81,.76,.58],3);
 panel(-1.044,-.79,1.112,.79,1.135,[.99,.20,.14],4);
 // Vented brake rotors behind the alloy spokes, with a fixed calliper on each hub.
 for(const s of [-1,1])for(const z of [-.04,3.06]){const normal=[s,0,0];function rotor(x,y,zz,r,col,m,num){const pts=Array.from({length:num},(_,i)=>[s*x,y+r*Math.sin(i*2*Math.PI/num),zz+r*Math.cos(i*2*Math.PI/num)]);face(pts,col,m,pts.map(()=>normal))}const rotorStart=v.length/10;rotor(.987,.465,z,.246,[.30,.32,.33],2,40);for(let j=0;j<20;j++){const a=j*Math.PI/10;rotor(.989,.465+.208*Math.sin(a),z+.208*Math.cos(a),.009,black,0,6)}wheels.push([rotorStart,v.length/10,z]);face([[s*.994,.42,z-.247],[s*.994,.538,z-.236],[s*.994,.553,z-.18],[s*.994,.415,z-.184]],[.24,.21,.18],3,Array(4).fill(normal))}
 for(const {p,c,m,n} of window.coachDetails||[]){const col=[1,3,5].map(i=>parseInt(c.slice(i,i+2),16)/255);face(p,col,m,p.map(()=>n))}
 // Cabin solids remain behind the glazing in the depth buffer. Bevelled leather seats and dashboard.
 function cushion(x,y,z,w,h,d,col,rake=0){const rings=[[0,.84],[.13,1],[.83,1],[1,.84]].map(([t,r])=>Array.from({length:24},(_,j)=>{const a=j*Math.PI/12,curve=n=>Math.sign(n)*Math.pow(Math.abs(n),.3);return [x+w*r*curve(Math.cos(a)),y+t*h,z+rake*t+d*r*curve(Math.sin(a))]}));for(let k=0;k<3;k++)for(let j=0;j<24;j++){const i=(j+1)%24;face([rings[k][j],rings[k+1][j],rings[k+1][i],rings[k][i]],col,3)}face(rings[3],col,3,rings[3].map(()=>[0,1,0]))}
 const hide=[.49,.35,.24],piping=[.64,.49,.34];for(const z of [.25,1.57])for(const x of [-.46,.46]){cushion(x,1.25,z,.31,.345,.096,hide,-.072);cushion(x,1.576,z-.073,.184,.16,.082,piping,-.018);for(const s of [-1,1])cushion(x+s*.245,1.268,z+.044,.043,.274,.074,piping,-.057)}
 cushion(0,1.252,2.54,.87,.145,.289,[.145,.15,.14]);cushion(0,1.347,2.52,.824,.043,.219,[.21,.20,.17]);cushion(0,1.38,2.365,.22,.148,.022,black);panel(2.39,-.195,1.399,.195,1.509,[.078,.17,.20],3);for(let j=0;j<4;j++)panel(2.394,-.165+j*.088,1.427,-.10+j*.088,1.477,[.28,.53,.50],3);
 // Steering wheel is a tilted tube rather than a painted disc.
 const sx=-.46;function rim(a,b){let r=.157+.019*Math.cos(b);return [sx+r*Math.cos(a),1.433+r*Math.sin(a),2.248+.036*Math.sin(a)+.019*Math.sin(b)]}for(let i=0;i<36;i++)for(let k=0;k<8;k++){let a=i*Math.PI/18,b=k*Math.PI/4;face([rim(a,b),rim(a+.17453,b),rim(a+.17453,b+.7854),rim(a,b+.7854)],trim,3)}cushion(sx,1.399,2.249,.14,.058,.025,trim);cushion(sx,1.347,2.249,.047,.098,.034,black);
 // Rolled stainless exhaust lips, dark inset throats and inner barrel walls.
 for(const s of [-1,1]){function tip(a,r,z){return [s*.79+r*.096*Math.cos(a),.401+r*.038*Math.sin(a),z]}for(let j=0;j<36;j++){let a=j*Math.PI/18,b=(j+1)*Math.PI/18;face([tip(a,1,-1.03),tip(b,1,-1.03),tip(b,.85,-1.078),tip(a,.85,-1.078)],alloy,2);face([tip(a,.85,-1.078),tip(b,.85,-1.078),tip(b,.69,-1.032),tip(a,.69,-1.032)],trim,2)}face(Array.from({length:36},(_,j)=>tip(j*Math.PI/18,.70,-1.03)),black,0)}
 const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(v),gl.STATIC_DRAW);
 for(const [name,size,offset] of [['p',3,0],['n',3,12],['col',3,24],['mat',1,36]]){const location=gl.getAttribLocation(prog,name);gl.enableVertexAttribArray(location);gl.vertexAttribPointer(location,size,gl.FLOAT,false,40,offset)}
 gl.enable(gl.DEPTH_TEST);
 const uniform=Object.fromEntries(['rot','tilt','axle','pose','projection','travel','steering'].map(name=>[name,gl.getUniformLocation(prog,name)]));
 return (cosine,sine,horizon=.84,up=.54,phase=0,options={})=>{
   if(gl.isContextLost())return null;
   gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
   gl.uniform2f(uniform.rot,cosine,sine);gl.uniform2f(uniform.tilt,horizon,up);
   gl.uniform3f(uniform.pose,options.x||0,options.heading||0,options.lift||0);
   gl.uniform3f(uniform.projection,options.focalX||0,options.focalY||0,options.cameraDepth||0);
   gl.uniform2f(uniform.travel,options.z||0,options.lean||0);
   function batch(first,last,active=false,depth=0,side=0){
     if(last<=first)return;
     gl.uniform3f(uniform.axle,active?1:0,phase,depth);gl.uniform2f(uniform.steering,options.steer||0,side);
     gl.drawArrays(gl.TRIANGLES,first,last-first);
   }
   batch(0,glazingStart);
   let index=glazingEnd;
   wheels.forEach(([first,last,depth],wheelIndex)=>{batch(index,first);batch(first,last,true,depth,wheelIndex%4<2?-1:1);index=last});
   batch(index,v.length/10);
   gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
   gl.depthMask(false);batch(glazingStart,glazingEnd);gl.depthMask(true);gl.disable(gl.BLEND);
   return canvas;
 };
};
