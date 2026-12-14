// Original two-tone luxury SUV study. Dimensions in metres, nose towards +z.
// Shared coachwork details, in the same vehicle coordinates as both renderers.
window.coachDetails=(()=>{
 const parts=[], chrome='#bac4c4', satin='#899592', rubber='#202729', lens='#661d28', led='#ff534c';
 function plane(p,c,m,n){parts.push({p,c,m,n})}
 const end=(z,x,y,X,Y,c,m=0)=>plane([[x,y,z],[X,y,z],[X,Y,z],[x,Y,z]],c,m,[0,0,Math.sign(z)]);
 const top=(y,x,z,X,Z,c,m=0)=>plane([[x,y,z],[X,y,z],[X,y,Z],[x,y,Z]],c,m,[0,1,0]);
 // Overhanging spoiler, concealed high-level stop lamp and panoramic roof divider.
 top(1.862,-.82,-1.055,.82,-.864,'#253032',3);end(-1.055,-.82,1.821,.82,1.862,rubber,1);end(-1.058,-.47,1.828,.47,1.842,lens,1);
 top(1.932,-.71,.55,.71,.574,rubber);for(const s of [-1,1])top(1.924,s*.755,-.52,s*.776,2.01,satin,2);
 // Recessed plate surround, tailgate shut line, skid trim and bumper reflectors.
 end(-1.044,-.262,.636,.262,.814,rubber);end(-1.048,-.238,.653,.238,.793,'#e9c55c',3);
 for(const s of [-1,1]){end(-1.051,s*.213,.753,s*.20,.766,'#343831');end(-1.045,s*.63,.501,s*.84,.535,lens,1);end(-1.043,s*.79,.721,s*.863,1.205,'#33252a',1);for(let j=0;j<7;j++)end(-1.048,s*.806,.755+j*.059,s*.842,.794+j*.059,led,4)}
 end(-1.046,-.77,.597,.77,.607,'#424c47');end(-1.026,-.69,.382,.69,.411,satin,2);
 // A spaced, raised tailgate wordmark; glyphs face the rear camera.
 const font={R:[6,5,6,5,5],A:[2,5,7,5,5],N:[5,7,7,7,5],G:[7,4,5,5,7],E:[7,4,6,4,7],O:[7,5,5,5,7],V:[5,5,5,5,2]};
 const text='RANGE ROVER';for(let i=0;i<text.length;i++)(font[text[i]]||[]).forEach((row,j)=>{for(let k=0;k<3;k++)if(row&(4>>k)){let x=-.55+i*.101+k*.018,y=1.144-j*.012;end(-1.051,x,y,x+.017,y+.011,chrome,2)}});
 // Bonnet shoulder creases, inset projector lenses and segmented grille blades.
 for(const s of [-1,1]){plane([[s*.68,1.287,2.99],[s*.696,1.287,2.99],[s*.754,1.287,3.83],[s*.745,1.287,3.83]],satin,2,[0,1,0]);for(let j=0;j<3;j++)end(4.069,s*(.628+j*.084),1.048,s*(.681+j*.084),1.098,'#dbe9e5',2);end(4.069,s*.847,1.015,s*.868,1.124,'#edfcff',4);
 const side=(x,y,z,Y,Z,c,m=0)=>plane([[s*x,y,z],[s*x,Y,z],[s*x,Y,Z],[s*x,y,Z]],c,m,[s,0,0]);side(1.03,.98,2.50,1.13,2.66,rubber);for(let j=0;j<3;j++)side(1.034,.997,2.517+j*.043,1.112,2.531+j*.043,satin,2);
 for(const z of [-.04,3.06])for(let j=0;j<5;j++){const a=j*Math.PI*.4,cy=.465+.053*Math.sin(a),cz=z+.053*Math.cos(a);side(1.025,cy-.01,cz-.01,cy+.01,cz+.01,rubber)} }
 for(let j=-7;j<=7;j++)end(4.069,j*.077,.879,j*.077+.012,1.119,'#454f50',2);
 // Heated rear glazing follows the rake of the glass; a parked wiper sits above it.
 function rearGlass(x,y,X,Y,col,lift=.009){const z=h=>-.956+(h-1.32)*.319-lift;plane([[x,y,z(y)],[X,y,z(y)],[X,Y,z(Y)],[x,Y,z(Y)]],col,0,[0,.30,-.95])}
 for(let j=0;j<9;j++)rearGlass(-.693,1.366+j*.043,.693,1.369+j*.043,'#435051');rearGlass(-.46,1.37,.24,1.385,rubber,.02);rearGlass(.19,1.36,.28,1.387,rubber,.025);
 // Parking transducers, lower intake fins, and the two recessed exhaust finishers.
 for(let x of [-.72,-.37,.37,.72]){const pts=Array.from({length:16},(_,i)=>[x+.021*Math.cos(i*Math.PI/8),.56+.021*Math.sin(i*Math.PI/8),-1.033]);plane(pts,'#525c58',3,[0,0,-1])}
 for(let s of [-1,1]){end(-1.02,s*.70,.365,s*.90,.446,chrome,2);end(-1.024,s*.72,.377,s*.879,.431,rubber);for(let j=0;j<4;j++)end(4.069,s*.68,.596+j*.038,s*.86,.608+j*.038,rubber)}
 for(let j=-9;j<=9;j++)end(4.066,j*.063,.533,j*.063+.013,.682,'#515954',2);
 // UK-style fictional registration, reversed in object X on the front face so it reads correctly outside.
 const digits=['111101101101111','010110010010111','111001111100111','111001111001111','101101111001001','111100111001111','111100111101111','111001010010010','111101111101111','111101111001111'];
 for(const front of [true,false]){const z=front?4.091:-1.057, y=front?.73:.665, dir=front?-1:1;end(z,-.27,y-.018,.27,y+.132,rubber);end(z+dir*-.003,-.256,y-.01,.256,y+.123,front?'#f4f1e5':'#ecbe40',3);[2,0,2,6].forEach((d,i)=>[...digits[d]].forEach((v,k)=>{if(v==='0')return;const x=dir*(-.164+i*.086+(k%3)*.022),h=y+.085-Math.floor(k/3)*.020;end(z-dir*.006,x,h,x+dir*.022,h+.020,'#111716')}))}
 // Offset rows of bright-edged grille links above a deep charcoal backing.
 end(4.075,-.607,.884,.607,1.133,'#192020');for(let row=0;row<3;row++)for(let i=0;i<10;i++){let x=-.59+i*.115+(row%2)*.038,y=.902+row*.074;plane([[x,y,4.08],[x+.015,y+.023,4.085],[x+.088,y+.023,4.085],[x+.097,y+.011,4.08]],chrome,2,[0,.4,.92])}
 for(const s of [-1,1]){for(let i=0;i<2;i++){const x=s*(.671+i*.113),y=1.072;for(const [r,col,m,z] of [[.047,chrome,2,4.078],[.036,'#244253',1,4.08],[.017,'#dce9e8',4,4.082]]){plane(Array.from({length:20},(_,j)=>[x+r*Math.cos(j*Math.PI/10),y+r*Math.sin(j*Math.PI/10),z]),col,m,[0,0,1])}}}
 return parts;
})();
// Canvas fallback for browsers without WebGL.
window.drawEstate=function(path,co,si,cp=.84,sp=.54,phase=0){
 const faces=[];const face=(p,col,stroke)=>faces.push([p,col,stroke]);
 function ring(w,y,a,b,k=.12){return [[-w+k,y,a],[w-k,y,a],[w,y,a+k],[w,y,b-k],[w-k,y,b],[-w+k,y,b],[-w,y,b-k],[-w,y,a+k]]}
 function shell(a,b,col,top){for(let i=0;i<8;i++){const j=(i+1)%8;face([a[i],a[j],b[j],b[i]],col[i%col.length])}face(b,top)}
 // Camera-axis depth is used for body panels; details are drawn on visible faces only.
 path(ring(1.13,.012,-1.01,4.04,.33),'rgba(5,11,12,.72)');
 const dark=['#171f22','#293238','#212b2d','#394140'];
 shell(ring(.94,.29,-.95,4.01),ring(.99,.56,-1,4.05),dark,'#3a4543');
 shell(ring(.99,.56,-1,4.05),ring(1.01,1.14,-.99,4.03),['#58685c','#708070','#718476','#829384','#889988','#53665a','#596e60','#667b6b'],'#8f9d8f');
 shell(ring(1.01,1.14,-.99,4.03),ring(.995,1.27,-.94,3.95),['#728575','#829588','#93a494','#abbbac'],'#a7b6a7');
 shell(ring(.975,1.273,-.94,3.04),ring(.883,1.83,-.79,2.33),['#26373b','#283a3d','#354b4d','#536a6b','#647d7e','#3e5356','#2a4042','#293c40'],'#263336');
 shell(ring(.91,1.827,-.91,2.39),ring(.89,1.905,-.84,2.34),dark,'#3a4445');
 shell(ring(.75,1.905,-.41,1.99),ring(.75,1.913,-.41,1.99),dark,'#273638');
 const depth=p=>p.reduce((s,[x,y,z])=>s+cp*(z*co-x*si)-sp*y,0)/p.length;
 faces.sort((a,b)=>depth(b[0])-depth(a[0])).forEach(([p,c])=>path(p,c));
 const sign=si>0?1:-1;const side=(yz,col,wd=1,x=1.018)=>path(yz.map(([y,z])=>[sign*x,y,z]),null,col,wd);
 if(Math.abs(si)>.035){for(let z of [-.04,3.06]){function disc(r,col,x){let pts=[];for(let n=0;n<40;n++){let a=n*Math.PI/20;pts.push([sign*x,.46+r*Math.sin(a),z+r*Math.cos(a)])}path(pts,col)}disc(.50,'#37433e',1.022);disc(.448,'#141a1c',1.024);disc(.313,'#9ba5a1',1.03);disc(.274,'#354041',1.032);for(let i=0;i<9;i++){let a=phase+i*2*Math.PI/9;side([[.46+.08*Math.sin(a),z+.08*Math.cos(a)],[.46+.26*Math.sin(a+.14),z+.26*Math.cos(a+.14)]],'#c4cdca',2,1.035)}disc(.073,'#939d99',1.04)}
 for(let z of [.62,1.73])path([[sign*.973,1.28,z],[sign*.888,1.81,z-.08],[sign*.888,1.81,z+.025],[sign*.973,1.28,z+.11]],'#172528');
 for(let z of [.42,1.65]){side([[.64,z],[1.23,z]],'#58675c',.85);side([[1.17,z+.08],[1.17,z+.29]],'#39493e',2)}side([[1.255,-.78],[1.255,3.73]],'#bbc5bb',1.2);
 const mirror=ring(.115,1.32,2.49,2.72,.07).map(([x,y,z])=>[sign*1.09+x,y,z]);path(mirror.map(([x,y,z])=>[x,y+.12,z]),'#aab5a6');path([mirror[0],mirror[1],[mirror[1][0],1.44,mirror[1][2]],[mirror[0][0],1.44,mirror[0][2]]],'#364342');side([[1.17,2.43],[.89,2.38]],'#303c36',2)}
 if(co<-.08){let front=(x,y,X,Y,color)=>path([[x,y,4.052],[X,y,4.052],[X,Y,4.052],[x,Y,4.052]],color);front(-.58,.86,.58,1.12,'#273233');for(let y of [.90,.98,1.06])front(-.56,y,.56,y+.015,'#95a09c');for(let s of [-1,1]){front(s*.60,1.01,s*.88,1.14,'#28353a');front(s*.60,1.105,s*.88,1.13,'#eff4de')}front(-.6,.52,.6,.68,'#28342e')}
 if(co>.08){const rear=(x1,y1,x2,y2,z,col)=>path([[x1,y1,z],[x2,y1,z],[x2,y2,z],[x1,y2,z]],col);rear(-.86,1.07,.86,1.19,-1.002,'#263032');for(let s of [-1,1]){rear(s*.80,.73,s*.87,1.18,-1.009,'#3b2529');rear(s*.82,.77,s*.85,1.14,-1.013,'#f3685d')}rear(-.21,.63,.21,.74,-1.01,'#e4d8b9');rear(-.77,.38,.77,.425,-1.01,'#92a09b')}
 const view=[cp*si,sp,-cp*co];for(const {p,c,n} of window.coachDetails){if(n[0]*view[0]+n[1]*view[1]+n[2]*view[2]>.12)path(p,c)}
};