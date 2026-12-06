// Shared cinematic stage for the CreditLens demo and monitor pages:
// background wave shader (palette follows a 0..1 "risk" value), rising motes,
// and drifting grid dots.
import * as THREE from 'three';

export function initStage(canvas, { risk = 0.15 } = {}) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, innerWidth < 900 ? 1.5 : 2));
  renderer.setSize(innerWidth, innerHeight);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, .1, 100);
  camera.position.set(0, 0, 4); scene.add(camera);

  const U = { uTime: { value: 0 }, uRes: { value: new THREE.Vector2(innerWidth, innerHeight) }, uMouse: { value: new THREE.Vector2() }, uRisk: { value: risk }, uScroll: { value: 0 } };
  const bg = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.ShaderMaterial({
    uniforms: U, depthWrite: false, depthTest: false,
    vertexShader: `void main(){ gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
    fragmentShader: `
      uniform float uTime, uRisk, uScroll; uniform vec2 uRes, uMouse;
      void main(){
        vec2 uv=(gl_FragCoord.xy-.5*uRes)/uRes.y;
        float t=uTime*.07, s=uScroll*2.0+uRisk*1.5;
        vec2 w=uv;
        w.x+=sin(uv.y*2.3+t*.2+s)*.32; w.y+=cos(uv.x*2.1-t*.16-s*.8)*.32;
        w.x+=sin(uv.y*1.1-t*.1-s*1.4)*.22; w.y+=cos(uv.x*1.3+t*.17+s*1.1)*.22;
        w+=uMouse*.05;
        float a=sin(dot(w,vec2(.83,.56))*2.2+t);
        float b=cos(dot(w,vec2(.76,-.64))*3.0-t*1.3+a*.4);
        float c=sin(dot(w,vec2(.36,.93))*3.8+t*1.7+b*.5);
        float f=a*.5+b*.35+c*.15;
        float sheen=pow(max(0.,1.-abs(f-.1)),2.5), spec=pow(max(0.,1.-abs(f-.15)),9.);
        float iso=smoothstep(.04,0.,abs(fract(f*6.)-.5)-.44)*.35;
        float k=1.-smoothstep(0.,1.,uRisk);
        vec3 sh=mix(vec3(.0012,.0006,.0004),vec3(.0004,.0007,.0014),k);
        vec3 b1=mix(vec3(.08,.032,.012),vec3(.012,.03,.07),k);
        vec3 b2=mix(vec3(.045,.018,.007),vec3(.007,.018,.048),k);
        vec3 cr=mix(vec3(.46,.24,.13),vec3(.16,.32,.6),k);
        vec3 col=mix(sh,b2,smoothstep(-.6,.2,f)); col=mix(col,b1,smoothstep(0.,.8,f));
        col+=cr*(sheen*.3+spec*.6+iso*.2)*.6;
        col*=1.-dot(uv,uv)*.18;
        gl_FragColor=vec4(col,1.);
      }`
  }));
  bg.position.z = -8; bg.renderOrder = -10; camera.add(bg);

  // motes
  const tex = (() => { const c = document.createElement('canvas'); c.width = c.height = 16; const x = c.getContext('2d'); const g = x.createRadialGradient(8, 8, 0, 8, 8, 8); g.addColorStop(0, '#fff'); g.addColorStop(.3, 'rgba(255,255,255,.8)'); g.addColorStop(1, 'rgba(0,0,0,0)'); x.fillStyle = g; x.fillRect(0, 0, 16, 16); return new THREE.CanvasTexture(c); })();
  const M = (innerWidth < 900 || matchMedia('(pointer: coarse)').matches) ? 120 : 300, mp = new Float32Array(M * 3), mc = new Float32Array(M * 3), md = [];
  for (let i = 0; i < M; i++) {
    mp.set([(Math.random() - .5) * 8, (Math.random() - .5) * 5, (Math.random() - .5) * 3 - 1], i * 3);
    mc.set(Math.random() < .5 ? [1, .45, .12] : [.6, .85, 1], i * 3);
    md.push({ vy: .1 + Math.random() * .25, ss: .5 + Math.random() * 1.5, ph: Math.random() * 6.28 });
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(mp, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(mc, 3));
  scene.add(new THREE.Points(geo, new THREE.PointsMaterial({ size: .025, vertexColors: true, map: tex, transparent: true, opacity: .7, blending: THREE.AdditiveBlending, depthWrite: false })));

  // cursor
  const cIn = document.querySelector('.cursor-inner'), cOut = document.querySelector('.cursor-outer');
  let cx = innerWidth / 2, cy = innerHeight / 2, ox = cx, oy = cy, mx = 0, my = 0, tmx = 0, tmy = 0;
  addEventListener('mousemove', e => {
    cx = e.clientX; cy = e.clientY;
    if (cIn) { cIn.style.left = cx + 'px'; cIn.style.top = cy + 'px'; }
    tmx = cx / innerWidth * 2 - 1; tmy = cy / innerHeight * 2 - 1;
    if (cOut) cOut.classList.toggle('hover', !!e.target.closest('a,button,input,label'));
  });
  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight); U.uRes.value.set(innerWidth, innerHeight);
  });

  const dots = [...document.querySelectorAll('.grid-dot')];
  let riskTarget = risk;
  const clock = new THREE.Clock();
  (function loop() {
    requestAnimationFrame(loop);
    const raw = Math.min(clock.getDelta(), .05), dt = reduce ? 0 : raw, time = reduce ? 0 : clock.elapsedTime;
    mx += (tmx - mx) * .05; my += (tmy - my) * .05;
    ox += (cx - ox) * .2; oy += (cy - oy) * .2;
    if (cOut) { cOut.style.left = ox + 'px'; cOut.style.top = oy + 'px'; }
    U.uRisk.value += (riskTarget - U.uRisk.value) * (reduce ? 1 : .03);
    const ms = document.documentElement.scrollHeight - innerHeight, sc = ms > 0 ? scrollY / ms : 0;
    U.uScroll.value += (sc - U.uScroll.value) * .05;
    U.uTime.value = time; U.uMouse.value.set(mx, -my);
    for (let i = 0; i < M; i++) {
      const j = i * 3, d = md[i];
      mp[j + 1] += d.vy * dt; mp[j] += Math.sin(time * d.ss + d.ph) * .05 * dt;
      if (mp[j + 1] > 2.6) mp[j + 1] = -2.6;
    }
    geo.attributes.position.needsUpdate = true;
    dots.forEach((d, i) => {
      let sp = 90 + (i * 55) % 180; if (i % 2 === 0) sp = -sp;
      d.style.top = ((((i * 17) % 80 + 10 + U.uScroll.value * sp + time * (reduce ? 0 : 1.2) * (i % 2 ? 1 : -1)) % 100 + 100) % 100) + '%';
    });
    renderer.render(scene, camera);
  })();

  return { setRisk: r => { riskTarget = Math.max(0, Math.min(1, r)); } };
}

// Routes served by server.py.
export const LOCAL = true;
export const href = page => ({ home: '/', demo: '/demo', monitor: '/monitor' })[page];
