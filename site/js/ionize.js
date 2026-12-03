/* Lippy website: the hero's "Ionize" background. Plasma ribbons drawn in Braille dots,
   recoloured in Lippy's chromatic ring. WebGL1, no dependencies; no WebGL means no background.

   Adapted from the Ionize field of asciicn (https://github.com/opencoredev/asciicn): the seeded
   ribbon field (lib/ascii/seed.ts, rolled for seed "ionize" with the Ionize preset and baked in
   below) and its Braille rendering (a 2x4 dot lattice per glyph cell, a dot lit where the field
   crosses half tone). Only what Ionize needs is ported; the palette, mask and loop are Lippy's.

   MIT License

   Copyright (c) 2026 Leo
   Copyright (c) 2026 Shadcn Labs (startercn, which this project is based on)

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE. */
(function () {
  "use strict";
  var host = document.querySelector(".hero");
  if (!host || !window.WebGLRenderingContext) return;

  // A glyph cell is 12 x 7.2 CSS px (a monospace cell), so one Braille dot box is 3.6 x 3.
  var BOX_W = 3.6, BOX_H = 3;
  var FPS = 30;
  var START = 8;            // asciicn's stillTime: the frame a still render shows
  var INK = {               // dot opacity: a faint luminous texture, not the full-strength original
    light: 0.6,
    dark: 0.62
  };
  // Lippy's chromatic ring (--c1 .. --c5), one hue per ribbon.
  var RING = ["#4fd2e6", "#4f8cf0", "#9a5cf0", "#e663d2", "#f0b25a"];

  var canvas = document.createElement("canvas");
  canvas.className = "ionize";
  canvas.setAttribute("aria-hidden", "true");
  var gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false,
    stencil: false, powerPreference: "low-power" });
  if (!gl) return;
  host.insertBefore(canvas, host.firstChild);

  var num = function (x) { return x.toFixed(5); };
  // seedParams("ionize", "ribbons", IONIZE): count, spread, amplitude, frequency | fold, width, twist, glow.
  var P = { count: 5, spread: 0.58004, amplitude: 0.12842, frequency: 0.97665, fold: 0.44463, width: 0.02612,  // the roll's 0.03841, thinned for a background
    twist: 2.14202, glow: 0.75097, angle: -0.16793, drift: 0.05215, ox: 16.60115, oy: 86.95378, gain: 1.09621 };

  var VERT = "attribute vec2 a;void main(){gl_Position=vec4(a,0.0,1.0);}";
  var HEAD = "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n";

  // Pass 1: the field, one fragment per Braille dot. Writes tone (r) and which ribbon dominates (g).
  var FIELD = HEAD +
    "uniform vec2 u_grid;uniform vec2 u_box;uniform vec3 u_frame;uniform float u_time;\n" +
    "const vec4 SHAPE=vec4(" + [P.count, P.spread, P.amplitude, P.frequency].map(num) + ");\n" +
    "const vec4 FOLD=vec4(" + [P.fold, P.width, P.twist, P.glow].map(num) + ");\n" +
    "const vec4 MOTION=vec4(" + [P.drift, P.ox, P.oy, P.gain].map(num) + ");\n" +
    "const float TILT=" + num(P.angle) + ";\n" + [
      "float seedHash(vec2 p){vec3 q=fract(vec3(p.xyx)*0.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}",
      "float seedNoise(vec2 p){vec2 i=floor(p);vec2 f=p-i;vec2 u=f*f*f*(f*(f*6.0-15.0)+10.0);",
      " float a=seedHash(i),b=seedHash(i+vec2(1.0,0.0)),c=seedHash(i+vec2(0.0,1.0)),d=seedHash(i+vec2(1.0,1.0));",
      " return mix(mix(a,b,u.x),mix(c,d,u.x),u.y);}",
      "float seedFbm(vec2 p){float s=0.0;float amp=0.5;",
      " for(int i=0;i<4;i++){s+=amp*seedNoise(p);p=vec2(1.6*p.x-1.2*p.y+3.1,1.2*p.x+1.6*p.y+1.7);amp*=0.5;}",
      " return s/0.9375;}",
      // Folded ribbons: each swings across the box, bent by slow noise; its width follows |cos| along
      // its length, so where it turns edge-on it narrows to a bright line. Rims, a soft halo, and
      // back ribbons a little dimmer.
      "vec2 seedRibbons(vec2 c,float t){",
      " float ca=cos(TILT),sa=sin(TILT);vec2 p=vec2(ca*c.x-sa*c.y,sa*c.x+ca*c.y);",
      " float count=SHAPE.x,drift=MOTION.x,miss=1.0,best=0.0,which=0.0;",
      " for(int n=0;n<5;n++){float i=float(n);if(i<count){",
      "  float k=i/max(count-1.0,1.0);float phase=i*2.399+MOTION.y;",
      "  float bend=FOLD.x*(seedFbm(vec2(p.x*0.8+i*3.1+MOTION.y,t*drift*1.5+i*1.7+MOTION.z))-0.5);",
      "  float centre=(k-0.5)*SHAPE.y+SHAPE.z*sin(p.x*SHAPE.w*3.0+phase+t*drift*(1.0+0.25*i))+bend;",
      "  float turn=cos(p.x*FOLD.z*2.0+phase*1.7-t*drift*2.2);",
      "  float w=FOLD.y*(0.2+0.8*abs(turn));float d=abs(p.y-centre);",
      "  float face=smoothstep(w,w*0.35,d)*mix(0.35,0.8,0.5+0.5*turn);",
      "  float rimWidth=w*0.22+0.006;float rim=exp(-pow((d-w)/rimWidth,2.0))*0.75;",
      "  float halo=FOLD.w*0.22*FOLD.y/(d+FOLD.y*1.5);",
      "  float depth=mix(1.0,0.68,fract(i*0.618+MOTION.y));",
      "  float glow=clamp((face+rim+halo)*depth,0.0,1.0);miss*=1.0-glow;",
      "  if(glow>best){best=glow;which=k;}}}",
      " float haze=0.06*seedFbm(p*2.2+MOTION.yz+vec2(t*drift*0.4,0.0));",
      " return vec2(clamp(((1.0-miss+haze)*MOTION.w-0.05)/0.95,0.0,1.0),which);}",
      "void main(){",
      // The dot's centre in CSS px (y down), then field units: one unit is u_frame.z px tall.
      " vec2 px=vec2(gl_FragCoord.x,u_grid.y-gl_FragCoord.y)*u_box;",
      " vec2 c=(px-u_frame.xy)/u_frame.z;c.y=-c.y;",
      " gl_FragColor=vec4(seedRibbons(c,u_time),0.0,1.0);}"
    ].join("\n");

  // Pass 2: one fragment per device pixel. Finds the pixel's dot, lights it if the field says so,
  // colours it by its ribbon, and fades it out behind the headline and towards the edges.
  var DOTS = HEAD +
    "uniform sampler2D u_field;uniform vec2 u_grid;uniform vec2 u_box;uniform vec2 u_size;uniform float u_dpr;\n" +
    "uniform vec3 u_ring[5];uniform float u_light;uniform float u_ink;uniform vec4 u_clear;uniform vec2 u_fade;\n" + [
      "vec3 ring(float x){float s=clamp(x,0.0,1.0)*4.0;",
      " if(s<1.0)return mix(u_ring[0],u_ring[1],s);if(s<2.0)return mix(u_ring[1],u_ring[2],s-1.0);",
      " if(s<3.0)return mix(u_ring[2],u_ring[3],s-2.0);return mix(u_ring[3],u_ring[4],s-3.0);}",
      "void main(){",
      " vec2 p=vec2(gl_FragCoord.x,u_size.y*u_dpr-gl_FragCoord.y)/u_dpr;",
      " vec2 cell=floor(p/u_box);",
      " vec4 f=texture2D(u_field,vec2((cell.x+0.5)/u_grid.x,1.0-(cell.y+0.5)/u_grid.y));",
      " float tone=f.r;if(tone<0.5)discard;",
      // A dot centred in its box, 0.55 of the box; small ones are squares (a 1-2px circle is a smudge).
      " vec2 l=(p-(cell+0.5)*u_box)*u_dpr;float r=0.55*min(u_box.x,u_box.y)*u_dpr*0.5;",
      " float d=r<2.0?max(abs(l.x),abs(l.y)):length(l);",
      " float dotA=clamp(r+0.5-d,0.0,1.0);",
      // Keep the headline clear: a soft rounded box (a superellipse) around the text block, plus fades at the edges.
      " vec2 q=abs(p-u_clear.xy)/u_clear.zw;q*=q;float e=sqrt(sqrt(dot(q,q)));",
      " float mask=mix(0.06,1.0,smoothstep(0.8,1.25,e));",
      " mask*=smoothstep(0.0,48.0,p.y)*(1.0-smoothstep(u_fade.x,u_fade.y,p.y));",
      " mask*=smoothstep(0.0,40.0,p.x)*(1.0-smoothstep(u_size.x-40.0,u_size.x,p.x));",
      // Each ribbon its own hue; tone nudges it. Light paper: brighter means deeper. Dark: a white sheen.
      " vec3 col=ring(f.g*0.9+0.05+(tone-0.5)*0.15);",
      " col=mix(col*mix(1.0,0.72,tone),mix(col,vec3(1.0),pow(tone,6.0)*0.3),1.0-u_light);",
      " float a=u_ink*mask*dotA*mix(0.3,1.0,smoothstep(0.5,0.95,tone));",
      " gl_FragColor=vec4(col*a,a);}"
    ].join("\n");

  var dark = window.matchMedia ? matchMedia("(prefers-color-scheme: dark)") : null;
  var still = document.documentElement.classList.contains("rm") ||
    (window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches);

  var fieldProg, dotsProg, fbo, tex, U = {};
  var grid = [1, 1], size = [1, 1], dpr = 1;

  function compile(src, type) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(frag, names) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(VERT, gl.VERTEX_SHADER));
    gl.attachShader(p, compile(frag, gl.FRAGMENT_SHADER));
    gl.bindAttribLocation(p, 0, "a");
    gl.linkProgram(p);
    var u = {};
    names.forEach(function (n) { u[n] = gl.getUniformLocation(p, n); });
    p.u = u;
    return p;
  }
  function hex(h) { return [1, 3, 5].map(function (i) { return parseInt(h.substr(i, 2), 16) / 255; }); }

  function setup() {
    fieldProg = program(FIELD, ["u_grid", "u_box", "u_frame", "u_time"]);
    dotsProg = program(DOTS, ["u_field", "u_grid", "u_box", "u_size", "u_dpr", "u_ring", "u_light", "u_ink",
      "u_clear", "u_fade"]);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER].forEach(function (k) { gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST); });
    [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T].forEach(function (k) { gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); });
    fbo = gl.createFramebuffer();
    gl.useProgram(dotsProg);
    gl.uniform3fv(dotsProg.u.u_ring, new Float32Array([].concat.apply([], RING.map(hex))));
    gl.uniform1i(dotsProg.u.u_field, 0);
    gl.disable(gl.BLEND);
  }

  // Sizes, the field's frame and the mask: only on resize, never per frame.
  function rel(sel) {
    var el = host.querySelector(sel);
    return el ? el.getBoundingClientRect() : null;
  }
  function layout() {
    var box = host.getBoundingClientRect();
    var w = Math.max(1, Math.round(box.width)), h = Math.max(1, Math.round(box.height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (w * h * dpr * dpr > 7e6) dpr = Math.max(1, Math.sqrt(7e6 / (w * h)));
    size = [w, h];
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    grid = [Math.ceil(w / BOX_W), Math.ceil(h / BOX_H)];
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, grid[0], grid[1], 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Text block: icon to the fine print. The field centres a little below it, on the stage.
    var top = rel(".hero-icon") || rel("h1"), fine = rel(".fine") || rel(".cta") || top;
    var stage = rel(".stage"), where = rel(".where");
    var y0 = top.top - box.top, y1 = fine.bottom - box.top;
    var cx = w / 2, clearW = Math.min(w * 0.5, 560);
    var unit = Math.min(Math.max(w * 0.62, 520), 1000);
    var cy = stage ? stage.top - box.top + stage.height * 0.35 : h / 2;
    var fadeEnd = where ? where.top - box.top + 10 : h;

    gl.useProgram(fieldProg);
    gl.uniform2f(fieldProg.u.u_grid, grid[0], grid[1]);
    gl.uniform2f(fieldProg.u.u_box, BOX_W, BOX_H);
    gl.uniform3f(fieldProg.u.u_frame, cx, Math.min(cy, h * 0.62), unit);
    gl.useProgram(dotsProg);
    gl.uniform2f(dotsProg.u.u_grid, grid[0], grid[1]);
    gl.uniform2f(dotsProg.u.u_box, BOX_W, BOX_H);
    gl.uniform2f(dotsProg.u.u_size, w, h);
    gl.uniform1f(dotsProg.u.u_dpr, canvas.width / w);
    gl.uniform4f(dotsProg.u.u_clear, cx, (y0 + y1) / 2, clearW + 40, (y1 - y0) / 2 + 40);
    gl.uniform2f(dotsProg.u.u_fade, fadeEnd - Math.min(240, h * 0.25), fadeEnd);
    theme();
  }
  function theme() {
    var isDark = !!(dark && dark.matches);
    gl.useProgram(dotsProg);
    gl.uniform1f(dotsProg.u.u_light, isDark ? 0 : 1);
    gl.uniform1f(dotsProg.u.u_ink, isDark ? INK.dark : INK.light);
  }

  var clock = START;
  function draw() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, grid[0], grid[1]);
    gl.useProgram(fieldProg);
    gl.uniform1f(fieldProg.u.u_time, clock);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(dotsProg);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (!canvas.classList.contains("on")) canvas.classList.add("on");
  }

  // The loop: at most 30 fps, only while the hero is on screen and the tab is visible.
  var onScreen = true, raf = 0, last = 0, lost = false;
  function running() { return !still && !lost && onScreen && !document.hidden; }
  function tick(now) {
    raf = 0;
    if (!running()) return;
    raf = requestAnimationFrame(tick);
    if (last && now - last < 1000 / FPS - 2) return;
    clock += last ? Math.min(now - last, 100) / 1000 : 0;
    last = now;
    draw();
  }
  function wake() {
    if (raf || !running()) return;
    last = 0;
    raf = requestAnimationFrame(tick);
  }

  try { setup(); layout(); draw(); } catch (e) { canvas.remove(); return; }

  if (window.IntersectionObserver) {
    new IntersectionObserver(function (entries) {
      onScreen = entries[entries.length - 1].isIntersecting;
      wake();
    }).observe(host);
  }
  document.addEventListener("visibilitychange", wake);
  var pending = 0;
  function onResize() {
    if (pending) return;
    pending = requestAnimationFrame(function () { pending = 0; if (!lost) { layout(); draw(); } });
  }
  if (window.ResizeObserver) new ResizeObserver(onResize).observe(host);
  else window.addEventListener("resize", onResize);
  if (dark) {
    var onTheme = function () { if (!lost) { theme(); draw(); } };
    if (dark.addEventListener) dark.addEventListener("change", onTheme); else dark.addListener(onTheme);
  }
  canvas.addEventListener("webglcontextlost", function (e) { e.preventDefault(); lost = true; });
  canvas.addEventListener("webglcontextrestored", function () {
    lost = false;
    try { setup(); layout(); draw(); wake(); } catch (e) { canvas.remove(); }
  });
  wake();
})();
