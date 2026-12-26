/**
 * Extreme GPU + CPU Stress Test (WebGL 1.0 + Web Workers)
 * Combines supersampled multi-pass fractal raymarching, dependent texture cache
 * thrashing, forced CPU-GPU pipeline stalls, and oversubscribed CPU worker threads.
 */
(() => {
  // Core workload configuration parameters
  const S = {
    scale: 3.5,    // Resolution multiplier stacked on top of devicePixelRatio (supersampling)
    maxDim: 4096,  // Hard cap per axis to stay within typical mobile renderbuffer limits
    passes: 8,     // Fullscreen draw calls executed per animation frame
    texSize: 1024  // Noise texture dimensions (1024x1024x4 bytes = 4 MB uncompressed RGBA)
  };

  // Global kill switch toggled by user click or GPU driver reset (TDR)
  let active = true;

  // Dynamically create the fullscreen rendering canvas without extra HTML markup
  const cv = document.createElement('canvas');
  cv.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;display:block';

  // Minimal floating HUD showing real-time telemetry; clicking it halts the stress test
  const hud = document.createElement('div');
  hud.style.cssText = 'position:fixed;top:8px;left:8px;z-index:9;padding:6px 10px;background:rgba(0,0,0,.78);border:1px solid #dc2626;color:#fca5a5;font:700 11px/1.4 monospace;cursor:pointer;user-select:none';
  hud.textContent = 'BOOTING OVERLOAD...';
  document.body.append(cv, hud);

  // Request a high-performance WebGL context.
  // Depth and stencil buffers are disabled since raymarching computes geometry per fragment.
  // preserveDrawingBuffer prevents the compositor from discarding accumulated passes.
  const gl = cv.getContext('webgl', {
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true
  });

  if (!gl) {
    hud.textContent = 'NO WEBGL';
    return;
  }

  // Pass-through vertex shader mapping clip-space triangle coordinates directly to output
  const VS = `
    attribute vec2 p;
    void main() {
      gl_Position = vec4(p, 0.0, 1.0);
    }
  `;

  // Heavy fragment shader designed to bottleneck ALU, TMU (texture units), and memory bandwidth
  const FS = `
    // Prefer 32-bit IEEE floating-point precision when supported by the mobile GPU
    #ifdef GL_FRAGMENT_PRECISION_HIGH
    precision highp float;
    #else
    precision mediump float;
    #endif

    uniform vec2 uR;       // Current framebuffer resolution in physical pixels
    uniform float uT;      // Elapsed time in seconds
    uniform float uP;      // Current pass index within the frame (0 .. S.passes - 1)
    uniform sampler2D uN;  // 4 MB random noise texture used to thrash texture caches

    // Chained dependent texture lookups: each UV depends on the previous texture fetch.
    // This defeats GPU latency hiding and causes constant L1/L2 texture cache misses,
    // followed by trigonometric dot products to saturate scalar/vector ALU units.
    float chaos(vec3 p) {
      vec3 a = texture2D(uN, p.xy * 0.13 + p.z * 0.29).rgb;
      vec3 b = texture2D(uN, a.xy * 3.71 + p.yz * 0.41 + uT * 0.05).rgb;
      vec3 c = texture2D(uN, b.zx * 5.19 - a.yz * 2.33 + p.xz * 0.19).rgb;
      return dot(sin(p * 4.3 + c * 6.2831), cos(p.yzx * 5.7 - b * 6.2831)) * 0.333;
    }

    // Standard 2D rotation matrix used to continuously animate the 3D fractal space
    mat2 rot(float a) {
      float s = sin(a), c = cos(a);
      return mat2(c, -s, s, c);
    }

    // Signed Distance Field (SDF) combining Mandelbox folding with a power-n Mandelbulb.
    // Returns vec2(estimatedDistance, orbitTrapColorValue).
    vec2 map(vec3 pos) {
      vec3 p = pos;
      p.xz *= rot(uT * 0.31);
      p.xy *= rot(uT * 0.23);

      vec3 z = p;
      float dr = 1.0;   // Running derivative for distance estimation
      float r = 0.0;    // Current vector radius
      float trap = 1e9; // Minimum squared distance to origin for surface coloring

      // Spatially varying exponent prevents adjacent pixels from taking identical paths
      float pw = 8.0 + 3.0 * sin(uT * 0.6 + p.x);

      for (int i = 0; i < 20; i++) {
        // Mandelbox box fold + spherical fold: branches trigger SIMT warp/wavefront divergence
        z = clamp(z, -1.1, 1.1) * 2.0 - z;
        float r2 = dot(z, z);
        if (r2 < 0.25) {
          z *= 4.0;
          dr *= 4.0;
        } else if (r2 < 1.0) {
          float iv = 1.0 / max(r2, 1e-5);
          z *= iv;
          dr *= iv;
        }

        // Bailout check once orbit escapes the bounding sphere
        r = length(z);
        if (r > 2.4) break;

        // Convert Cartesian coordinates to spherical angles (expensive inverse trig ops)
        float th = acos(clamp(z.z / max(r, 1e-6), -1.0, 1.0)) * pw;
        float ph = atan(z.y, z.x + 1e-6) * pw;

        // Scale running derivative and raise radius to power pw
        dr = pow(max(r, 1e-6), pw - 1.0) * pw * dr + 1.0;
        float zr = pow(max(r, 1e-6), pw);

        // Convert back to Cartesian space and add original point
        z = zr * vec3(sin(th) * cos(ph), sin(ph) * sin(th), cos(th)) + p;
        trap = min(trap, dot(z, z));
      }

      // Hubbard-Douady distance estimator blended with a high-frequency gyroid ripple
      float d = 0.5 * log(max(r, 1e-6)) * r / max(dr, 1e-6);
      float g = dot(sin(p * 7.5), cos(p.yzx * 7.5)) * 0.025;
      return vec2(d + g * 0.12, trap);
    }

    // Estimate surface normal via tetrahedral finite differences (4 full SDF evaluations)
    vec3 norm(vec3 p) {
      vec2 e = vec2(0.0007, -0.0007);
      return normalize(
        e.xyy * map(p + e.xyy).x +
        e.yyx * map(p + e.yyx).x +
        e.yxy * map(p + e.yxy).x +
        e.xxx * map(p + e.xxx).x
      );
    }

    // Raymarched soft penumbra shadow towards the directional light (up to 32 SDF evaluations)
    float shadow(vec3 ro, vec3 rd) {
      float res = 1.0;
      float t = 0.02;
      for (int i = 0; i < 32; i++) {
        float h = map(ro + rd * t).x;
        res = min(res, 12.0 * h / t);
        t += clamp(h, 0.01, 0.12);
        if (res < 0.001 || t > 3.5) break;
      }
      return clamp(res, 0.0, 1.0);
    }

    // Multi-tap Ambient Occlusion probing crevices along the surface normal
    float ao(vec3 p, vec3 n) {
      float o = 0.0;
      float s = 1.0;
      for (int i = 0; i < 6; i++) {
        float h = 0.015 + 0.09 * float(i) / 5.0;
        o += (h - map(p + n * h).x) * s;
        s *= 0.82;
      }
      return clamp(1.0 - 2.6 * o, 0.0, 1.0);
    }

    void main() {
      // Per-pass subpixel jitter sampled from noise texture for temporal supersampling
      vec2 j = texture2D(uN, (gl_FragCoord.xy + uP * 37.0) / 1024.0).rg - 0.5;
      vec2 uv = ((gl_FragCoord.xy + j) - 0.5 * uR) / min(uR.x, uR.y);

      // Pinhole camera setup and primary directional light
      vec3 ro = vec3(0.0, 0.0, -2.55);
      vec3 rd = normalize(vec3(uv, 1.3));
      vec3 ld = normalize(vec3(0.7, 0.85, -0.6));

      vec3 col = vec3(0.0); // Accumulated radiance
      vec3 thr = vec3(1.0); // Remaining ray throughput across reflection bounces

      // Recursive reflection loop (up to 4 full raymarched bounces per pixel per pass)
      for (int b = 0; b < 4; b++) {
        float t = 0.0;
        float hit = 0.0;
        float trap = 0.0;
        vec3 vol = vec3(0.0);

        // Primary raymarching loop with volumetric fog evaluated at every single step
        for (int i = 0; i < 220; i++) {
          vec3 p = ro + rd * t;
          vec2 m = map(p);
          float c = chaos(p * 1.8 + float(b));

          // Accumulate volumetric glow proportional to proximity to the fractal surface
          vol += vec3(0.014, 0.003, 0.019) * (0.5 + 0.5 * c) / (1.0 + m.x * m.x * 36.0);

          // Adaptive hit threshold scales with distance from camera
          if (m.x < 0.0006 * (1.0 + t * 0.4)) {
            hit = 1.0;
            trap = m.y;
            break;
          }

          // Under-step by 0.6 to prevent overshooting thin fractal filaments
          t += max(m.x * 0.6, 0.0018);
          if (t > 6.0) break;
        }

        col += thr * vol;

        if (hit > 0.5) {
          // Compute surface lighting: normal, soft shadow, AO, diffuse, specular, and Fresnel
          vec3 p = ro + rd * t;
          vec3 n = norm(p);
          float sh = shadow(p + n * 0.004, ld);
          float occ = ao(p, n);
          float dif = max(dot(n, ld), 0.0);
          float spc = pow(max(dot(reflect(-ld, n), -rd), 0.0), 64.0);
          float fr = pow(1.0 - max(dot(n, -rd), 0.0), 4.0);

          // Cosine palette driven by orbit trap value
          vec3 alb = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + trap * 1.9 + uT * 0.4);
          col += thr * (alb * (0.14 * occ + dif * sh) + vec3(1.0, 0.7, 0.45) * spc * sh) * (1.0 - 0.5 * fr);

          // Attenuate throughput and spawn next reflected ray slightly off the surface
          thr *= (0.35 + 0.6 * fr) * alb;
          ro = p + n * 0.005;
          rd = reflect(rd, n);
        } else {
          // Ray escaped to background: still perform dependent texture chaos on miss
          col += thr * vec3(0.04, 0.01, 0.06) * (1.0 + abs(chaos(rd * 6.0)));
          break;
        }
      }

      // Reinhard tone mapping + approximate sRGB gamma correction
      col = pow(max(col / (1.0 + col), 0.0), vec3(0.4545));

      // Progressive running-average alpha forces framebuffer read-modify-write on every pass
      gl_FragColor = vec4(col, 1.0 / (uP + 1.0));
    }
  `;

  // Helper to compile a vertex or fragment shader and surface GLSL compiler errors
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s));
    }
    return s;
  };

  // Link compiled shaders into an active WebGL program
  const prg = gl.createProgram();
  gl.attachShader(prg, sh(gl.VERTEX_SHADER, VS));
  gl.attachShader(prg, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prg);
  if (!gl.getProgramParameter(prg, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prg));
  }
  gl.useProgram(prg);

  // Upload a single oversized triangle covering [-1, 1] clip space.
  // Eliminates diagonal seam helper-pixel overhead compared to a 2-triangle quad.
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const aP = gl.getAttribLocation(prg, 'p');
  gl.enableVertexAttribArray(aP);
  gl.vertexAttribPointer(aP, 2, gl.FLOAT, false, 0, 0);

  // Fill a 1024x1024 RGBA buffer (4 MB) with deterministic high-entropy noise via xorshift32.
  // Large incompressible noise guarantees frequent texture cache misses across the GPU.
  const texData = new Uint8Array(S.texSize * S.texSize * 4);
  let seed = 0x9e3779b9;
  for (let i = 0; i < texData.length; i++) {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    texData[i] = seed & 255;
  }

  // Bind noise texture to unit 0 with bilinear filtering (4 texel reads per lookup) and wrapping
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S.texSize, S.texSize, 0, gl.RGBA, gl.UNSIGNED_BYTE, texData);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);

  // Enable alpha blending so mobile tile-based GPUs cannot skip or discard overlapping passes
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  // Cache uniform locations to avoid per-frame string lookups
  const uR = gl.getUniformLocation(prg, 'uR');
  const uT = gl.getUniformLocation(prg, 'uT');
  const uP = gl.getUniformLocation(prg, 'uP');
  gl.uniform1i(gl.getUniformLocation(prg, 'uN'), 0);

  // Inline Web Worker source for parallel CPU + memory bus torture.
  // Allocates 24 MB per worker (16 MB Float64 + 8 MB Int32) and performs LCG-randomized
  // read-modify-write jumps to defeat hardware prefetchers and force L3/RAM latency stalls,
  // while simultaneously hammering FPU transcendental instructions and integer multipliers.
  const workers = [];
  const workerSrc = `
    const N = 2097152, M = N - 1;
    const f = new Float64Array(N);
    const g = new Int32Array(N);

    // Pre-populate working sets so physical RAM pages are committed immediately
    for (let i = 0; i < N; i++) {
      f[i] = (i * 0.000173) + 1.1;
      g[i] = (i * 2654435761) | 0;
    }

    let a = 1.37;
    let s = 0x12345678;
    let idx = 1;

    // Infinite hot loop with zero yielding to keep all CPU cores pinned at 100%
    for (;;) {
      for (let k = 0; k < 8192; k++) {
        // Linear Congruential Generator (LCG) produces unpredictable memory offsets
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        idx = (idx + s) & M;

        // Dependent floating-point transcendental chain (sin, cos, atan2, exp, sqrt, log)
        const v = f[idx] + a * 1e-6;
        a = Math.sin(v) * Math.cos(v * 1.618) + Math.atan2(Math.exp(v % 3.0), Math.sqrt(Math.abs(v) + 1.0));
        f[idx] = Math.log(Math.abs(a) + 1.0001);

        // Interleaved 32-bit integer mixing to engage integer ALU pipelines concurrently
        g[idx] = Math.imul(g[idx] ^ s, 0x45d9f3b);
      }
    }
  `;

  // Spawn 2x logical core count to oversubscribe the OS scheduler and maximize context contention
  const wUrl = URL.createObjectURL(new Blob([workerSrc], { type: 'application/javascript' }));
  const targetThreads = Math.max(8, (navigator.hardwareConcurrency || 4) * 2);
  for (let i = 0; i < targetThreads; i++) {
    try {
      workers.push(new Worker(wUrl));
    } catch {
      // Stop spawning if browser enforces a worker cap or blocks Blob workers on file://
      break;
    }
  }

  // Scale canvas backing store to supersampled physical dimensions within hardware limits
  const resize = () => {
    const cap = Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || S.maxDim, S.maxDim);
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.min(cap, Math.max(256, (innerWidth * dpr * S.scale) | 0));
    cv.height = Math.min(cap, Math.max(256, (innerHeight * dpr * S.scale) | 0));
    gl.viewport(0, 0, cv.width, cv.height);
  };
  resize();
  addEventListener('resize', resize);

  // Immediately terminate all background workers and freeze the render loop
  const stop = (msg) => {
    active = false;
    while (workers.length) {
      workers.pop().terminate();
    }
    hud.textContent = msg;
  };

  // Allow manual shutdown via HUD tap and handle OS GPU watchdog resets (TDR)
  hud.onclick = () => stop('STOPPED (reload to restart)');
  cv.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    stop('GPU DRIVER RESET (TDR)');
  });

  // 4-byte pixel target used for synchronous readback stalls
  const syncPx = new Uint8Array(4);
  const t0 = performance.now();
  let last = t0;

  // Main render loop executed every animation frame
  const frame = (now) => {
    if (!active) return;

    // Fallback: if Web Workers were blocked (common under strict file:// policies),
    // burn CPU cycles directly on the main UI thread before submitting GPU work
    if (!workers.length) {
      let x = now * 0.001;
      for (let i = 0; i < 600000; i++) {
        x = Math.sin(x + i) * Math.cos(x) + Math.sqrt(Math.abs(x) + 1);
      }
    }

    // Update per-frame uniforms
    gl.uniform2f(uR, cv.width, cv.height);
    gl.uniform1f(uT, (now - t0) * 0.001);

    // Submit multiple full-resolution passes back-to-back in a single frame
    for (let p = 0; p < S.passes; p++) {
      gl.uniform1f(uP, p);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // Synchronous readPixels blocks the CPU until the GPU finishes all queued passes,
    // completely eliminating asynchronous command-buffer pipelining
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, syncPx);

    // Measure effective frame duration and refresh HUD stats
    const end = performance.now();
    const dt = Math.max(end - now, now - last, 1);
    last = now;
    hud.textContent = `${(1000 / dt).toFixed(2)} FPS | ${dt | 0} ms | ${(cv.width * cv.height / 1e6).toFixed(1)}M px x${S.passes} | CPU:${workers.length}T [STOP]`;

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
})();
