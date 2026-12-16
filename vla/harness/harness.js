// Headless harness for the VLA driving simulator (simulation/).
//
// It reuses the simulator's own modules, unchanged: the car physics (car.js), the two maps
// (forkEnvironment.js, trackEnvironment.js) and the in-browser model (inference.js). The only difference from
// simulation/js/main.js is the clock: main.js advances the car by the real time between animation frames, while
// this harness advances it by a fixed 1/60 s per step. Runs are therefore deterministic and faster than real time.
//
// It does three jobs, called from run.mjs through Playwright:
//   recordEpisode(cfg)  a scripted expert drives one episode; 64x64 first-person frames + key labels are saved
//                       in the same format as the simulator's own recorder (datacollector.js)
//   evalEpisode(cfg)    a trained model.json drives one episode in closed loop, exactly as Autopilot does
//   topDown(cfg)        an overhead picture of a map, used as the background of trajectory plots

import * as THREE from 'three';
import { ForkEnvironment } from '../../simulation/js/forkEnvironment.js';
import { TrackEnvironment } from '../../simulation/js/trackEnvironment.js';
import { Car } from '../../simulation/js/car.js';
import { VLAInference } from '../../simulation/js/inference.js';

const S = 64;                       // frame size the model sees (datacollector.js CAPTURE_W/H)
const DT = 1 / 60;                  // fixed physics step
const ROAD_HALF_W = 5;              // both maps use ROAD_WIDTH = 10
const FORK_END_Z = -63;             // main.js ends a Fork Road run once the car passes z = -63
const SPACING = 0.5;                // metres between points of the expert's reference path
const INTENT_TEXT = { fork: ['Always take left', 'Always take right'], track: ['Drive'] };
// Same defaults as main.js (window.inferenceThresholds), read by inference.js
window.inferenceThresholds = { fwd: 0.50, leftMin: 0.40, rightMin: 0.35, turnDiff: 0.10 };

// ------------------------------------------------------------------ rendering (mirrors datacollector.js)

const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
renderer.setPixelRatio(1);
renderer.setSize(S, S, false);
const target = new THREE.WebGLRenderTarget(S, S, {
  minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, format: THREE.RGBAFormat,
});
const pixels = new Uint8Array(S * S * 4);
const pngCanvas = document.createElement('canvas');
pngCanvas.width = S; pngCanvas.height = S;
const pngCtx = pngCanvas.getContext('2d');

function renderFrame(w) {
  renderer.setRenderTarget(target);
  renderer.render(w.scene, w.cam);
  renderer.setRenderTarget(null);
  renderer.readRenderTargetPixels(target, 0, 0, S, S, pixels);
}

// CHW float tensor in [0, 1], rows flipped so row 0 is the top of the picture (datacollector._pixelsToTensor)
function frameTensor() {
  const t = new Float32Array(3 * S * S);
  for (let y = 0; y < S; y++) {
    const src = (S - 1 - y) * S * 4;
    for (let x = 0; x < S; x++) {
      const i = src + x * 4, d = y * S + x;
      t[d] = pixels[i] / 255; t[S * S + d] = pixels[i + 1] / 255; t[2 * S * S + d] = pixels[i + 2] / 255;
    }
  }
  return t;
}

// base64 PNG, as datacollector.capture() stores it
function framePNG() {
  const img = pngCtx.createImageData(S, S);
  for (let y = 0; y < S; y++) {
    const src = (S - 1 - y) * S * 4, dst = y * S * 4;
    for (let x = 0; x < S * 4; x++) img.data[dst + x] = pixels[src + x];
  }
  pngCtx.putImageData(img, 0, 0);
  return pngCanvas.toDataURL('image/png');
}

// ------------------------------------------------------------------ helpers

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const xz = (v) => ({ x: v.x, z: v.z });

// Resample a polyline to points SPACING metres apart (closed = loop back to the first point)
function resample(pts, closed = false) {
  const src = closed ? [...pts, pts[0]] : pts;
  const out = [{ ...src[0] }];
  let carry = 0;
  for (let i = 1; i < src.length; i++) {
    const a = src[i - 1], b = src[i];
    const seg = Math.hypot(b.x - a.x, b.z - a.z);
    if (seg < 1e-9) continue;
    let d = SPACING - carry;
    while (d <= seg) {
      out.push({ x: a.x + ((b.x - a.x) * d) / seg, z: a.z + ((b.z - a.z) * d) / seg });
      d += SPACING;
    }
    carry = seg - (d - SPACING);
  }
  if (closed) out.pop();   // the last point would duplicate the first
  return out;
}

// ------------------------------------------------------------------ worlds (one per map, built once)

const worlds = {};

function getWorld(map) {
  if (worlds[map]) return worlds[map];
  const scene = new THREE.Scene();
  const env = map === 'track' ? new TrackEnvironment(scene) : new ForkEnvironment(scene);
  const car = new Car(scene);
  const cam = new THREE.PerspectiveCamera(70, 16 / 9, 0.5, 200);   // main.js fpCamera: fov 70, near 0.5, far 200
  let paths, roads;
  if (map === 'fork') {
    // reference path for each instruction: approach (z 60 -> 30), the chosen branch, exit (z -40 -> -80)
    const approach = env.approachPts.filter((p) => p.z >= 30).map(xz);
    const exit = env.exitPts.filter((p) => p.z <= -40).map(xz);
    exit.push({ x: 0, z: -80 });                                      // run-out so the look-ahead never runs dry
    paths = {
      0: resample([...approach, ...env.leftPts.map(xz), ...exit]),    // 0 = "Always take left" (main.js select)
      1: resample([...approach, ...env.rightPts.map(xz), ...exit]),   // 1 = "Always take right"
    };
    roads = [env.approachPts, env.leftPts, env.rightPts, env.exitPts].map((p) => resample(p.map(xz)));
  } else {
    const loop = resample(env.curvePoints.slice(0, -1).map(xz), true);
    paths = { 0: loop };
    roads = [loop];
  }
  const w = { map, scene, env, car, cam, paths, roads, closed: map === 'track' };
  // Some scenery trees stand on the road itself (on the track, one tree is 2.3 m from the centre line at the
  // S-bend). A human steers around them, so the expert's reference path bends around them too.
  w.obstacles = env.colliders
    .map((c) => ({ x: (c.box.min.x + c.box.max.x) / 2, z: (c.box.min.z + c.box.max.z) / 2,
      size: Math.max(c.box.max.x - c.box.min.x, c.box.max.z - c.box.min.z) }))
    .filter((o) => o.size < 3 && distToRoad(w, o.x, o.z) < ROAD_HALF_W + 1);
  for (const k of Object.keys(paths)) paths[k] = avoid(paths[k], w.obstacles, w.closed);
  worlds[map] = w;
  return w;
}

// Shift the reference path sideways (a smooth bump, sigma = 6 m) so it passes at least CLEAR metres from each
// obstacle, staying inside the road.
function avoid(path, obstacles, closed) {
  const CLEAR = 3.4, SIGMA = 6 / SPACING, n = path.length;
  const offset = new Float64Array(n);
  const normal = (i) => {                       // driver's left of the path direction at point i
    const a = path[closed ? (i - 1 + n) % n : Math.max(0, i - 1)], b = path[closed ? (i + 1) % n : Math.min(n - 1, i + 1)];
    const h = Math.atan2(b.x - a.x, b.z - a.z);
    return { x: Math.cos(h), z: -Math.sin(h) };
  };
  for (const o of obstacles) {
    let j = 0, bd = Infinity;
    for (let i = 0; i < n; i++) { const d = (path[i].x - o.x) ** 2 + (path[i].z - o.z) ** 2; if (d < bd) { bd = d; j = i; } }
    const nj = normal(j);
    const s = (o.x - path[j].x) * nj.x + (o.z - path[j].z) * nj.z;     // obstacle's offset to the left of the path
    if (Math.abs(s) >= CLEAR) continue;
    const shift = (s >= 0 ? -1 : 1) * (CLEAR - Math.abs(s));            // move away from it
    for (let k = -4 * SIGMA; k <= 4 * SIGMA; k++) {
      let i = j + k;
      if (closed) i = ((i % n) + n) % n; else if (i < 0 || i >= n) continue;
      offset[i] += shift * Math.exp(-(k * k) / (2 * SIGMA * SIGMA));
    }
  }
  return path.map((p, i) => {
    const nm = normal(i), off = Math.max(-3.6, Math.min(3.6, offset[i]));
    return { x: p.x + off * nm.x, z: p.z + off * nm.z };
  });
}

function distToRoad(w, x, z) {
  let best = Infinity;
  for (const road of w.roads) for (const p of road) {
    const d = (p.x - x) ** 2 + (p.z - z) ** 2;
    if (d < best) best = d;
  }
  return Math.sqrt(best);
}

// Place the car at the start (fork: the simulator's start; track: any point on the loop) with a small random
// offset across the road and in heading. Returns the path index the car starts at.
function placeCar(w, cfg, rand) {
  const path = w.paths[cfg.instruction || 0];
  let i0 = 0;
  if (cfg.randomStart) {
    // track: anywhere on the loop; fork: anywhere before the last 8 m of road (z = -63 ends the run)
    const last = w.closed ? path.length : path.findIndex((p) => p.z < FORK_END_Z + 8);
    i0 = Math.floor(rand() * last);
  }
  const p = path[i0], q = path[(i0 + 4) % path.length];
  const heading = Math.atan2(q.x - p.x, q.z - p.z);
  const lat = (rand() * 2 - 1) * (cfg.maxLateral ?? 0);
  const dh = (rand() * 2 - 1) * (cfg.maxHeading ?? 0);
  // driver's left of heading h is (cos h, -sin h) in (x, z)
  const pos = new THREE.Vector3(p.x + lat * Math.cos(heading), 0, p.z - lat * Math.sin(heading));
  w.car.reset(pos, heading + dh);
  w.car.speed = cfg.startSpeed ?? 0;
  w.cam.aspect = cfg.aspect ?? 16 / 9;
  w.cam.updateProjectionMatrix();
  return i0;
}

function snapCamera(w) {
  w.cam.position.copy(w.car.getFPVCameraPosition());
  w.cam.lookAt(w.car.getFPVLookAt());
}

// Track progress along the reference path: nearest point in a window ahead of the last one
function updateProgress(w, path, st) {
  const n = path.length, car = w.car;
  let best = st.idx, bd = Infinity;
  for (let k = -20; k <= 80; k++) {
    let j = st.idx + k;
    if (w.closed) j = ((j % n) + n) % n;
    else if (j < 0 || j >= n) continue;
    const d = (path[j].x - car.position.x) ** 2 + (path[j].z - car.position.z) ** 2;
    if (d < bd) { bd = d; best = j; }
  }
  let delta = best - st.idx;
  if (w.closed) { if (delta > n / 2) delta -= n; if (delta < -n / 2) delta += n; }
  st.progress += delta;
  st.idx = best;
  return Math.sqrt(bd);
}

const ahead = (w, path, i, k) => (w.closed ? (i + k) % path.length : Math.min(i + k, path.length - 1));

// ------------------------------------------------------------------ scripted expert (privileged: it knows the map)

// Pure pursuit on the reference path with the simulator's binary keys, like a human with arrow keys:
// steer left/right when the look-ahead point is off to that side, ease off the throttle before bends.
function expertKeys(w, path, st, cfg) {
  const car = w.car;
  const v = Math.abs(car.speed);
  const look = Math.round((cfg.lookBase + cfg.lookGain * v) / SPACING);
  const tgt = path[ahead(w, path, st.idx, look)];
  const err = wrap(Math.atan2(tgt.x - car.position.x, tgt.z - car.position.z) - car.heading);
  // how much the road turns over the next ~20 m
  const a0 = ahead(w, path, st.idx, 4), a1 = ahead(w, path, st.idx, 5);
  const b0 = ahead(w, path, st.idx, 44), b1 = ahead(w, path, st.idx, 45);
  const h1 = Math.atan2(path[a1].x - path[a0].x, path[a1].z - path[a0].z);
  const h2 = Math.atan2(path[b1].x - path[b0].x, path[b1].z - path[b0].z);
  const bend = Math.min(1, Math.abs(wrap(h2 - h1)) / 1.2);
  return {
    // like the human recordings (forward held in ~90% of frames): keep the throttle down (car.js caps the speed
    // at 18 m/s) and lift off only when a sharp bend is coming and the car is still fast
    forward: !(bend > cfg.sharpBend && v > cfg.vMin),
    backward: false,
    left: err > cfg.deadband,
    right: err < -cfg.deadband,
  };
}

const EXPERT_DEFAULTS = { lookBase: 5, lookGain: 0.35, deadband: 0.03, sharpBend: 0.75, vMin: 12 };

// ------------------------------------------------------------------ one episode (expert or model)

function runEpisode(cfg, decide) {
  const w = getWorld(cfg.map);
  const rand = mulberry32(cfg.seed);
  const instr = cfg.instruction || 0;
  const path = w.paths[instr];
  const st = { idx: placeCar(w, cfg, rand), progress: 0 };
  const lapLen = path.length;
  const maxSteps = Math.round((cfg.maxSeconds ?? (w.map === 'track' ? 90 : 30)) / DT);
  const out = { collided: false, lost: false, goal: false, steps: 0, trace: [], maxDev: 0, offRoadSteps: 0, minX: 0, maxX: 0 };
  let stopped = 0;
  snapCamera(w);
  for (let step = 0; step < maxSteps; step++) {
    // 1) decide keys from the current frame / state (main.js: inference runs after the camera snap)
    decide(w, path, st, step, rand);
    // 2) physics, exactly as main.js animate(): car.update(dt, colliders)
    w.car.update(DT, w.env.colliders);
    snapCamera(w);
    out.steps = step + 1;
    const { x, z } = w.car.position;
    updateProgress(w, path, st);
    const dev = distToRoad(w, x, z);
    out.maxDev = Math.max(out.maxDev, dev);
    if (dev > ROAD_HALF_W) out.offRoadSteps++;
    if (z < 20 && z > -30) { out.minX = Math.min(out.minX, x); out.maxX = Math.max(out.maxX, x); }
    if (step % 6 === 0) out.trace.push([+x.toFixed(2), +z.toFixed(2)]);
    if (w.car.collided) {                                              // main.js resets the car on any collision
      out.collided = true;
      // which collider: one whose box touches car.js's (axis-aligned) collision box, grown by 0.5 m
      const hw = 2.2 / 2 + 0.3 + 0.5, hl = 4.0 / 2 + 0.1 + 0.5;
      for (const c of w.env.colliders) {
        const b = c.box;
        if (b.min.x <= x + hw && b.max.x >= x - hw && b.min.z <= z + hl && b.max.z >= z - hl) {
          const cx = (b.min.x + b.max.x) / 2, cz = (b.min.z + b.max.z) / 2;
          out.hit = { x: +x.toFixed(2), z: +z.toFixed(2), cx: +cx.toFixed(2), cz: +cz.toFixed(2),
            sx: +(b.max.x - b.min.x).toFixed(2), sz: +(b.max.z - b.min.z).toFixed(2), roadDist: +distToRoad(w, cx, cz).toFixed(2) };
          break;
        }
      }
      break;
    }
    // lost: more than 12 m from any road, where no run can still succeed (ends failing trials early)
    if (cfg.lostDist && dev > cfg.lostDist) { out.lost = true; break; }
    if (w.map === 'fork' && z < FORK_END_Z) { out.goal = true; break; }
    if (w.map === 'track' && st.progress >= lapLen) { out.goal = true; break; }
    stopped = Math.abs(w.car.speed) < 0.05 ? stopped + 1 : 0;
    if (stopped > 3 / DT) break;                                       // stuck for 3 s
  }
  out.trace.push([+w.car.position.x.toFixed(2), +w.car.position.z.toFixed(2)]);
  out.seconds = +(out.steps * DT).toFixed(2);
  out.branch = out.minX < -8 ? 'left' : out.maxX > 8 ? 'right' : 'none';
  out.lapFraction = +(st.progress / lapLen).toFixed(3);
  out.offRoadFrac = +(out.offRoadSteps / Math.max(1, out.steps)).toFixed(4);
  out.maxDev = +out.maxDev.toFixed(2);
  return out;
}

// Expert episode with optional DART-style noise (Laskey et al. 2017): now and then the executed steering is
// replaced by a random key for a moment, while the label stays what the expert wants to do. The recording then
// shows the car drifting off the line together with the correction that brings it back.
function recordEpisode(cfg) {
  const ex = { ...EXPERT_DEFAULTS, ...(cfg.expert || {}) };
  const every = cfg.recordEvery ?? 2;
  const samples = [];
  let perturbLeft = 0, perturbKey = null;
  const res = runEpisode(cfg, (w, path, st, step, rand) => {
    const keys = expertKeys(w, path, st, ex);
    if (perturbLeft <= 0 && rand() < (cfg.noiseRate ?? 0) * DT) {
      const [d0, d1] = cfg.noiseDur ?? [0.08, 0.25];               // seconds of wrong steering
      perturbLeft = Math.round((d0 + (d1 - d0) * rand()) / DT);
      perturbKey = rand() < 0.5 ? 'left' : 'right';
    }
    const exec = { ...keys };
    if (perturbLeft > 0) {
      perturbLeft--;
      exec.left = perturbKey === 'left'; exec.right = perturbKey === 'right';
    }
    if (step % every === 0 && step > 0) {
      renderFrame(w);
      samples.push({
        timestamp: +(step * DT * 1000).toFixed(1),
        image: framePNG(),
        language_id: cfg.instruction || 0,
        language_text: INTENT_TEXT[cfg.map][cfg.instruction || 0],
        actions: { forward: +keys.forward, backward: 0, left: +keys.left, right: +keys.right },
        speed: w.car.speed / 18,
        steering: w.car.steeringAngle,
        episode: cfg.episode,
        perturbed: perturbLeft > 0 ? 1 : 0,
        x: +w.car.position.x.toFixed(2), z: +w.car.position.z.toFixed(2),
      });
    }
    w.car.setControls(exec.forward, false, exec.left, exec.right);
  });
  return { samples, info: res };
}

// ------------------------------------------------------------------ closed loop with a trained model.json

const models = {};

async function loadModel(name, jsonText) {
  const inf = new VLAInference();
  const info = await inf.loadJSONModel({ name: `${name}.json`, text: async () => jsonText });
  models[name] = inf;
  return info;
}

function evalEpisode(cfg) {
  const inf = models[cfg.model];
  if (!inf) throw new Error(`model ${cfg.model} not loaded`);
  let infMs = 0, calls = 0;
  const res = runEpisode(cfg, (w) => {
    renderFrame(w);
    const t0 = performance.now();
    const r = inf.predict(frameTensor(), cfg.instruction || 0);
    infMs += performance.now() - t0; calls++;
    // main.js runInference(): default to forward if nothing is predicted
    const a = r.actions;
    const fwd = a.forward || (!a.backward && !a.left && !a.right);
    w.car.setControls(fwd, a.backward, a.left, a.right);
  });
  res.msPerInference = +(infMs / Math.max(1, calls)).toFixed(3);
  return res;
}

// A frame from a given pose (for figures and the Grad-CAM examples)
function frameAt(cfg) {
  const w = getWorld(cfg.map);
  w.car.reset(new THREE.Vector3(cfg.x, 0, cfg.z), cfg.heading);
  w.cam.aspect = cfg.aspect ?? 16 / 9;
  w.cam.updateProjectionMatrix();
  snapCamera(w);
  renderFrame(w);
  return framePNG();
}

// Overhead orthographic picture of a map: +x to the right, -z up (the direction the fork is driven)
function topDown(cfg) {
  const w = getWorld(cfg.map);
  const { x0, x1, z0, z1, px } = cfg;
  const pz = Math.round((px * (z1 - z0)) / (x1 - x0));
  const cam = new THREE.OrthographicCamera(-(x1 - x0) / 2, (x1 - x0) / 2, (z1 - z0) / 2, -(z1 - z0) / 2, 1, 500);
  cam.up.set(0, 0, -1);
  cam.position.set((x0 + x1) / 2, 200, (z0 + z1) / 2);
  cam.lookAt((x0 + x1) / 2, 0, (z0 + z1) / 2);
  w.car.group.visible = false;
  const fog = w.scene.fog;
  w.scene.fog = null;                              // the maps' fog starts at 100 m and would wash out the view
  const rt = new THREE.WebGLRenderTarget(px, pz);
  const buf = new Uint8Array(px * pz * 4);
  renderer.setRenderTarget(rt);
  renderer.render(w.scene, cam);
  renderer.setRenderTarget(null);
  renderer.readRenderTargetPixels(rt, 0, 0, px, pz, buf);
  w.scene.fog = fog;
  w.car.group.visible = true;
  const c = document.createElement('canvas');
  c.width = px; c.height = pz;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(px, pz);
  for (let y = 0; y < pz; y++) {
    const src = (pz - 1 - y) * px * 4, dst = y * px * 4;
    for (let x = 0; x < px * 4; x++) img.data[dst + x] = buf[src + x];
  }
  ctx.putImageData(img, 0, 0);
  return { png: c.toDataURL('image/png'), extent: [x0, x1, z0, z1] };
}

function pathFor(map, instruction = 0) {
  return getWorld(map).paths[instruction];
}

const obstaclesFor = (map) => getWorld(map).obstacles;

window.harness = { recordEpisode, evalEpisode, loadModel, frameAt, topDown, pathFor, obstaclesFor };
window.harnessReady = true;
document.getElementById('status').textContent = 'ready';
