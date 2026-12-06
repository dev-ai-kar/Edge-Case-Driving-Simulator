// Draws one simulated run with three.js and plays it back in real time, capturing frames for the replay GIF.
import * as THREE from 'three';
import { Car } from './car.js';
import { LANE_W, DT, EGO } from './physics.js';
import { RoadMap, strip } from './roads.js';

const W = 480, H = 270;          // render + capture size
const CAPTURE_EVERY = 6;         // 60 Hz sim -> 10 fps replay

const HAZARD_COLOR = { deer: 0x8b5a2b, dog: 0xc8a165, pedestrian: 0xffd23f, cyclist: 0x3fa7ff, car: 0x9aa0a6, debris: 0x555555 };

function box(w, h, l, color) {
  return new THREE.Mesh(new THREE.BoxGeometry(w, h, l), new THREE.MeshBasicMaterial({ color }));
}

function hazardMesh(kind, w, l) {
  const g = new THREE.Group();
  const c = HAZARD_COLOR[kind] ?? 0xff00ff;
  if (kind === 'pedestrian') {
    const body = box(0.5, 1.2, 0.35, c); body.position.y = 0.9; g.add(body);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.2, 12, 8), new THREE.MeshBasicMaterial({ color: 0xf1c27d }));
    head.position.y = 1.75; g.add(head);
  } else if (kind === 'deer' || kind === 'dog') {
    const hgt = kind === 'deer' ? 1.0 : 0.45;
    const body = box(w, hgt * 0.6, l, c); body.position.y = hgt; g.add(body);
    for (const sx of [-w / 2 + 0.1, w / 2 - 0.1]) for (const sz of [-l / 3, l / 3]) {
      const leg = box(0.08, hgt, 0.08, c); leg.position.set(sx, hgt / 2, sz); g.add(leg);
    }
    const head = box(0.3, 0.3, 0.3, c); head.position.set(w / 2, hgt * 1.35, 0); head.name = 'head'; g.add(head);
  } else if (kind === 'cyclist') {
    const bike = box(w, 0.9, 0.15, 0x222222); bike.position.y = 0.5; g.add(bike);
    const rider = box(0.4, 0.9, 0.4, c); rider.position.y = 1.4; g.add(rider);
  } else {
    const b = box(w, kind === 'car' ? 1.4 : 0.5, l, c); b.position.y = kind === 'car' ? 0.7 : 0.25; g.add(b);
  }
  return g;
}

export class RunView {
  constructor(container, params, world, frames, label, action) {
    this.frames = frames;
    this.action = action;
    this.hz = { kind: world.hazard.kind, l: world.hazard.l };
    this.vmax = Math.max(...frames.map((f) => f.ego.v), 1);
    // three.js renders off-screen; the visible 2D canvas = 3D frame + HUD (so the HUD is in the GIF too)
    this.glCanvas = document.createElement('canvas');
    this.canvas = document.createElement('canvas');
    this.canvas.width = W; this.canvas.height = H;
    this.ctx = this.canvas.getContext('2d');
    container.appendChild(this.canvas);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.glCanvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(W, H, false);

    const night = !!params.night;
    const scene = (this.scene = new THREE.Scene());
    scene.background = new THREE.Color(night ? 0x0b1020 : 0x9ec9e8);
    scene.fog = new THREE.Fog(scene.background, 40, night ? 70 : 140);
    this.camera = new THREE.PerspectiveCamera(55, W / H, 0.5, 300);

    // map: straight (own ground), city grid or curved track (original repo scenery), road drawn on top
    const map = (this.map = new RoadMap(params.road || 'straight', scene, night));
    if (map.ownGround) {
      const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400),
        new THREE.MeshBasicMaterial({ color: night ? 0x14241a : 0x4c7a3d }));
      ground.rotation.x = -Math.PI / 2; ground.position.y = -0.02; scene.add(ground);
    }
    const roadColor = { dry: 0x3a3a3a, wet: 0x262b33, icy: 0xb9c7d6 }[params.surface] ?? 0x3a3a3a;
    const Z0 = -20, Z1 = 170, Y = 0.06;
    scene.add(strip(map, world.rightEdge, world.leftEdge, Z0, Z1, Y, roadColor));

    // lane lines (dashed between lanes, solid edges, raised curb where a side is "curb")
    for (const x of [LANE_W / 2, -LANE_W / 2]) {
      if (x > 0 && params.left_lane === 'curb') continue;
      if (x < 0 && params.right_lane === 'curb') continue;
      for (let z = Z0; z < Z1; z += 6) scene.add(strip(map, x - 0.075, x + 0.075, z, z + 3, Y + 0.01, 0xffffff));
    }
    for (const [x, side] of [[world.leftEdge, params.left_lane], [world.rightEdge, params.right_lane]]) {
      const out = x > 0 ? 1 : -1;
      if (side === 'curb') scene.add(strip(map, x + (out > 0 ? 0 : -0.4), x + (out > 0 ? 0.4 : 0), Z0, Z1, 0.15, 0xd0d0d0));
      else scene.add(strip(map, x - 0.1, x + 0.1, Z0, Z1, Y + 0.01, 0xffffff));
    }

    // actors: ego uses car.js mesh; side-lane cars too (blue oncoming, grey parked)
    this.ego = new Car(scene, { input: false });
    this.hazard = hazardMesh(world.hazard.kind, world.hazard.w, world.hazard.l);
    this.hazardYaw = world.hazard.vx < 0 ? Math.PI : 0;   // face direction of travel
    scene.add(this.hazard);
    this.others = world.others.map((o) => {
      const car = new Car(scene, o.kind === 'oncoming car' ? { input: false, color: 0x2f6fd6, roof: 0x1f4fa6 } : { input: false, color: 0x8a8a8a, roof: 0x6a6a6a });
      car.yaw = o.h;
      return car;
    });
    if (night) {   // headlight beam
      const beam = new THREE.Mesh(new THREE.PlaneGeometry(4, 22),
        new THREE.MeshBasicMaterial({ color: 0xfff3b0, transparent: true, opacity: 0.18 }));
      beam.rotation.x = -Math.PI / 2; beam.position.set(0, 0.09, 13); this.ego.group.add(beam);
    }
    this.flash = new THREE.Mesh(new THREE.RingGeometry(2.2, 3.0, 32),
      new THREE.MeshBasicMaterial({ color: 0xff2020, transparent: true, opacity: 0.85, side: THREE.DoubleSide }));
    this.flash.rotation.x = -Math.PI / 2; this.flash.visible = false; scene.add(this.flash);

    this.badge = document.createElement('div');
    this.badge.className = 'badge';
    this.badge.textContent = label;
    container.appendChild(this.badge);
  }

  draw(i) {
    const f = this.frames[Math.min(i, this.frames.length - 1)];
    const m = this.map;
    const place = (obj, x, z, yaw, y = 0) => {
      const p = m.toWorld(x, z);
      obj.position.set(p.x, y, p.z);
      obj.rotation.y = p.theta + yaw;
    };
    place(this.ego.group, f.ego.x, f.ego.z, f.ego.h);
    place(this.hazard, f.hazard.x, f.hazard.z, this.hazardYaw);
    f.others.forEach((o, k) => place(this.others[k].group, o.x, o.z, this.others[k].yaw));
    if (f.crashed && !this.flash.visible) {
      this.flash.visible = true;
      const p = m.toWorld(f.ego.x, f.ego.z + 1.5);
      this.flash.position.set(p.x, 0.12, p.z);
    }
    const cam = m.toWorld(f.ego.x * 0.6, f.ego.z - 13), look = m.toWorld(f.ego.x * 0.6, f.ego.z + 14);
    this.camera.position.set(cam.x, 11, cam.z);
    this.camera.lookAt(look.x, 0, look.z);
    this.renderer.render(this.scene, this.camera);
    this.ctx.drawImage(this.glCanvas, 0, 0);
    this.hud(i);
  }

  // Running metrics: speed (+ sparkline), control state, gap to hazard, hazard side offset, time
  hud(i) {
    const f = this.frames[Math.min(i, this.frames.length - 1)];
    const prev = this.frames[Math.max(0, Math.min(i, this.frames.length - 1) - 1)];
    const ctx = this.ctx, x0 = 8, y0 = H - 92, w = 178, h = 84;
    ctx.fillStyle = 'rgba(0,0,0,0.62)';
    ctx.fillRect(x0, y0, w, h);

    const mph = f.ego.v / 0.44704;
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 22px sans-serif';
    ctx.fillText(`${mph.toFixed(0)}`, x0 + 8, y0 + 26);
    const numW = ctx.measureText(`${mph.toFixed(0)}`).width;
    ctx.font = '11px sans-serif';
    ctx.fillText('mph', x0 + 8 + numW + 4, y0 + 26);

    // control state
    let ctl = 'HOLD SPEED', col = '#9ad';
    if (f.crashed) { ctl = 'CRASHED'; col = '#ff5a5a'; }
    else if ((this.action === 'brake' || this.action === 'slow_down') && f.ego.v > 0.05) {
      ctl = this.action === 'brake' ? 'BRAKE 100%' : 'BRAKE 40%'; col = '#ff9f43';
    } else if (this.action.startsWith('swerve') && Math.abs(f.ego.h - prev.ego.h) > 1e-5) {
      ctl = f.ego.h - prev.ego.h > 0 ? 'STEER LEFT' : 'STEER RIGHT'; col = '#ffd23f';
    } else if (this.action.startsWith('swerve')) { ctl = 'LANE KEEP'; }
    else if (f.ego.v <= 0.05) { ctl = 'STOPPED'; col = '#6ee07a'; }
    ctx.font = 'bold 12px sans-serif';
    ctx.fillStyle = col;
    ctx.fillText(ctl, x0 + 80, y0 + 18);

    // gap to hazard along the road, and how far it is to the side of the car
    const gap = f.hazard.z - this.hz.l / 2 - (f.ego.z + EGO.l / 2);
    const side = f.hazard.x - f.ego.x;
    ctx.font = '11px sans-serif';
    ctx.fillStyle = '#ddd';
    const gapTxt = gap > -(this.hz.l + EGO.l) ? `${Math.max(0, gap).toFixed(1)} m ahead` : 'passed';
    ctx.fillText(`${this.hz.kind}: ${gapTxt}`, x0 + 80, y0 + 33);
    ctx.fillText(Math.abs(side) < 0.05 ? 'centred on car' : `${Math.abs(side).toFixed(1)} m ${side > 0 ? 'left' : 'right'}`,
      x0 + 80, y0 + 47);
    ctx.fillText(`t = ${f.t.toFixed(1)} s`, x0 + 8, y0 + 47);

    // speed sparkline
    const gx = x0 + 8, gy = y0 + 78, gw = w - 16, gh = 22, n = this.frames.length - 1;
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.strokeRect(gx, gy - gh, gw, gh);
    ctx.beginPath();
    ctx.strokeStyle = '#4fc3f7';
    for (let k = 0; k <= Math.min(i, n); k += 2) {
      const px = gx + (k / Math.max(n, 1)) * gw, py = gy - (this.frames[k].ego.v / this.vmax) * (gh - 2);
      k === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  capture() {
    return this.canvas.toDataURL('image/jpeg', 0.75).split(',')[1];
  }
}

// Play several runs side by side in real time. Resolves with captured JPEG frames per run.
export function playAll(views) {
  return new Promise((resolve) => {
    const n = Math.max(...views.map((v) => v.frames.length));
    const captured = views.map(() => []);
    let i = 0, start = null;
    const tick = (now) => {
      start ??= now;
      const target = Math.min(n - 1, Math.floor((now - start) / 1000 / DT));
      while (i <= target) {           // draw every sim step we owe, capture every 6th
        if (i % CAPTURE_EVERY === 0 || i === n - 1) views.forEach((v, k) => { v.draw(i); captured[k].push(v.capture()); });
        i++;
      }
      views.forEach((v) => v.draw(target));
      if (i >= n) resolve(captured);
      else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}
