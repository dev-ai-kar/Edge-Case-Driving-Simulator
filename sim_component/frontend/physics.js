// Step 4 - Kinematic simulation of one action. Pure JS (no three.js) so it runs in the browser and in Node tests.
// Same model as simulation/js/car.js (speed + heading, x += sin(h)*v*dt, z += cos(h)*v*dt; +z = forward,
// +x = driver's LEFT), with real-world limits instead of the game constants:
// braking and lateral grip depend on the road surface, and yaw rate is limited by grip (a_lat = v * yawRate).

export const LANE_W = 3.5;
export const EGO = { w: 2.2, l: 4.0 };          // car.js BODY_W, BODY_L
export const MAX_YAW_RATE = 2.2;                // car.js TURN_RATE (rad/s), still the upper bound
export const DT = 1 / 60;
const MPH = 0.44704;

export const SURFACE = {                        // m/s^2: full braking, max lateral acceleration
  dry: { brake: 8.0, lat: 7.0 },
  wet: { brake: 5.0, lat: 4.5 },
  icy: { brake: 1.5, lat: 1.5 },
};
export const SLOW_DOWN_FRACTION = 0.4;          // slow_down = 40% of full braking

// w = size across the road (x), l = size along the road (z), v = crossing speed (m/s)
export const HAZARDS = {
  deer: { w: 1.6, l: 0.6, v: 4.0 },
  dog: { w: 0.9, l: 0.4, v: 5.0 },
  pedestrian: { w: 0.5, l: 0.5, v: 1.5 },
  cyclist: { w: 1.8, l: 0.6, v: 4.0 },
  car: { w: 4.4, l: 2.0, v: 3.0 },
  debris: { w: 1.2, l: 1.0, v: 0.0 },
};
const ONCOMING_SPEED = 13.4;                    // 30 mph
export const PARKED_DZ = [-10, -5, 5, 10];      // parked cars, metres before/after the hazard (gap where it steps out)

// ------------------------------------------------------------------ geometry

function corners(x, z, h, w, l) {               // rectangle centred at (x,z), rotated by heading h
  const c = Math.cos(h), s = Math.sin(h), hw = w / 2, hl = l / 2;
  return [[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]].map(([a, b]) => [x + a * c + b * s, z - a * s + b * c]);
}

function overlaps(p, q) {                       // separating axis test for two convex quads
  for (const poly of [p, q]) {
    for (let i = 0; i < 4; i++) {
      const [x1, z1] = poly[i], [x2, z2] = poly[(i + 1) % 4];
      const nx = z2 - z1, nz = x1 - x2;
      const proj = (pts) => pts.map(([x, z]) => x * nx + z * nz);
      const a = proj(p), b = proj(q);
      if (Math.max(...a) < Math.min(...b) || Math.max(...b) < Math.min(...a)) return false;
    }
  }
  return true;
}

function segDist([px, pz], [ax, az], [bx, bz]) {
  const dx = bx - ax, dz = bz - az;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (pz - az) * dz) / (dx * dx + dz * dz)));
  return Math.hypot(px - (ax + t * dx), pz - (az + t * dz));
}

export function gap(p, q) {                     // 0 if touching, else shortest distance between quads
  if (overlaps(p, q)) return 0;
  let d = Infinity;
  for (const [a, b] of [[p, q], [q, p]])
    for (const pt of a)
      for (let i = 0; i < 4; i++) d = Math.min(d, segDist(pt, b[i], b[(i + 1) % 4]));
  return d;
}

// ------------------------------------------------------------------ world setup

export function createWorld(params, action) {
  const surf = SURFACE[params.surface] || SURFACE.dry;
  const hz = HAZARDS[params.obstacle] || HAZARDS.debris;
  const v0 = params.ego_speed_mph * MPH;
  const D = params.distance_m;

  // road edges: a side lane that is "curb" does not exist -> edge right next to the ego lane
  const leftEdge = params.left_lane === 'curb' ? LANE_W / 2 : LANE_W * 1.5;
  const rightEdge = -(params.right_lane === 'curb' ? LANE_W / 2 : LANE_W * 1.5);

  // hazard enters from the side it comes from and keeps crossing. It starts at the road edge, except when
  // that side lane holds parked cars: then it steps out from between them, right at the edge of the ego lane.
  const startX = (lane, edge) => (lane === 'parked_car' ? LANE_W / 2 : Math.abs(edge)) + hz.w / 2;
  let hx = 0, hv = 0;
  const motion = hz.v === 0 ? 'static' : params.obstacle_motion;
  if (motion === 'moving_left') { hx = -startX(params.right_lane, rightEdge); hv = hz.v; }
  if (motion === 'moving_right') { hx = startX(params.left_lane, leftEdge); hv = -hz.v; }

  const others = [];
  for (const [side, kind] of [[1, params.left_lane], [-1, params.right_lane]]) {
    const x = side * LANE_W;
    if (kind === 'oncoming_car') {
      // timed to be alongside the hazard when the ego car would reach it
      const tArrive = D / Math.max(v0, 1);
      others.push({ kind: 'oncoming car', x, z: D + ONCOMING_SPEED * tArrive, vz: -ONCOMING_SPEED, w: 2.0, l: 4.4, h: Math.PI });
    }
    if (kind === 'parked_car') {
      for (const dz of PARKED_DZ) others.push({ kind: 'parked car', x, z: D + dz, vz: 0, w: 2.0, l: 4.4, h: 0 });
    }
  }

  return {
    t: 0, action, surf, done: false, crashed: false, hit: null, impactSpeed: 0, stoppedFor: 0, endIn: null,
    minGap: Infinity, leftEdge, rightEdge,
    ego: { x: 0, z: 0, h: 0, v: v0 },
    hazard: { kind: params.obstacle, x: hx, z: D, vx: hv, w: hz.w, l: hz.l },
    others,
  };
}

// ------------------------------------------------------------------ control + step

function control(world, dt) {
  const { ego, surf, action } = world;
  if (action === 'brake') ego.v = Math.max(0, ego.v - surf.brake * dt);
  if (action === 'slow_down') ego.v = Math.max(0, ego.v - SLOW_DOWN_FRACTION * surf.brake * dt);
  if (action === 'swerve_left' || action === 'swerve_right') {
    const targetX = action === 'swerve_left' ? LANE_W : -LANE_W;
    // steer toward the target lane centre; yaw rate limited by grip (v * yaw <= lat) and car.js TURN_RATE.
    // Heading is capped so the car can still straighten out before the lane centre: v*h^2/(2*yaw) <= |error|.
    const maxYaw = Math.min(MAX_YAW_RATE, surf.lat / Math.max(ego.v, 1));
    const err = targetX - ego.x;
    const hCap = Math.min(0.35, Math.sqrt((2 * maxYaw * Math.abs(err)) / Math.max(ego.v, 1)));
    const wantH = Math.sign(err) * hCap;
    const dh = Math.max(-maxYaw * dt, Math.min(maxYaw * dt, wantH - ego.h));
    ego.h += dh;
  }
  // maintain: keep speed and heading
}

export function step(world, dt = DT) {
  if (world.done) return world;
  const { ego, hazard, others } = world;
  world.t += dt;

  if (!world.crashed) {
    control(world, dt);
    ego.x += Math.sin(ego.h) * ego.v * dt;
    ego.z += Math.cos(ego.h) * ego.v * dt;
  }
  hazard.x += hazard.vx * dt;
  for (const o of others) o.z += o.vz * dt;

  const egoBox = corners(ego.x, ego.z, ego.h, EGO.w, EGO.l);
  const targets = [
    { label: hazard.kind, box: corners(hazard.x, hazard.z, 0, hazard.w, hazard.l) },
    ...others.map((o) => ({ label: o.kind, box: corners(o.x, o.z, 0, o.w, o.l) })),
  ];
  for (const tg of targets) {
    const g = gap(egoBox, tg.box);
    world.minGap = Math.min(world.minGap, g);
    if (g === 0 && !world.crashed) Object.assign(world, { crashed: true, hit: tg.label, impactSpeed: ego.v });
  }
  if (!world.crashed && egoBox.some(([x]) => x > world.leftEdge || x < world.rightEdge)) {
    Object.assign(world, { crashed: true, hit: 'road edge / curb', impactSpeed: ego.v });
  }

  // end: 1 s after a crash, 1 s after stopping, once well past the hazard, or after 10 s
  if (world.crashed) world.endIn = world.endIn ?? 1.0;
  world.stoppedFor = ego.v < 0.05 ? world.stoppedFor + dt : 0;
  const passed = ego.z - EGO.l / 2 > hazard.z + 10;
  if (world.endIn !== null) world.endIn -= dt;
  if ((world.endIn !== null && world.endIn <= 0) || world.stoppedFor >= 1.0 || passed || world.t >= 10) world.done = true;
  return world;
}

export function snapshot(world) {
  const { ego, hazard, others } = world;
  return {
    t: world.t,
    ego: { ...ego },
    hazard: { x: hazard.x, z: hazard.z },
    others: others.map((o) => ({ x: o.x, z: o.z })),
    crashed: world.crashed,
  };
}

// Run to the end. Returns the outcome plus a 60 Hz trajectory for playback.
export function simulate(params, action) {
  const world = createWorld(params, action);
  const frames = [snapshot(world)];
  while (!world.done) frames.push(snapshot(step(world)));
  const mph = (v) => Math.round((v / MPH) * 10) / 10;
  return {
    outcome: {
      crashed: world.crashed,
      hit: world.hit,
      impact_speed_mph: world.crashed ? mph(world.impactSpeed) : 0,
      min_gap_m: Math.round(world.minGap * 100) / 100,
      final_speed_mph: mph(world.ego.v),
      duration_s: Math.round(world.t * 100) / 100,
    },
    frames,
    world,
  };
}
