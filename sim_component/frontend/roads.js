// Maps scenario (road) coordinates to world coordinates for each map.
// Physics (physics.js) always works in road coordinates: z = distance along the road, x = sideways (+ = left).
//   straight: identity.
//   city:     identity; the city grid (environment.js) is shifted so one of its streets runs under the scenario.
//   curvy:    the road follows trackEnvironment.js's spline; (x, z) -> curve point at arc length s0 + z,
//             pushed x metres along the curve's left normal. The bend is visual only (not in the physics).
import * as THREE from 'three';
import { Environment } from './environment.js';
import { TrackEnvironment } from './trackEnvironment.js';

const CITY_STREET_X = -26;   // environment.js vertical road at x = -26
const CITY_START_Z = -100;   // scenario z = 0 sits here on that street

export class RoadMap {
  constructor(kind, scene, night) {
    this.kind = kind;
    this.scenery = new THREE.Group();
    if (kind === 'city') {
      new Environment(this.scenery);
      this.scenery.position.set(-CITY_STREET_X, 0, -CITY_START_Z);
    } else if (kind === 'curvy') {
      const env = new TrackEnvironment(this.scenery);
      this.curve = env.curve;
      this.L = this.curve.getLength();
      this.s0 = gentlestStart(this.curve, this.L);
    }
    if (night) {   // the original maps are drawn for daytime; dim them
      this.scenery.traverse((o) => o.material?.color?.multiplyScalar(0.3));
    }
    scene.add(this.scenery);
  }

  get ownGround() { return this.kind === 'straight'; }

  // road coords -> world {x, z, theta}; theta = road heading (0 = +z), add the car's own heading on top
  toWorld(x, z) {
    if (this.kind !== 'curvy') return { x, z, theta: 0 };
    const u = (((this.s0 + z) % this.L) + this.L) % this.L / this.L;
    const p = this.curve.getPointAt(u), t = this.curve.getTangentAt(u);
    const theta = Math.atan2(t.x, t.z);
    return { x: p.x + x * Math.cos(theta), z: p.z - x * Math.sin(theta), theta };
  }
}

// Start of the 130 m stretch (from 15 m behind the car) with the least bending.
function gentlestStart(curve, L) {
  const step = 2, n = Math.floor(L / step);
  const heading = [];
  for (let i = 0; i < n; i++) {
    const t = curve.getTangentAt((i * step) / L);
    heading.push(Math.atan2(t.x, t.z));
  }
  const bend = heading.map((h, i) => {
    let d = heading[(i + 1) % n] - h;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return Math.abs(d);
  });
  const win = Math.round(130 / step), back = Math.round(15 / step);
  let best = 0, bestSum = Infinity;
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let k = 0; k < win; k++) sum += bend[(i + k) % n];
    if (sum < bestSum) { bestSum = sum; best = i; }
  }
  return ((best + back) * step) % L;
}

// Flat ribbon between sideways offsets xL..xR from z0 to z1, following the road.
export function strip(map, xL, xR, z0, z1, y, color, step = 1) {
  const pos = [];
  for (let z = z0; z < z1; z += step) {
    const za = z, zb = Math.min(z + step, z1);
    const a1 = map.toWorld(xL, za), a2 = map.toWorld(xR, za), b1 = map.toWorld(xL, zb), b2 = map.toWorld(xR, zb);
    pos.push(a1.x, y, a1.z, a2.x, y, a2.z, b2.x, y, b2.z, a1.x, y, a1.z, b2.x, y, b2.z, b1.x, y, b1.z);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
}
