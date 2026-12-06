import * as THREE from 'three';

// Road grid constants (must match environment.js)
const ROAD_WIDTH = 12;
const BLOCK_SIZE = 40;
const SPACING = ROAD_WIDTH + BLOCK_SIZE; // 52
const GRID = 3;
const HALF = (GRID * SPACING + ROAD_WIDTH) / 2; // 84

// NPC settings
const NPC_SPEED = 6;
const NPC_ARRIVE_DIST = 3;
const LANE_OFFSET = 2.5;

// All road center positions
const ROAD_POS = [];
for (let i = 0; i <= GRID; i++) {
  ROAD_POS.push(-HALF + ROAD_WIDTH / 2 + i * SPACING);
}

const DIR = {
  NORTH: { x: 0, z: 1 },
  SOUTH: { x: 0, z: -1 },
  EAST:  { x: 1, z: 0 },
  WEST:  { x: -1, z: 0 },
};
const ALL_DIRS = [DIR.NORTH, DIR.SOUTH, DIR.EAST, DIR.WEST];

export class NPCManager {
  constructor(scene) {
    this.scene = scene;

    // Yellow car: starts top-left area heading east
    this.yellow = new NPCCar(scene, 0xeab308, 0xd4a800, ROAD_POS[0], ROAD_POS[2], DIR.EAST);
    // Green car: starts bottom-right area heading north
    this.green = new NPCCar(scene, 0x22c55e, 0x1a9a4a, ROAD_POS[2], ROAD_POS[0], DIR.NORTH);

    this.npcs = [this.yellow, this.green];
  }

  update(dt) {
    for (const npc of this.npcs) {
      npc.update(dt);
    }
  }

  getColliders() {
    return this.npcs.map((npc) => npc.getCollider());
  }
}

class NPCCar {
  constructor(scene, bodyColor, roofColor, startX, startZ, startDir) {
    this.scene = scene;
    this.position = new THREE.Vector3(startX, 0, startZ);
    this.dir = { ...startDir };
    this.heading = Math.atan2(this.dir.x, this.dir.z);
    this.speed = NPC_SPEED;
    this.target = this._findNextIntersection();

    this.group = new THREE.Group();
    this._buildMesh(bodyColor, roofColor);
    scene.add(this.group);

    this._box = new THREE.Box3();
  }

  _buildMesh(bodyColor, roofColor) {
    // Body
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(2.0, 0.9, 3.6),
      new THREE.MeshBasicMaterial({ color: bodyColor })
    );
    body.position.y = 0.65;
    this.group.add(body);

    // Roof
    const roof = new THREE.Mesh(
      new THREE.BoxGeometry(1.6, 0.7, 1.8),
      new THREE.MeshBasicMaterial({ color: roofColor })
    );
    roof.position.y = 1.1 + 0.35;
    roof.position.z = -0.1;
    this.group.add(roof);

    // Headlights
    const hlGeo = new THREE.BoxGeometry(0.35, 0.2, 0.08);
    const hlMat = new THREE.MeshBasicMaterial({ color: 0xffffaa });
    for (const side of [-0.6, 0.6]) {
      const hl = new THREE.Mesh(hlGeo, hlMat);
      hl.position.set(side, 0.55, 1.84);
      this.group.add(hl);
    }

    // Tail lights
    const tlMat = new THREE.MeshBasicMaterial({ color: 0xff2222 });
    for (const side of [-0.6, 0.6]) {
      const tl = new THREE.Mesh(hlGeo, tlMat);
      tl.position.set(side, 0.55, -1.84);
      this.group.add(tl);
    }

    // Wheels
    const wheelGeo = new THREE.CylinderGeometry(0.3, 0.3, 0.25, 8);
    const wheelMat = new THREE.MeshBasicMaterial({ color: 0x222222 });
    for (const pos of [
      { x: -1.1, z: 1.0 }, { x: 1.1, z: 1.0 },
      { x: -1.1, z: -1.0 }, { x: 1.1, z: -1.0 },
    ]) {
      const w = new THREE.Mesh(wheelGeo, wheelMat);
      w.rotation.z = Math.PI / 2;
      w.position.set(pos.x, 0.3, pos.z);
      this.group.add(w);
    }
  }

  _snapToRoad(val) {
    let best = ROAD_POS[0];
    let bestDist = Math.abs(val - best);
    for (const rp of ROAD_POS) {
      const d = Math.abs(val - rp);
      if (d < bestDist) { best = rp; bestDist = d; }
    }
    return best;
  }

  _findNextIntersection() {
    const px = this.position.x;
    const pz = this.position.z;

    if (this.dir.z !== 0) {
      const candidates = ROAD_POS.filter((rz) =>
        this.dir.z > 0 ? rz > pz + NPC_ARRIVE_DIST : rz < pz - NPC_ARRIVE_DIST
      );
      if (candidates.length === 0) {
        this.dir.z *= -1;
        return this._findNextIntersection();
      }
      const nextZ = this.dir.z > 0 ? Math.min(...candidates) : Math.max(...candidates);
      const laneX = this._snapToRoad(px) + LANE_OFFSET * this.dir.z;
      return new THREE.Vector3(laneX, 0, nextZ);
    } else {
      const candidates = ROAD_POS.filter((rx) =>
        this.dir.x > 0 ? rx > px + NPC_ARRIVE_DIST : rx < px - NPC_ARRIVE_DIST
      );
      if (candidates.length === 0) {
        this.dir.x *= -1;
        return this._findNextIntersection();
      }
      const nextX = this.dir.x > 0 ? Math.min(...candidates) : Math.max(...candidates);
      const laneZ = this._snapToRoad(pz) - LANE_OFFSET * this.dir.x;
      return new THREE.Vector3(nextX, 0, laneZ);
    }
  }

  _pickNextDirection() {
    const reverse = { x: -this.dir.x, z: -this.dir.z };
    const options = ALL_DIRS.filter(
      (d) => !(d.x === reverse.x && d.z === reverse.z)
    );
    // 40% straight, 60% random turn -- makes paths interesting to follow
    if (Math.random() < 0.4) return { ...this.dir };
    return { ...options[Math.floor(Math.random() * options.length)] };
  }

  update(dt) {
    if (dt <= 0 || dt > 0.1) return;

    const dx = this.target.x - this.position.x;
    const dz = this.target.z - this.position.z;
    const dist = Math.sqrt(dx * dx + dz * dz);

    if (dist < NPC_ARRIVE_DIST) {
      this.position.x = this.target.x;
      this.position.z = this.target.z;
      this.dir = this._pickNextDirection();
      this.target = this._findNextIntersection();
    }

    const targetHeading = Math.atan2(dx, dz);
    let headingDiff = targetHeading - this.heading;
    while (headingDiff > Math.PI) headingDiff -= 2 * Math.PI;
    while (headingDiff < -Math.PI) headingDiff += 2 * Math.PI;
    this.heading += headingDiff * Math.min(1, 5 * dt);

    this.position.x += Math.sin(this.heading) * this.speed * dt;
    this.position.z += Math.cos(this.heading) * this.speed * dt;

    this.group.position.copy(this.position);
    this.group.rotation.y = this.heading;
  }

  getCollider() {
    const hw = 1.2;
    const hl = 2.0;
    this._box.min.set(this.position.x - hw, 0, this.position.z - hl);
    this._box.max.set(this.position.x + hw, 1.5, this.position.z + hl);
    return { box: this._box, mesh: this.group };
  }
}
