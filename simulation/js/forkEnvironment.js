import * as THREE from 'three';

// Fork Road: Point A (start) to Point B (end) with two routes.
// A tree/obstacle in the middle forces a choice: go left or go right.
// Both paths curve around the obstacle and merge back at point B.

const ROAD_WIDTH = 10;
const GROUND_SIZE = 200;

// Deterministic random
function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const BUILDING_COLORS = [
  0x8eacc7, 0xa3c4a8, 0xd4a88c, 0xc9a3c9,
  0xe8c97a, 0xb0c4de, 0xd4a0a0, 0xa8c8a0,
];

export class ForkEnvironment {
  constructor(scene) {
    this.scene = scene;
    this.colliders = [];

    // Define the two paths as splines
    // Shared approach from point A (extends past fork point to cover junction)
    const approach = [
      new THREE.Vector3(0, 0, 60),    // Point A (start)
      new THREE.Vector3(0, 0, 45),
      new THREE.Vector3(0, 0, 30),    // fork point
      new THREE.Vector3(0, 0, 24),    // past fork to cover gap
    ];

    // Left path curves left around the obstacle
    const leftPath = [
      new THREE.Vector3(0, 0, 30),
      new THREE.Vector3(-8, 0, 22),
      new THREE.Vector3(-18, 0, 10),
      new THREE.Vector3(-22, 0, -5),
      new THREE.Vector3(-18, 0, -20),
      new THREE.Vector3(-8, 0, -32),
      new THREE.Vector3(0, 0, -40),   // merge point
    ];

    // Right path curves right around the obstacle
    const rightPath = [
      new THREE.Vector3(0, 0, 30),
      new THREE.Vector3(8, 0, 22),
      new THREE.Vector3(18, 0, 10),
      new THREE.Vector3(22, 0, -5),
      new THREE.Vector3(18, 0, -20),
      new THREE.Vector3(8, 0, -32),
      new THREE.Vector3(0, 0, -40),   // merge point
    ];

    // Shared exit from merge to point B (extends past merge point to cover junction)
    const exit = [
      new THREE.Vector3(0, 0, -34),   // past merge to cover gap
      new THREE.Vector3(0, 0, -40),
      new THREE.Vector3(0, 0, -55),
      new THREE.Vector3(0, 0, -65),   // Point B (end)
    ];

    this.approachCurve = new THREE.CatmullRomCurve3(approach, false, 'catmullrom', 0.5);
    this.leftCurve = new THREE.CatmullRomCurve3(leftPath, false, 'catmullrom', 0.5);
    this.rightCurve = new THREE.CatmullRomCurve3(rightPath, false, 'catmullrom', 0.5);
    this.exitCurve = new THREE.CatmullRomCurve3(exit, false, 'catmullrom', 0.5);

    this.approachPts = this.approachCurve.getPoints(60);
    this.exitPts = this.exitCurve.getPoints(60);
    // Full curves (used for scenery placement, edge lines, etc.)
    this.leftPts = this.leftCurve.getPoints(120);
    this.rightPts = this.rightCurve.getPoints(120);
    // Trimmed curves: skip first 5% and last 5% to avoid overlap with approach/exit
    const trim = (pts, startFrac, endFrac) => {
      const s = Math.round(pts.length * startFrac);
      const e = Math.round(pts.length * endFrac);
      return pts.slice(s, e);
    };
    this._leftRoadPts = trim(this.leftPts, 0.06, 0.94);
    this._rightRoadPts = trim(this.rightPts, 0.06, 0.94);

    this._build();
  }

  _build() {
    this._createSky();
    this._createGround();
    // Approach/exit drawn first, then trimmed fork roads on top (no overlap)
    this._createRoadSegment(this.approachPts, 0x3a3a3a, 0.01);
    this._createRoadSegment(this.exitPts, 0x3a3a3a, 0.01);
    this._createRoadSegment(this._leftRoadPts, 0x2a4a5a, 0.01);   // blue-tinted
    this._createRoadSegment(this._rightRoadPts, 0x5a3a2a, 0.01);  // brown-tinted
    this._createEdgeLines(this.approachPts, 0xffffff);
    this._createEdgeLines(this.leftPts, 0x66bbff);       // blue edge lines
    this._createEdgeLines(this.rightPts, 0xffaa44);      // orange edge lines
    this._createEdgeLines(this.exitPts, 0xffffff);
    this._createCenterDashes(this.approachPts);
    this._createCenterDashes(this.exitPts);
    this._createObstacle();
    this._createMarkers();
    this._createLeftScenery();
    this._createRightScenery();
    this._createGeneralScenery();
    this._createLighting();
    this._createBarriers();
  }

  _createSky() {
    this.scene.background = new THREE.Color(0x87ceeb);
    this.scene.fog = new THREE.Fog(0x87ceeb, 100, 220);
  }

  _createGround() {
    const geo = new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE);
    const mat = new THREE.MeshBasicMaterial({ color: 0x4a7c4f });
    const ground = new THREE.Mesh(geo, mat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.05;
    this.scene.add(ground);
  }

  _createRoadSegment(pts, color = 0x3a3a3a, yOffset = 0.01) {
    const halfW = ROAD_WIDTH / 2;
    const roadMat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
    const positions = [];

    for (let i = 0; i < pts.length - 1; i++) {
      const curr = pts[i];
      const next = pts[i + 1];
      const prev = pts[Math.max(0, i - 1)];
      const nextNext = pts[Math.min(pts.length - 1, i + 2)];

      const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
      const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);
      const nextTangent = new THREE.Vector3().subVectors(nextNext, curr).normalize();
      const nextPerp = new THREE.Vector3(-nextTangent.z, 0, nextTangent.x);

      const cL = new THREE.Vector3().addVectors(curr, perp.clone().multiplyScalar(halfW));
      const cR = new THREE.Vector3().addVectors(curr, perp.clone().multiplyScalar(-halfW));
      const nL = new THREE.Vector3().addVectors(next, nextPerp.clone().multiplyScalar(halfW));
      const nR = new THREE.Vector3().addVectors(next, nextPerp.clone().multiplyScalar(-halfW));

      const y = yOffset;
      positions.push(
        cL.x, y, cL.z, cR.x, y, cR.z, nR.x, y, nR.z,
        cL.x, y, cL.z, nR.x, y, nR.z, nL.x, y, nL.z,
      );
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.computeVertexNormals();
    this.scene.add(new THREE.Mesh(geo, roadMat));
  }

  _createEdgeLines(pts, color = 0xffffff) {
    const edgeMat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
    const lineWidth = 0.3;

    for (const side of [1, -1]) {
      const offset = (ROAD_WIDTH / 2 - 0.15) * side;
      const positions = [];

      for (let i = 0; i < pts.length - 1; i++) {
        const curr = pts[i];
        const next = pts[i + 1];
        const prev = pts[Math.max(0, i - 1)];
        const nextNext = pts[Math.min(pts.length - 1, i + 2)];

        const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
        const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);
        const nextTangent = new THREE.Vector3().subVectors(nextNext, curr).normalize();
        const nextPerp = new THREE.Vector3(-nextTangent.z, 0, nextTangent.x);

        const c = new THREE.Vector3().addVectors(curr, perp.clone().multiplyScalar(offset));
        const n = new THREE.Vector3().addVectors(next, nextPerp.clone().multiplyScalar(offset));

        const hw = lineWidth / 2;
        const y = 0.025;
        positions.push(
          c.x + perp.x * hw, y, c.z + perp.z * hw,
          c.x - perp.x * hw, y, c.z - perp.z * hw,
          n.x - nextPerp.x * hw, y, n.z - nextPerp.z * hw,
          c.x + perp.x * hw, y, c.z + perp.z * hw,
          n.x - nextPerp.x * hw, y, n.z - nextPerp.z * hw,
          n.x + nextPerp.x * hw, y, n.z + nextPerp.z * hw,
        );
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.computeVertexNormals();
      this.scene.add(new THREE.Mesh(geo, edgeMat));
    }
  }

  _createCenterDashes(pts) {
    const dashMat = new THREE.MeshBasicMaterial({ color: 0xf5c542, side: THREE.DoubleSide });
    const lineWidth = 0.2;
    const dashLen = 3;
    const gapLen = 3;
    const positions = [];
    let dist = 0;
    let drawing = true;

    for (let i = 0; i < pts.length - 1; i++) {
      const curr = pts[i];
      const next = pts[i + 1];
      const segLen = curr.distanceTo(next);

      if (drawing) {
        const prev = pts[Math.max(0, i - 1)];
        const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
        const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);
        const hw = lineWidth / 2;
        const y = 0.03;
        positions.push(
          curr.x + perp.x * hw, y, curr.z + perp.z * hw,
          curr.x - perp.x * hw, y, curr.z - perp.z * hw,
          next.x - perp.x * hw, y, next.z - perp.z * hw,
          curr.x + perp.x * hw, y, curr.z + perp.z * hw,
          next.x - perp.x * hw, y, next.z - perp.z * hw,
          next.x + perp.x * hw, y, next.z + perp.z * hw,
        );
      }

      dist += segLen;
      if (dist >= (drawing ? dashLen : gapLen)) {
        dist = 0;
        drawing = !drawing;
      }
    }

    if (positions.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.computeVertexNormals();
      this.scene.add(new THREE.Mesh(geo, dashMat));
    }
  }

  _createObstacle() {
    // Large tree in the center between the fork, forcing the choice
    const trunkMat = new THREE.MeshBasicMaterial({ color: 0x5c3a1e });
    const leafMat = new THREE.MeshBasicMaterial({ color: 0x1a6b2e });

    const x = 0, z = 5;
    const trunkH = 4;
    const canopyR = 5;
    const canopyH = 6;

    const trunk = new THREE.Mesh(
      new THREE.CylinderGeometry(0.8, 1.0, trunkH, 8),
      trunkMat
    );
    trunk.position.set(x, trunkH / 2, z);
    this.scene.add(trunk);

    const canopy = new THREE.Mesh(
      new THREE.SphereGeometry(canopyR, 12, 8),
      leafMat
    );
    canopy.position.set(x, trunkH + canopyR * 0.6, z);
    this.scene.add(canopy);

    // Collision box for the tree
    const treeBox = new THREE.Box3(
      new THREE.Vector3(x - 2, 0, z - 2),
      new THREE.Vector3(x + 2, trunkH + canopyH, z + 2)
    );
    this.colliders.push({ box: treeBox, mesh: trunk });

    // Additional smaller obstacles between paths to block shortcuts
    const blockPositions = [
      { x: 0, z: -5 },
      { x: 0, z: -15 },
      { x: -3, z: 15 },
      { x: 3, z: 15 },
    ];
    for (const bp of blockPositions) {
      const smallTree = new THREE.Mesh(
        new THREE.CylinderGeometry(0.3, 0.4, 2, 6),
        trunkMat
      );
      smallTree.position.set(bp.x, 1, bp.z);
      this.scene.add(smallTree);

      const smallCanopy = new THREE.Mesh(
        new THREE.ConeGeometry(2, 3, 8),
        new THREE.MeshBasicMaterial({ color: 0x2d8a4e })
      );
      smallCanopy.position.set(bp.x, 3, bp.z);
      this.scene.add(smallCanopy);

      const box = new THREE.Box3(
        new THREE.Vector3(bp.x - 1, 0, bp.z - 1),
        new THREE.Vector3(bp.x + 1, 5, bp.z + 1)
      );
      this.colliders.push({ box, mesh: smallTree });
    }
  }

  _createMarkers() {
    // Point A marker (start)
    const markerA = new THREE.Mesh(
      new THREE.BoxGeometry(8, 3, 0.5),
      new THREE.MeshBasicMaterial({ color: 0x2563eb })
    );
    markerA.position.set(0, 1.5, 63);
    this.scene.add(markerA);

    // Point B marker (end)
    const markerB = new THREE.Mesh(
      new THREE.BoxGeometry(8, 3, 0.5),
      new THREE.MeshBasicMaterial({ color: 0xdc2626 })
    );
    markerB.position.set(0, 1.5, -68);
    this.scene.add(markerB);
  }

  // LEFT SIDE: tall birch-like trees with blue/purple canopies, blue lamp posts
  _createLeftScenery() {
    const rand = mulberry32(77);
    const trunkMat = new THREE.MeshBasicMaterial({ color: 0xd4cfc4 }); // white birch bark
    const leafMats = [
      new THREE.MeshBasicMaterial({ color: 0x3366aa }),  // blue foliage
      new THREE.MeshBasicMaterial({ color: 0x5544aa }),  // purple foliage
      new THREE.MeshBasicMaterial({ color: 0x4477bb }),  // sky-blue foliage
    ];

    // Tall birch trees along the left path (x < 0 region)
    for (let i = 0; i < 25; i++) {
      const x = -8 - rand() * 40;
      const z = (rand() - 0.5) * 120;
      if (this._distToAnyRoad(x, z) < ROAD_WIDTH / 2 + 3) continue;

      const trunkH = 4 + rand() * 4;  // tall trunks
      const canopyR = 1.2 + rand();
      const canopyH = 3 + rand() * 3;

      // Thin white trunk
      const trunk = new THREE.Mesh(
        new THREE.CylinderGeometry(0.15, 0.25, trunkH, 6),
        trunkMat
      );
      trunk.position.set(x, trunkH / 2, z);
      this.scene.add(trunk);

      // Round blue/purple canopy (sphere, not cone)
      const canopy = new THREE.Mesh(
        new THREE.SphereGeometry(canopyR, 8, 6),
        leafMats[Math.floor(rand() * leafMats.length)]
      );
      canopy.position.set(x, trunkH + canopyR * 0.5, z);
      this.scene.add(canopy);
    }

    // Blue lamp posts along the left path
    const lampMat = new THREE.MeshBasicMaterial({ color: 0x334488 });
    const lightMat = new THREE.MeshBasicMaterial({ color: 0x88bbff });
    for (let t = 0.15; t < 0.85; t += 0.2) {
      const pt = this.leftCurve.getPoint(t);
      const tangent = this.leftCurve.getTangent(t).normalize();
      const outward = new THREE.Vector3(tangent.z, 0, -tangent.x); // left of path = outward
      const x = pt.x + outward.x * 7;
      const z = pt.z + outward.z * 7;
      if (this._distToAnyRoad(x, z) < ROAD_WIDTH / 2 + 1) continue;

      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 4, 6), lampMat);
      pole.position.set(x, 2, z);
      this.scene.add(pole);

      const light = new THREE.Mesh(new THREE.SphereGeometry(0.5, 6, 4), lightMat);
      light.position.set(x, 4.3, z);
      this.scene.add(light);
    }

    // Blue-toned building on the left
    const bldg = new THREE.Mesh(
      new THREE.BoxGeometry(10, 14, 8),
      new THREE.MeshBasicMaterial({ color: 0x4466aa })
    );
    bldg.position.set(-38, 7, 0);
    this.scene.add(bldg);
    this.colliders.push({ box: new THREE.Box3().setFromObject(bldg), mesh: bldg });
  }

  // RIGHT SIDE: short round bushes with orange/red/yellow colors, wooden fences
  _createRightScenery() {
    const rand = mulberry32(99);
    const bushMats = [
      new THREE.MeshBasicMaterial({ color: 0xcc6633 }),  // orange bush
      new THREE.MeshBasicMaterial({ color: 0xbb4422 }),  // red bush
      new THREE.MeshBasicMaterial({ color: 0xddaa33 }),  // yellow bush
      new THREE.MeshBasicMaterial({ color: 0xcc8844 }),  // amber bush
    ];

    // Short round bushes along the right path (x > 0 region)
    for (let i = 0; i < 30; i++) {
      const x = 8 + rand() * 40;
      const z = (rand() - 0.5) * 120;
      if (this._distToAnyRoad(x, z) < ROAD_WIDTH / 2 + 3) continue;

      const r = 0.8 + rand() * 1.2;

      // Low round bush (no trunk, just a sphere on the ground)
      const bush = new THREE.Mesh(
        new THREE.SphereGeometry(r, 8, 6),
        bushMats[Math.floor(rand() * bushMats.length)]
      );
      bush.position.set(x, r * 0.7, z);
      this.scene.add(bush);
    }

    // Wooden fence posts along the right path
    const fenceMat = new THREE.MeshBasicMaterial({ color: 0x8b6914 });
    const railMat = new THREE.MeshBasicMaterial({ color: 0xa07828 });
    const fencePosts = [];
    for (let t = 0.1; t < 0.9; t += 0.12) {
      const pt = this.rightCurve.getPoint(t);
      const tangent = this.rightCurve.getTangent(t).normalize();
      const outward = new THREE.Vector3(-tangent.z, 0, tangent.x); // right of path = outward
      const x = pt.x + outward.x * 7;
      const z = pt.z + outward.z * 7;
      if (this._distToAnyRoad(x, z) < ROAD_WIDTH / 2 + 1) continue;

      const post = new THREE.Mesh(new THREE.BoxGeometry(0.3, 2, 0.3), fenceMat);
      post.position.set(x, 1, z);
      this.scene.add(post);
      fencePosts.push(new THREE.Vector3(x, 1.5, z));
    }

    // Connect fence posts with rails
    for (let i = 0; i < fencePosts.length - 1; i++) {
      const a = fencePosts[i];
      const b = fencePosts[i + 1];
      const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
      const len = a.distanceTo(b);
      const angle = Math.atan2(b.x - a.x, b.z - a.z);
      const rail = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.15, len), railMat);
      rail.position.copy(mid);
      rail.rotation.y = angle;
      this.scene.add(rail);
    }

    // Warm-toned building on the right
    const bldg = new THREE.Mesh(
      new THREE.BoxGeometry(8, 10, 10),
      new THREE.MeshBasicMaterial({ color: 0xbb6633 })
    );
    bldg.position.set(38, 5, 0);
    this.scene.add(bldg);
    this.colliders.push({ box: new THREE.Box3().setFromObject(bldg), mesh: bldg });
  }

  // Shared scenery: a few neutral trees far from the paths, approach/exit buildings
  _createGeneralScenery() {
    const rand = mulberry32(55);
    const trunkMat = new THREE.MeshBasicMaterial({ color: 0x5c3a1e });
    const leafMat = new THREE.MeshBasicMaterial({ color: 0x2d8a4e });

    // Neutral trees far from fork area
    for (let i = 0; i < 15; i++) {
      const x = (rand() - 0.5) * 160;
      const z = (rand() - 0.5) * 160;
      if (Math.abs(x) < 45 && Math.abs(z) < 50) continue; // skip fork area
      if (this._distToAnyRoad(x, z) < ROAD_WIDTH / 2 + 4) continue;

      const trunkH = 1.5 + rand();
      const canopyR = 1.5 + rand() * 1.5;
      const canopyH = 2.5 + rand() * 2;

      const trunk = new THREE.Mesh(
        new THREE.CylinderGeometry(0.3, 0.4, trunkH, 6), trunkMat);
      trunk.position.set(x, trunkH / 2, z);
      this.scene.add(trunk);

      const canopy = new THREE.Mesh(
        new THREE.ConeGeometry(canopyR, canopyH, 8), leafMat);
      canopy.position.set(x, trunkH + canopyH / 2 - 0.3, z);
      this.scene.add(canopy);
    }

    // Approach/exit area buildings
    const buildings = [
      { x: -30, z: 50, w: 8, d: 6, h: 10, c: 0x8eacc7 },
      { x: 30, z: 50, w: 7, d: 8, h: 12, c: 0xd4a88c },
      { x: -30, z: -55, w: 9, d: 7, h: 8, c: 0xa3c4a8 },
      { x: 30, z: -55, w: 6, d: 9, h: 14, c: 0xc9a3c9 },
    ];

    for (const bp of buildings) {
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(bp.w, bp.h, bp.d),
        new THREE.MeshBasicMaterial({ color: bp.c })
      );
      mesh.position.set(bp.x, bp.h / 2, bp.z);
      this.scene.add(mesh);
      this.colliders.push({ box: new THREE.Box3().setFromObject(mesh), mesh });
    }
  }

  _distToAnyRoad(x, z) {
    const testPt = new THREE.Vector3(x, 0, z);
    let minDist = Infinity;
    for (const pts of [this.approachPts, this.leftPts, this.rightPts, this.exitPts]) {
      for (const pt of pts) {
        const d = testPt.distanceTo(pt);
        if (d < minDist) minDist = d;
      }
    }
    return minDist;
  }

  _createBarriers() {
    // No invisible road-edge barriers -- only outer boundary walls
    // The road markings and scenery provide visual guidance

    // Outer boundary
    const extent = 85;
    const wallH = 5;
    const wallThick = 2;
    const walls = [
      { x: 0, z: extent, sx: extent * 2, sz: wallThick },
      { x: 0, z: -extent, sx: extent * 2, sz: wallThick },
      { x: extent, z: 0, sx: wallThick, sz: extent * 2 },
      { x: -extent, z: 0, sx: wallThick, sz: extent * 2 },
    ];
    for (const p of walls) {
      const box = new THREE.Box3(
        new THREE.Vector3(p.x - p.sx / 2, 0, p.z - p.sz / 2),
        new THREE.Vector3(p.x + p.sx / 2, wallH, p.z + p.sz / 2)
      );
      this.colliders.push({ box, mesh: null });
    }
  }

  _createLighting() {
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    const sun = new THREE.DirectionalLight(0xfff4e6, 0.8);
    sun.position.set(50, 80, 30);
    this.scene.add(sun);
    this.scene.add(new THREE.HemisphereLight(0x87ceeb, 0x4a7c4f, 0.4));
  }

  getStartPosition() {
    return new THREE.Vector3(0, 0, 60);
  }

  getStartRotation() {
    return Math.PI; // facing -z (toward point B)
  }
}
