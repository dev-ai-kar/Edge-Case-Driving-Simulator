// Copied unchanged from simulation/js/trackEnvironment.js (dev-ai-kar/vla-driving-simulation @74da9d7).
// Used as scenery: scene.js passes a THREE.Group as "scene" and shifts it under the scenario road.
import * as THREE from 'three';

// A curved loop track with no intersections.
// The car follows a winding road that curves around obstacles.

const ROAD_WIDTH = 10;
const GROUND_SIZE = 250;

// Define the track as a series of waypoints forming a closed loop.
// The road is built by extruding quads between consecutive waypoints.
const TRACK_POINTS = [
  // Start: bottom-center heading right
  { x: 0, z: 50 },
  { x: 20, z: 55 },
  { x: 40, z: 52 },
  // Curve right and up
  { x: 58, z: 42 },
  { x: 65, z: 25 },
  { x: 60, z: 8 },
  // Sharp left turn
  { x: 48, z: -5 },
  { x: 30, z: -12 },
  // Sweep down-left
  { x: 15, z: -25 },
  { x: 5, z: -42 },
  // Wide left curve
  { x: -10, z: -55 },
  { x: -30, z: -58 },
  { x: -48, z: -48 },
  // Back up along left side
  { x: -55, z: -30 },
  { x: -52, z: -10 },
  // S-curve through center
  { x: -42, z: 5 },
  { x: -28, z: 15 },
  { x: -15, z: 28 },
  { x: -8, z: 42 },
  // Close the loop
  { x: -5, z: 50 },
];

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

export class TrackEnvironment {
  constructor(scene) {
    this.scene = scene;
    this.colliders = [];
    this.trackPoints = TRACK_POINTS;

    // Build a smooth spline from the waypoints
    const pts3d = TRACK_POINTS.map(p => new THREE.Vector3(p.x, 0, p.z));
    this.curve = new THREE.CatmullRomCurve3(pts3d, true, 'catmullrom', 0.5);
    this.curvePoints = this.curve.getPoints(400);

    this._build();
  }

  _build() {
    this._createSky();
    this._createGround();
    this._createRoad();
    this._createRoadEdges();
    this._createCenterLine();
    this._createScenery();
    this._createLighting();
    this._createBarriers();
  }

  _createSky() {
    this.scene.background = new THREE.Color(0x87ceeb);
    this.scene.fog = new THREE.Fog(0x87ceeb, 120, 250);
  }

  _createGround() {
    const geo = new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE);
    const mat = new THREE.MeshBasicMaterial({ color: 0x4a7c4f });
    const ground = new THREE.Mesh(geo, mat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.05;
    this.scene.add(ground);
  }

  _createRoad() {
    // Build road surface as a triangle strip along the curve
    const pts = this.curvePoints;
    const halfW = ROAD_WIDTH / 2;
    const roadMat = new THREE.MeshBasicMaterial({ color: 0x3a3a3a, side: THREE.DoubleSide });

    const positions = [];
    for (let i = 0; i < pts.length; i++) {
      const curr = pts[i];
      const next = pts[(i + 1) % pts.length];
      const prev = pts[(i - 1 + pts.length) % pts.length];

      // Tangent direction
      const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
      // Perpendicular (in xz plane)
      const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);

      const left = new THREE.Vector3().addVectors(curr, perp.clone().multiplyScalar(halfW));
      const right = new THREE.Vector3().addVectors(curr, perp.clone().multiplyScalar(-halfW));

      // Build quads between consecutive points
      if (i < pts.length - 1) {
        const nextPt = pts[(i + 1) % pts.length];
        const nextNext = pts[(i + 2) % pts.length];
        const nextTangent = new THREE.Vector3().subVectors(nextNext, curr).normalize();
        const nextPerp = new THREE.Vector3(-nextTangent.z, 0, nextTangent.x);

        const nextLeft = new THREE.Vector3().addVectors(nextPt, nextPerp.clone().multiplyScalar(halfW));
        const nextRight = new THREE.Vector3().addVectors(nextPt, nextPerp.clone().multiplyScalar(-halfW));

        const y = 0.01;
        // Triangle 1
        positions.push(
          left.x, y, left.z,
          right.x, y, right.z,
          nextRight.x, y, nextRight.z,
        );
        // Triangle 2
        positions.push(
          left.x, y, left.z,
          nextRight.x, y, nextRight.z,
          nextLeft.x, y, nextLeft.z,
        );
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.computeVertexNormals();
    this.scene.add(new THREE.Mesh(geo, roadMat));
  }

  _createRoadEdges() {
    // White solid lines on both edges of the road
    const pts = this.curvePoints;
    const edgeMat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide });
    const lineWidth = 0.3;

    for (const side of [1, -1]) {
      const offset = (ROAD_WIDTH / 2 - 0.15) * side;
      const positions = [];

      for (let i = 0; i < pts.length - 1; i++) {
        const curr = pts[i];
        const next = pts[(i + 1) % pts.length];
        const prev = pts[(i - 1 + pts.length) % pts.length];
        const nextNext = pts[(i + 2) % pts.length];

        const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
        const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);
        const nextTangent = new THREE.Vector3().subVectors(nextNext, curr).normalize();
        const nextPerp = new THREE.Vector3(-nextTangent.z, 0, nextTangent.x);

        const c = new THREE.Vector3().addVectors(curr, perp.clone().multiplyScalar(offset));
        const n = new THREE.Vector3().addVectors(next, nextPerp.clone().multiplyScalar(offset));

        const hw = lineWidth / 2;
        const cLeft = new THREE.Vector3().addVectors(c, perp.clone().multiplyScalar(hw));
        const cRight = new THREE.Vector3().addVectors(c, perp.clone().multiplyScalar(-hw));
        const nLeft = new THREE.Vector3().addVectors(n, nextPerp.clone().multiplyScalar(hw));
        const nRight = new THREE.Vector3().addVectors(n, nextPerp.clone().multiplyScalar(-hw));

        const y = 0.025;
        positions.push(
          cLeft.x, y, cLeft.z, cRight.x, y, cRight.z, nRight.x, y, nRight.z,
          cLeft.x, y, cLeft.z, nRight.x, y, nRight.z, nLeft.x, y, nLeft.z,
        );
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.computeVertexNormals();
      this.scene.add(new THREE.Mesh(geo, edgeMat));
    }
  }

  _createCenterLine() {
    // Dashed center line
    const pts = this.curvePoints;
    const dashLen = 4;
    const gapLen = 4;
    const lineWidth = 0.2;
    const centerMat = new THREE.MeshBasicMaterial({ color: 0xf5c542, side: THREE.DoubleSide });
    const positions = [];

    let dist = 0;
    let drawing = true;
    let segDist = 0;

    for (let i = 0; i < pts.length - 1; i++) {
      const curr = pts[i];
      const next = pts[(i + 1) % pts.length];
      const segLen = curr.distanceTo(next);

      if (drawing) {
        const prev = pts[(i - 1 + pts.length) % pts.length];
        const nextNext = pts[(i + 2) % pts.length];

        const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
        const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);

        const y = 0.03;
        const hw = lineWidth / 2;
        positions.push(
          curr.x + perp.x * hw, y, curr.z + perp.z * hw,
          curr.x - perp.x * hw, y, curr.z - perp.z * hw,
          next.x - perp.x * hw, y, next.z - perp.z * hw,
          curr.x + perp.x * hw, y, curr.z + perp.z * hw,
          next.x - perp.x * hw, y, next.z - perp.z * hw,
          next.x + perp.x * hw, y, next.z + perp.z * hw,
        );
      }

      segDist += segLen;
      const threshold = drawing ? dashLen : gapLen;
      if (segDist >= threshold) {
        segDist = 0;
        drawing = !drawing;
      }
      dist += segLen;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.computeVertexNormals();
    this.scene.add(new THREE.Mesh(geo, centerMat));
  }

  _createScenery() {
    const rand = mulberry32(99);
    const trunkMat = new THREE.MeshBasicMaterial({ color: 0x5c3a1e });
    const leafMats = [
      new THREE.MeshBasicMaterial({ color: 0x2d8a4e }),
      new THREE.MeshBasicMaterial({ color: 0x3ba55d }),
      new THREE.MeshBasicMaterial({ color: 0x228b22 }),
    ];

    // Place trees along the road edges
    const pts = this.curvePoints;
    const step = 8; // every 8th curve point
    for (let i = 0; i < pts.length; i += step) {
      const curr = pts[i];
      const next = pts[(i + 1) % pts.length];
      const prev = pts[(i - 1 + pts.length) % pts.length];
      const tangent = new THREE.Vector3().subVectors(next, prev).normalize();
      const perp = new THREE.Vector3(-tangent.z, 0, tangent.x);

      for (const side of [1, -1]) {
        if (rand() > 0.6) continue;
        const dist = ROAD_WIDTH / 2 + 8 + rand() * 6;
        const x = curr.x + perp.x * side * dist;
        const z = curr.z + perp.z * side * dist;
        this._placeTree(x, z, rand, trunkMat, leafMats[Math.floor(rand() * leafMats.length)]);
      }
    }

    // Place some buildings/obstacles away from the road as landmarks
    const buildingPositions = [
      { x: 30, z: 20, w: 8, d: 8, h: 12 },
      { x: -35, z: -20, w: 10, d: 6, h: 15 },
      { x: 15, z: -40, w: 7, d: 7, h: 10 },
      { x: -20, z: 35, w: 9, d: 9, h: 8 },
      { x: 50, z: -30, w: 6, d: 10, h: 14 },
      { x: -45, z: 20, w: 8, d: 8, h: 11 },
      { x: 0, z: 0, w: 12, d: 12, h: 6 },   // center landmark
      { x: -30, z: -45, w: 7, d: 7, h: 9 },
      { x: 40, z: -10, w: 6, d: 8, h: 13 },
    ];

    for (const bp of buildingPositions) {
      // Skip if too close to road
      if (this._distToRoad(bp.x, bp.z) < ROAD_WIDTH / 2 + 4) continue;

      const color = BUILDING_COLORS[Math.floor(rand() * BUILDING_COLORS.length)];
      const geo = new THREE.BoxGeometry(bp.w, bp.h, bp.d);
      const mat = new THREE.MeshBasicMaterial({ color });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(bp.x, bp.h / 2, bp.z);
      this.scene.add(mesh);

      // Roof
      const roofGeo = new THREE.BoxGeometry(bp.w + 0.4, 0.3, bp.d + 0.4);
      const roofMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(color).multiplyScalar(0.7),
      });
      const roof = new THREE.Mesh(roofGeo, roofMat);
      roof.position.set(bp.x, bp.h + 0.15, bp.z);
      this.scene.add(roof);

      const box = new THREE.Box3().setFromObject(mesh);
      this.colliders.push({ box, mesh });
    }
  }

  _distToRoad(x, z) {
    let minDist = Infinity;
    for (const pt of this.curvePoints) {
      const dx = x - pt.x;
      const dz = z - pt.z;
      const d = Math.sqrt(dx * dx + dz * dz);
      if (d < minDist) minDist = d;
    }
    return minDist;
  }

  _placeTree(x, z, rand, trunkMat, leafMat) {
    const trunkH = 1.5 + rand() * 1;
    const canopyR = 1.5 + rand() * 1.5;
    const canopyH = 2.5 + rand() * 2;

    const trunk = new THREE.Mesh(
      new THREE.CylinderGeometry(0.3, 0.4, trunkH, 6),
      trunkMat
    );
    trunk.position.set(x, trunkH / 2, z);
    this.scene.add(trunk);

    const canopy = new THREE.Mesh(
      new THREE.ConeGeometry(canopyR, canopyH, 8),
      leafMat
    );
    canopy.position.set(x, trunkH + canopyH / 2 - 0.3, z);
    this.scene.add(canopy);

    const treeBox = new THREE.Box3(
      new THREE.Vector3(x - 0.5, 0, z - 0.5),
      new THREE.Vector3(x + 0.5, trunkH + canopyH, z + 0.5)
    );
    this.colliders.push({ box: treeBox, mesh: trunk });
  }

  _createBarriers() {
    // No invisible road-edge barriers -- only outer boundary walls
    // The road markings and scenery provide visual guidance

    // Outer boundary walls
    const extent = 80;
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
    const ambient = new THREE.AmbientLight(0xffffff, 0.8);
    this.scene.add(ambient);
    const sun = new THREE.DirectionalLight(0xfff4e6, 0.8);
    sun.position.set(50, 80, 30);
    this.scene.add(sun);
    const hemi = new THREE.HemisphereLight(0x87ceeb, 0x4a7c4f, 0.4);
    this.scene.add(hemi);
  }

  // Start on the track, facing along the road direction
  getStartPosition() {
    return new THREE.Vector3(TRACK_POINTS[0].x, 0, TRACK_POINTS[0].z);
  }

  getStartRotation() {
    // Face toward second waypoint
    const dx = TRACK_POINTS[1].x - TRACK_POINTS[0].x;
    const dz = TRACK_POINTS[1].z - TRACK_POINTS[0].z;
    return Math.atan2(dx, dz);
  }
}
