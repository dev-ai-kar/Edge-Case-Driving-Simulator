// Copied unchanged from simulation/js/environment.js (dev-ai-kar/vla-driving-simulation @74da9d7).
// Used as scenery: scene.js passes a THREE.Group as "scene" and shifts it under the scenario road.
import * as THREE from 'three';

// Layout constants
const ROAD_WIDTH = 12;
const BLOCK_SIZE = 40;
const SPACING = ROAD_WIDTH + BLOCK_SIZE; // 52
const GRID = 3; // 3x3 blocks
const HALF = (GRID * SPACING + ROAD_WIDTH) / 2; // 84
const GROUND_SIZE = 250;

// Deterministic random for reproducible layout
function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const BUILDING_COLORS = [
  0x8eacc7, // soft blue
  0xa3c4a8, // sage green
  0xd4a88c, // warm tan
  0xc9a3c9, // soft purple
  0xe8c97a, // golden
  0xb0c4de, // light steel blue
  0xd4a0a0, // dusty rose
  0xa8c8a0, // muted green
];

export class Environment {
  constructor(scene) {
    this.scene = scene;
    this.colliders = []; // { box: THREE.Box3, mesh: THREE.Mesh }
    this.roadPositions = this._roadPositions();
    this._build();
  }

  _roadPositions() {
    const positions = [];
    for (let i = 0; i <= GRID; i++) {
      positions.push(-HALF + ROAD_WIDTH / 2 + i * SPACING);
    }
    return positions; // [-78, -26, 26, 78]
  }

  _build() {
    this._createSky();
    this._createGround();
    this._createRoads();
    this._createLaneMarkings();
    this._createBuildings();
    this._createTrees();
    this._createLighting();
    this._createBoundaryWalls();
  }

  _createSky() {
    this.scene.background = new THREE.Color(0x87ceeb);
    this.scene.fog = new THREE.Fog(0x87ceeb, 150, 300);
  }

  _createGround() {
    const geo = new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE);
    const mat = new THREE.MeshBasicMaterial({ color: 0x4a7c4f });
    const ground = new THREE.Mesh(geo, mat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.05;
    this.scene.add(ground);
  }

  _createRoads() {
    const roadMat = new THREE.MeshBasicMaterial({ color: 0x3a3a3a });
    const sidewalkMat = new THREE.MeshBasicMaterial({ color: 0x7a7a7a });
    const rp = this.roadPositions;

    // Horizontal roads
    for (const z of rp) {
      const road = new THREE.Mesh(
        new THREE.PlaneGeometry(GROUND_SIZE, ROAD_WIDTH),
        roadMat
      );
      road.rotation.x = -Math.PI / 2;
      road.position.set(0, 0.01, z);
      this.scene.add(road);

      // Sidewalks (thin raised strips along road edges)
      for (const side of [-1, 1]) {
        const sw = new THREE.Mesh(
          new THREE.BoxGeometry(GROUND_SIZE, 0.15, 1),
          sidewalkMat
        );
        sw.position.set(0, 0.075, z + side * (ROAD_WIDTH / 2 + 0.5));
        this.scene.add(sw);
      }
    }

    // Vertical roads
    for (const x of rp) {
      const road = new THREE.Mesh(
        new THREE.PlaneGeometry(ROAD_WIDTH, GROUND_SIZE),
        roadMat
      );
      road.rotation.x = -Math.PI / 2;
      road.position.set(x, 0.02, 0);
      this.scene.add(road);

      for (const side of [-1, 1]) {
        const sw = new THREE.Mesh(
          new THREE.BoxGeometry(1, 0.15, GROUND_SIZE),
          sidewalkMat
        );
        sw.position.set(x + side * (ROAD_WIDTH / 2 + 0.5), 0.075, 0);
        this.scene.add(sw);
      }
    }
  }

  _createLaneMarkings() {
    const rp = this.roadPositions;
    const dashLen = 3;
    const gapLen = 3;
    const markWidth = 0.25;

    // Merge all dashes into one geometry to minimize draw calls
    const positions = [];
    const addQuad = (cx, cz, hw, hd) => {
      // Two triangles for a flat quad at y=0.03
      const y = 0.03;
      positions.push(
        cx - hw, y, cz - hd,  cx + hw, y, cz - hd,  cx + hw, y, cz + hd,
        cx - hw, y, cz - hd,  cx + hw, y, cz + hd,  cx - hw, y, cz + hd,
      );
    };

    // Horizontal roads
    for (const z of rp) {
      for (let x = -HALF - 20; x < HALF + 20; x += dashLen + gapLen) {
        if (this._isIntersection(x, z)) continue;
        addQuad(x + dashLen / 2, z, dashLen / 2, markWidth / 2);
      }
    }

    // Vertical roads
    for (const x of rp) {
      for (let z = -HALF - 20; z < HALF + 20; z += dashLen + gapLen) {
        if (this._isIntersection(x, z)) continue;
        addQuad(x, z + dashLen / 2, markWidth / 2, dashLen / 2);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.computeVertexNormals();
    const mat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.scene.add(new THREE.Mesh(geo, mat));
  }

  _isIntersection(x, z) {
    const rp = this.roadPositions;
    for (const rx of rp) {
      for (const rz of rp) {
        if (
          Math.abs(x - rx) < ROAD_WIDTH / 2 + 1 &&
          Math.abs(z - rz) < ROAD_WIDTH / 2 + 1
        ) {
          return true;
        }
      }
    }
    return false;
  }

  _createBuildings() {
    const rand = mulberry32(42);
    const rp = this.roadPositions;

    for (let bi = 0; bi < GRID; bi++) {
      for (let bj = 0; bj < GRID; bj++) {
        const blockCenterX = (rp[bi] + rp[bi + 1]) / 2;
        const blockCenterZ = (rp[bj] + rp[bj + 1]) / 2;

        const numBuildings = 2 + Math.floor(rand() * 3);
        for (let b = 0; b < numBuildings; b++) {
          const w = 6 + rand() * 12;
          const d = 6 + rand() * 12;
          const h = 5 + rand() * 18;
          const color =
            BUILDING_COLORS[Math.floor(rand() * BUILDING_COLORS.length)];

          const bx = blockCenterX + (rand() - 0.5) * (BLOCK_SIZE - w - 4);
          const bz = blockCenterZ + (rand() - 0.5) * (BLOCK_SIZE - d - 4);

          const geo = new THREE.BoxGeometry(w, h, d);
          const mat = new THREE.MeshBasicMaterial({ color });
          const mesh = new THREE.Mesh(geo, mat);
          mesh.position.set(bx, h / 2, bz);
          this.scene.add(mesh);

          // Roof accent
          const roofGeo = new THREE.BoxGeometry(w + 0.4, 0.3, d + 0.4);
          const roofMat = new THREE.MeshBasicMaterial({
            color: new THREE.Color(color).multiplyScalar(0.7),
          });
          const roof = new THREE.Mesh(roofGeo, roofMat);
          roof.position.set(bx, h + 0.15, bz);
          this.scene.add(roof);

          // Collider
          const box = new THREE.Box3().setFromObject(mesh);
          this.colliders.push({ box, mesh });
        }
      }
    }
  }

  _createTrees() {
    const rand = mulberry32(123);
    const rp = this.roadPositions;
    const trunkMat = new THREE.MeshBasicMaterial({ color: 0x5c3a1e });
    const leafMat = new THREE.MeshBasicMaterial({ color: 0x2d8a4e });
    const leafMat2 = new THREE.MeshBasicMaterial({ color: 0x3ba55d });

    // Place trees along road edges
    for (const rx of rp) {
      for (let z = -HALF - 10; z < HALF + 10; z += 8 + rand() * 6) {
        if (this._isIntersection(rx, z)) continue;
        for (const side of [-1, 1]) {
          if (rand() > 0.5) continue;
          const x = rx + side * (ROAD_WIDTH / 2 + 2.5);
          this._placeTree(x, z, rand, trunkMat, rand() > 0.5 ? leafMat : leafMat2);
        }
      }
    }

    for (const rz of rp) {
      for (let x = -HALF - 10; x < HALF + 10; x += 8 + rand() * 6) {
        if (this._isIntersection(x, rz)) continue;
        for (const side of [-1, 1]) {
          if (rand() > 0.5) continue;
          const z = rz + side * (ROAD_WIDTH / 2 + 2.5);
          this._placeTree(x, z, rand, trunkMat, rand() > 0.5 ? leafMat : leafMat2);
        }
      }
    }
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

    // Tree collider (cylinder approximation as box)
    const treeBox = new THREE.Box3(
      new THREE.Vector3(x - 0.5, 0, z - 0.5),
      new THREE.Vector3(x + 0.5, trunkH + canopyH, z + 0.5)
    );
    this.colliders.push({ box: treeBox, mesh: trunk });
  }

  _createBoundaryWalls() {
    // Invisible walls at map edges
    const wallH = 5;
    const wallThick = 2;
    const extent = HALF + 15;

    const positions = [
      { x: 0, z: extent, sx: extent * 2, sz: wallThick },
      { x: 0, z: -extent, sx: extent * 2, sz: wallThick },
      { x: extent, z: 0, sx: wallThick, sz: extent * 2 },
      { x: -extent, z: 0, sx: wallThick, sz: extent * 2 },
    ];

    for (const p of positions) {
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

  // Get the start position (on a road, near center)
  getStartPosition() {
    return new THREE.Vector3(this.roadPositions[1], 0, this.roadPositions[1] + 15);
  }

  getStartRotation() {
    return 0; // facing +z direction
  }
}
