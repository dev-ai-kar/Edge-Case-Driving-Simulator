// Copied from simulation/js/car.js (dev-ai-kar/vla-driving-simulation @74da9d7).
// Edits: constructor takes {input, color}; keyboard input off when input === false.
// Only the mesh is used for drawing; movement comes from physics.js.
import * as THREE from 'three';

// Physics constants
const MAX_SPEED = 18;
const MAX_REVERSE_SPEED = 8;
const ACCELERATION = 14;
const BRAKE_FORCE = 30;
const FRICTION = 8;
const TURN_RATE = 2.2;       // radians/sec at full steer -- constant, smooth
const STEER_SMOOTHING = 10;  // how fast steering input ramps up/down

// Car dimensions
const BODY_W = 2.2;
const BODY_H = 1.0;
const BODY_L = 4.0;
const ROOF_W = 1.8;
const ROOF_H = 0.8;
const ROOF_L = 2.0;

export class Car {
  constructor(scene, opts = {}) {
    this.scene = scene;
    this.opts = opts;

    // Physics state
    this.position = new THREE.Vector3(0, 0, 0);
    this.heading = 0; // yaw angle in radians
    this.speed = 0;
    this.steeringAngle = 0;

    // Input state
    this.keys = {
      forward: false,
      backward: false,
      left: false,
      right: false,
      brake: false,
    };

    // Build the car mesh
    this.group = new THREE.Group();
    this._buildMesh();
    scene.add(this.group);

    // Collision
    this._collisionBox = new THREE.Box3();
    this._prevPosition = new THREE.Vector3();

    // Setup keyboard listeners
    if (opts.input !== false) this._setupInput();
  }

  _buildMesh() {
    // Body
    const bodyGeo = new THREE.BoxGeometry(BODY_W, BODY_H, BODY_L);
    const bodyMat = new THREE.MeshBasicMaterial({ color: this.opts.color ?? 0xd44040 });
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    body.position.y = 0.7;
    this.group.add(body);

    // Roof / cabin
    const roofGeo = new THREE.BoxGeometry(ROOF_W, ROOF_H, ROOF_L);
    const roofMat = new THREE.MeshBasicMaterial({ color: this.opts.roof ?? 0xb83030 });
    const roof = new THREE.Mesh(roofGeo, roofMat);
    roof.position.y = 1.2 + ROOF_H / 2;
    roof.position.z = -0.2;
    this.group.add(roof);

    // Windshield (front)
    const windGeo = new THREE.PlaneGeometry(ROOF_W - 0.1, ROOF_H - 0.1);
    const windMat = new THREE.MeshBasicMaterial({
      color: 0x88bbee,
      transparent: true,
      opacity: 0.6,
      side: THREE.DoubleSide,
    });
    const windshield = new THREE.Mesh(windGeo, windMat);
    windshield.position.set(0, 1.2 + ROOF_H / 2, -0.2 + ROOF_L / 2 + 0.01);
    this.group.add(windshield);

    // Headlights
    const hlGeo = new THREE.BoxGeometry(0.4, 0.25, 0.1);
    const hlMat = new THREE.MeshBasicMaterial({ color: 0xffffaa });
    for (const side of [-0.7, 0.7]) {
      const hl = new THREE.Mesh(hlGeo, hlMat);
      hl.position.set(side, 0.6, BODY_L / 2 + 0.05);
      this.group.add(hl);
    }

    // Tail lights
    const tlMat = new THREE.MeshBasicMaterial({ color: 0xff2222 });
    for (const side of [-0.7, 0.7]) {
      const tl = new THREE.Mesh(hlGeo, tlMat);
      tl.position.set(side, 0.6, -BODY_L / 2 - 0.05);
      this.group.add(tl);
    }

    // Wheels
    const wheelGeo = new THREE.CylinderGeometry(0.35, 0.35, 0.3, 12);
    const wheelMat = new THREE.MeshBasicMaterial({ color: 0x222222 });
    this.wheels = [];

    const wheelPositions = [
      { x: -BODY_W / 2 - 0.15, z: 1.2 }, // front-left
      { x: BODY_W / 2 + 0.15, z: 1.2 }, // front-right
      { x: -BODY_W / 2 - 0.15, z: -1.2 }, // rear-left
      { x: BODY_W / 2 + 0.15, z: -1.2 }, // rear-right
    ];

    for (const wp of wheelPositions) {
      const wheel = new THREE.Mesh(wheelGeo, wheelMat);
      wheel.rotation.z = Math.PI / 2;
      wheel.position.set(wp.x, 0.35, wp.z);
      this.group.add(wheel);
      this.wheels.push(wheel);
    }

    // Axle hub caps (small bright discs)
    const hubGeo = new THREE.CylinderGeometry(0.12, 0.12, 0.32, 8);
    const hubMat = new THREE.MeshBasicMaterial({ color: 0xcccccc });
    for (const wp of wheelPositions) {
      const hub = new THREE.Mesh(hubGeo, hubMat);
      hub.rotation.z = Math.PI / 2;
      hub.position.set(wp.x, 0.35, wp.z);
      this.group.add(hub);
    }
  }

  _setupInput() {
    window.addEventListener('keydown', (e) => {
      this._handleKey(e.code, true);
    });
    window.addEventListener('keyup', (e) => {
      this._handleKey(e.code, false);
    });
  }

  _handleKey(code, pressed) {
    switch (code) {
      case 'ArrowUp':
        this.keys.forward = pressed;
        break;
      case 'ArrowDown':
        this.keys.backward = pressed;
        break;
      case 'ArrowLeft':
        this.keys.left = pressed;
        break;
      case 'ArrowRight':
        this.keys.right = pressed;
        break;
      case 'Space':
        this.keys.brake = pressed;
        break;
    }
  }

  // Set controls programmatically (for inference mode)
  setControls(forward, backward, left, right) {
    this.keys.forward = forward;
    this.keys.backward = backward;
    this.keys.left = left;
    this.keys.right = right;
  }

  update(dt, colliders) {
    if (dt <= 0 || dt > 0.1) return; // guard against huge steps

    this._prevPosition.copy(this.position);

    // Acceleration / braking
    if (this.keys.brake) {
      // Apply brakes
      if (Math.abs(this.speed) < 0.5) {
        this.speed = 0;
      } else {
        this.speed -= Math.sign(this.speed) * BRAKE_FORCE * dt;
      }
    } else if (this.keys.forward) {
      this.speed += ACCELERATION * dt;
    } else if (this.keys.backward) {
      this.speed -= ACCELERATION * dt;
    }

    // Friction (always opposes motion)
    if (!this.keys.forward && !this.keys.backward && !this.keys.brake) {
      if (Math.abs(this.speed) < FRICTION * dt) {
        this.speed = 0;
      } else {
        this.speed -= Math.sign(this.speed) * FRICTION * dt;
      }
    }

    // Clamp speed
    this.speed = THREE.MathUtils.clamp(this.speed, -MAX_REVERSE_SPEED, MAX_SPEED);

    // Steering: smooth input ramp using exponential smoothing
    let targetSteer = 0;
    if (this.keys.left) targetSteer = 1;
    else if (this.keys.right) targetSteer = -1;

    // Exponential smoothing gives consistent, jitter-free transitions
    const blend = 1 - Math.exp(-STEER_SMOOTHING * dt);
    this.steeringAngle += (targetSteer - this.steeringAngle) * blend;

    // Turn heading at a constant rate proportional to steeringAngle
    // Only turn when actually moving (scaled by speed fraction, min 0)
    const speedFraction = THREE.MathUtils.clamp(
      Math.abs(this.speed) / 5, 0, 1
    );
    this.heading += this.steeringAngle * TURN_RATE * speedFraction * dt;

    // Update position
    this.position.x += Math.sin(this.heading) * this.speed * dt;
    this.position.z += Math.cos(this.heading) * this.speed * dt;

    // Collision detection -- returns true if collided
    this.collided = this._resolveCollisions(colliders);

    // Sync mesh to physics state
    this.group.position.copy(this.position);
    this.group.rotation.y = this.heading;

    // Animate front wheels turning (steeringAngle is -1..1, scale to visual angle)
    if (this.wheels.length >= 2) {
      const visualSteer = this.steeringAngle * 0.5;
      this.wheels[0].rotation.y = visualSteer;
      this.wheels[1].rotation.y = visualSteer;
    }

    // Spin wheels based on speed
    const spinRate = this.speed * dt * 2;
    for (const wheel of this.wheels) {
      wheel.rotation.x += spinRate;
    }
  }

  _resolveCollisions(colliders) {
    // Build car bounding box
    const halfW = BODY_W / 2 + 0.3;
    const halfL = BODY_L / 2 + 0.1;
    this._collisionBox.min.set(
      this.position.x - halfW,
      0,
      this.position.z - halfL
    );
    this._collisionBox.max.set(
      this.position.x + halfW,
      BODY_H + 0.5,
      this.position.z + halfL
    );

    for (const collider of colliders) {
      if (this._collisionBox.intersectsBox(collider.box)) {
        // Push back to previous position
        this.position.copy(this._prevPosition);
        this.speed *= -0.3; // bounce
        if (Math.abs(this.speed) < 1) this.speed = 0;

        // Update collision box after correction
        this._collisionBox.min.set(
          this.position.x - halfW,
          0,
          this.position.z - halfL
        );
        this._collisionBox.max.set(
          this.position.x + halfW,
          BODY_H + 0.5,
          this.position.z + halfL
        );

        return true; // collision occurred
      }
    }
    return false;
  }

  // Get the first-person camera position and target
  getFPVCameraPosition() {
    // Camera at the driver's eye level, at the front of the car
    const offset = new THREE.Vector3(0, 1.8, BODY_L / 2 - 0.5);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(offset);
  }

  getFPVLookAt() {
    // Look forward and downward so the road is visible in the captured frame
    // Camera is at y=1.8; aiming at y=0.3, 6.5 units ahead gives ~13 deg downtilt
    const forward = new THREE.Vector3(0, 0.3, BODY_L / 2 + 6);
    forward.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(forward);
  }

  // Third-person camera
  getTPCameraPosition() {
    const offset = new THREE.Vector3(0, 8, -14);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(offset);
  }

  getTPLookAt() {
    const offset = new THREE.Vector3(0, 1, 5);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(offset);
  }

  // Get normalized state for data recording
  getState() {
    return {
      speed: this.speed,
      maxSpeed: MAX_SPEED,
      normalizedSpeed: this.speed / MAX_SPEED,
      steeringAngle: this.steeringAngle,
      normalizedSteering: this.steeringAngle,
      heading: this.heading,
      position: { x: this.position.x, z: this.position.z },
      actions: {
        forward: this.keys.forward ? 1 : 0,
        backward: this.keys.backward ? 1 : 0,
        left: this.keys.left ? 1 : 0,
        right: this.keys.right ? 1 : 0,
      },
    };
  }

  // Reset to a specific position
  reset(position, heading) {
    this.position.copy(position);
    this.heading = heading;
    this.speed = 0;
    this.steeringAngle = 0;
    this.keys = {
      forward: false,
      backward: false,
      left: false,
      right: false,
      brake: false,
    };
    this.group.position.copy(this.position);
    this.group.rotation.y = this.heading;
  }

  // Re-add the car group to a new scene (after scene.clear())
  addToScene(newScene) {
    this.scene = newScene;
    newScene.add(this.group);
  }
}
