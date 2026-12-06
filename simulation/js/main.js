import * as THREE from 'three';
import { Environment } from './environment.js';
import { TrackEnvironment } from './trackEnvironment.js';
import { ForkEnvironment } from './forkEnvironment.js';
import { Car } from './car.js';
import { DataCollector, INTENT_TEXTS } from './datacollector.js';
import { VLAInference } from './inference.js';

// ---- Scene setup ----

const canvas = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: false,
  powerPreference: 'high-performance',
});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(1);
renderer.shadowMap.enabled = false;

let scene = new THREE.Scene();

// Cameras
const fov = 70;
const aspect = window.innerWidth / window.innerHeight;
const fpCamera = new THREE.PerspectiveCamera(fov, aspect, 0.5, 200);
const tpCamera = new THREE.PerspectiveCamera(fov, aspect, 0.5, 200);
let activeCamera = tpCamera;
let cameraMode = 'tp'; // 'fp' or 'tp'

// ---- Build world ----

let currentMap = 'fork';
let environment = new ForkEnvironment(scene);
const car = new Car(scene);

// Place car at start
let startPos = environment.getStartPosition();
let startRot = environment.getStartRotation();
car.reset(startPos, startRot);

// ---- Map switching ----

function switchMap(mapName) {
  if (mapName === currentMap) return;
  currentMap = mapName;

  // Create a fresh scene to avoid stale WebGL state
  scene = new THREE.Scene();

  // Rebuild environment
  if (mapName === 'track') {
    environment = new TrackEnvironment(scene);
  } else if (mapName === 'fork') {
    environment = new ForkEnvironment(scene);
  } else {
    environment = new Environment(scene);
  }

  // Re-add car to scene
  car.addToScene(scene);

  // Reset car to new start position
  startPos = environment.getStartPosition();
  startRot = environment.getStartRotation();
  car.reset(startPos, startRot);

  // Update collector scene reference
  collector.scene = scene;

  // Update language intent options based on map
  const langSelect = document.getElementById('language-select');
  langSelect.innerHTML = '';
  if (mapName === 'fork') {
    langSelect.add(new Option('Always take left', '0'));
    langSelect.add(new Option('Always take right', '1'));
  } else {
    langSelect.add(new Option('Drive', '0'));
  }
}


// ---- Data collection + inference ----

const collector = new DataCollector(renderer, scene, fpCamera);
const inference = new VLAInference();

// ---- State ----

let mode = 'training'; // 'training' or 'inference'
let inferenceRunning = false;
let inferenceInterval = null;

const clock = new THREE.Clock();
let frameCount = 0;
let fpsTimer = 0;
let currentFps = 0;

// ---- Inference thresholds (adjustable via UI sliders) ----
window.inferenceThresholds = { fwd: 0.50, leftMin: 0.40, rightMin: 0.35, turnDiff: 0.10 };

// Wire up threshold sliders
for (const [key, elId, valId] of [
  ['fwd', 'thresh-fwd', 'thresh-fwd-val'],
  ['leftMin', 'thresh-left', 'thresh-left-val'],
  ['rightMin', 'thresh-right', 'thresh-right-val'],
  ['turnDiff', 'thresh-diff', 'thresh-diff-val'],
]) {
  const slider = document.getElementById(elId);
  const label = document.getElementById(valId);
  if (slider && label) {
    slider.addEventListener('input', () => {
      const v = slider.value / 100;
      window.inferenceThresholds[key] = v;
      label.textContent = v.toFixed(2);
    });
  }
}

// ---- DOM references ----

const els = {
  modeTabs: document.querySelectorAll('.tab'),
  trainingPanel: document.getElementById('training-panel'),
  inferencePanel: document.getElementById('inference-panel'),
  cameraLabel: document.getElementById('camera-label'),
  languageSelect: document.getElementById('language-select'),
  statSpeed: document.getElementById('stat-speed'),
  statSteering: document.getElementById('stat-steering'),
  statSamples: document.getElementById('stat-samples'),
  statFps: document.getElementById('stat-fps'),
  btnRecord: document.getElementById('btn-record'),
  btnStop: document.getElementById('btn-stop'),
  btnDownload: document.getElementById('btn-download'),
  btnClear: document.getElementById('btn-clear'),
  recordingIndicator: document.getElementById('recording-indicator'),
  modelUpload: document.getElementById('model-upload'),
  btnStartInference: document.getElementById('btn-start-inference'),
  btnStopInference: document.getElementById('btn-stop-inference'),
  inferenceStatus: document.getElementById('inference-status'),
  inferencePredictions: document.getElementById('inference-predictions'),
  predAction: document.getElementById('pred-action'),
  predConfidence: document.getElementById('pred-confidence'),
  fpvContainer: document.getElementById('fpv-container'),
  fpvCanvas: document.getElementById('fpv-canvas'),
  btnVoice: document.getElementById('btn-voice'),
  voiceStatus: document.getElementById('voice-status'),
};

// ---- FPV canvas setup (separate from main renderer to avoid flickering) ----
const fpvCtx = els.fpvCanvas.getContext('2d');

// ---- Voice command setup (Web Speech API) ----

let voiceActive = false;
let recognition = null;

function setupVoiceCommands() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    console.warn('Speech recognition not supported in this browser');
    return;
  }

  recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = false;
  recognition.lang = 'en-US';

  recognition.onresult = (event) => {
    const last = event.results[event.results.length - 1];
    if (!last.isFinal) return;
    const text = last[0].transcript.toLowerCase().trim();
    console.log('Voice:', text);

    // Match intent from spoken words
    if (text.includes('right')) {
      setLanguageIntent(0);
    } else if (text.includes('left')) {
      setLanguageIntent(1);
    }
  };

  recognition.onerror = (event) => {
    // Silently restart on transient errors
    if (event.error === 'no-speech' || event.error === 'aborted') return;
    console.warn('Voice error:', event.error);
  };

  recognition.onend = () => {
    // Auto-restart if voice mode is still active
    if (voiceActive) {
      try { recognition.start(); } catch (e) { /* already started */ }
    }
  };
}

function setLanguageIntent(id) {
  els.languageSelect.value = id;
  // Flash the select to show it changed
  els.languageSelect.style.transition = 'background 0.15s';
  els.languageSelect.style.background = 'rgba(59, 130, 246, 0.4)';
  setTimeout(() => {
    els.languageSelect.style.background = '';
  }, 400);
}

function toggleVoice() {
  if (!recognition) setupVoiceCommands();
  if (!recognition) {
    els.voiceStatus.textContent = 'Not supported';
    return;
  }

  voiceActive = !voiceActive;
  if (voiceActive) {
    recognition.start();
    els.btnVoice.classList.add('voice-active');
    els.voiceStatus.textContent = 'Listening...';
  } else {
    recognition.stop();
    els.btnVoice.classList.remove('voice-active');
    els.voiceStatus.textContent = '';
  }
}

setupVoiceCommands();

// ---- UI event handlers ----

// Mode switching
els.modeTabs.forEach((tab) => {
  tab.addEventListener('click', () => {
    els.modeTabs.forEach((t) => t.classList.remove('active'));
    tab.classList.add('active');
    mode = tab.dataset.mode;

    if (mode === 'training') {
      els.trainingPanel.classList.remove('hidden');
      els.inferencePanel.classList.add('hidden');
      stopInference();
    } else {
      els.trainingPanel.classList.add('hidden');
      els.inferencePanel.classList.remove('hidden');
      collector.stopRecording();
      els.recordingIndicator.classList.add('hidden');
      els.btnRecord.disabled = false;
      els.btnStop.disabled = true;
    }
  });
});

// Map switching
document.getElementById('map-select').addEventListener('change', (e) => {
  switchMap(e.target.value);
  e.target.blur(); // return focus to page so keyboard shortcuts work
});

// Blur language select after change too
els.languageSelect.addEventListener('change', () => {
  els.languageSelect.blur();
});

// Camera toggle
window.addEventListener('keydown', (e) => {
  // Ignore keyboard shortcuts when a dropdown/input has focus
  const tag = document.activeElement?.tagName;
  if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') {
    return;
  }

  if (e.code === 'KeyC') {
    cameraMode = cameraMode === 'tp' ? 'fp' : 'tp';
    activeCamera = cameraMode === 'tp' ? tpCamera : fpCamera;
    els.cameraLabel.textContent =
      cameraMode === 'tp'
        ? 'Third Person (press C to switch)'
        : 'First Person (press C to switch)';
  }
  if (e.code === 'KeyR' && mode === 'training') {
    if (!collector.recording) {
      startRecording();
    } else {
      stopRecording();
    }
  }
  if (e.code === 'KeyD' && mode === 'training' && collector.sampleCount > 0) {
    collector.downloadDataset();
    collector.clearData();
    els.statSamples.textContent = '0';
    els.btnDownload.disabled = true;
  }
  // Prevent arrow keys from scrolling the page
  if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) {
    e.preventDefault();
  }
});

// Voice command toggle
document.addEventListener('toggle-voice', toggleVoice);

// Recording controls
els.btnRecord.addEventListener('click', startRecording);
els.btnStop.addEventListener('click', stopRecording);
els.btnDownload.addEventListener('click', () => collector.downloadDataset());
els.btnClear.addEventListener('click', () => {
  collector.clearData();
  els.statSamples.textContent = '0';
  els.btnDownload.disabled = true;
});

function startRecording() {
  collector.startRecording();
  els.btnRecord.disabled = true;
  els.btnStop.disabled = false;
  els.recordingIndicator.classList.remove('hidden');
  els.fpvContainer.classList.remove('hidden');
}

function stopRecording() {
  collector.stopRecording();
  els.btnRecord.disabled = false;
  els.btnStop.disabled = true;
  els.recordingIndicator.classList.add('hidden');
  if (collector.sampleCount > 0) {
    collector.downloadDataset();
    collector.clearData();
    els.statSamples.textContent = '0';
    els.btnDownload.disabled = true;
  }
}

// Inference controls -- file upload or drag-and-drop
async function handleModelFile(file) {
  if (!file) return;
  const dropzone = document.getElementById('model-dropzone');
  const dropText = document.getElementById('dropzone-text');
  dropText.textContent = 'Loading model...';
  els.inferenceStatus.textContent = 'Loading model...';
  try {
    const info = await inference.loadModel(file);
    els.inferenceStatus.textContent = `Model loaded (${info.type})`;
    dropText.textContent = file.name;
    els.btnStartInference.disabled = false;
  } catch (err) {
    els.inferenceStatus.textContent = `Error: ${err.message}`;
    dropText.textContent = 'Drop model.json here';
    els.btnStartInference.disabled = true;
  }
}

els.modelUpload.addEventListener('change', (e) => handleModelFile(e.target.files[0]));

// Drag and drop on the dropzone
const dropzone = document.getElementById('model-dropzone');
dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('drag-over');
});
dropzone.addEventListener('dragleave', () => {
  dropzone.classList.remove('drag-over');
});
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.name.endsWith('.json')) {
    handleModelFile(file);
  }
});

// Server connection
document.getElementById('btn-connect-server').addEventListener('click', async () => {
  const url = document.getElementById('server-url').value.trim();
  if (!url) return;
  els.inferenceStatus.textContent = 'Connecting...';
  try {
    const info = await inference.connectServer(url);
    els.inferenceStatus.textContent = `Connected to server`;
    els.btnStartInference.disabled = false;
  } catch (err) {
    els.inferenceStatus.textContent = `Server error: ${err.message}`;
    els.btnStartInference.disabled = true;
  }
});

els.btnStartInference.addEventListener('click', startInference);
els.btnStopInference.addEventListener('click', stopInference);

function startInference() {
  if (!inference.isLoaded) return;
  inferenceRunning = true;
  els.btnStartInference.disabled = true;
  els.btnStopInference.disabled = false;
  els.inferencePredictions.classList.remove('hidden');
  els.fpvContainer.classList.remove('hidden');
  els.inferenceStatus.textContent = 'Autopilot active';
}

function stopInference() {
  inferenceRunning = false;
  els.btnStartInference.disabled = !inference.isLoaded;
  els.btnStopInference.disabled = true;
  els.inferencePredictions.classList.add('hidden');
  els.inferenceStatus.textContent = inference.isLoaded
    ? 'Model loaded (stopped)'
    : 'No model loaded';
  // Release car controls
  car.setControls(false, false, false, false);
}

// ---- Resize handling ----

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h);
  fpCamera.aspect = w / h;
  fpCamera.updateProjectionMatrix();
  tpCamera.aspect = w / h;
  tpCamera.updateProjectionMatrix();
});

// ---- FPV inset rendering (to separate canvas, no flickering) ----

function renderFPVInset() {
  const S = 64;
  const pixels = collector.pixels;
  const currentTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(collector.renderTarget);
  renderer.render(scene, fpCamera);
  renderer.setRenderTarget(currentTarget);
  renderer.readRenderTargetPixels(collector.renderTarget, 0, 0, S, S, pixels);

  const imgData = fpvCtx.createImageData(S, S);
  for (let y = 0; y < S; y++) {
    const src = (S - 1 - y) * S * 4;
    const dst = y * S * 4;
    for (let x = 0; x < S * 4; x++) {
      imgData.data[dst + x] = pixels[src + x];
    }
  }
  fpvCtx.putImageData(imgData, 0, 0);
}

// ---- Inference loop ----

// Offscreen canvas for capturing base64 for server mode
const serverCanvas = document.createElement('canvas');
serverCanvas.width = 64; serverCanvas.height = 64;
const serverCtx = serverCanvas.getContext('2d');
let lastServerSendTime = 0;

function captureBase64ForServer() {
  const pixels = collector.pixels;
  const S = 64;
  const currentTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(collector.renderTarget);
  renderer.render(scene, fpCamera);
  renderer.setRenderTarget(currentTarget);
  renderer.readRenderTargetPixels(collector.renderTarget, 0, 0, S, S, pixels);
  const imgData = serverCtx.createImageData(S, S);
  for (let y = 0; y < S; y++) {
    const src = (S - 1 - y) * S * 4;
    const dst = y * S * 4;
    for (let x = 0; x < S * 4; x++) imgData.data[dst + x] = pixels[src + x];
  }
  serverCtx.putImageData(imgData, 0, 0);
  return serverCanvas.toDataURL('image/png');
}

function runInference() {
  if (!inferenceRunning || !inference.isLoaded) return;

  const languageId = parseInt(els.languageSelect.value, 10);
  let result;

  if (inference.backend === 'server') {
    // Send frame to server at ~10 Hz (not every frame)
    const now = performance.now();
    let b64 = null;
    if (now - lastServerSendTime > 100) {
      b64 = captureBase64ForServer();
      lastServerSendTime = now;
    }
    result = inference.predict(null, languageId, b64);
  } else {
    const tensor = collector.captureStackedTensor();
    result = inference.predict(tensor, languageId);
  }

  if (!result || !result.actions) {
    // No prediction yet (waiting for server) -- keep moving forward
    car.setControls(true, false, false, false);
    return;
  }

  // Default to forward if no action predicted (avoids car stopping)
  const fwd = result.actions.forward || (!result.actions.backward && !result.actions.left && !result.actions.right);
  car.setControls(
    fwd,
    result.actions.backward,
    result.actions.left,
    result.actions.right
  );

  const activeActions = Object.entries(result.actions)
    .filter(([, v]) => v)
    .map(([k]) => k);
  if (activeActions.length === 0) activeActions.push('forward (default)');
  els.predAction.textContent = activeActions.join(' + ');

  const c = result.confidences;
  els.predConfidence.textContent =
    `F:${(c.forward||0).toFixed(2)} B:${(c.backward||0).toFixed(2)} L:${(c.left||0).toFixed(2)} R:${(c.right||0).toFixed(2)}`;
}

// ---- Main animation loop ----

function animate() {
  requestAnimationFrame(animate);

  const dt = clock.getDelta();
  const elapsed = clock.getElapsedTime();

  // FPS counter
  frameCount++;
  fpsTimer += dt;
  if (fpsTimer >= 1.0) {
    currentFps = frameCount;
    frameCount = 0;
    fpsTimer = 0;
  }

  // Update car physics
  car.update(dt, environment.colliders);

  // Reset to start on collision or reaching the endpoint (fork map)
  if (car.collided) {
    car.reset(startPos, startRot);
  }
  if (currentMap === 'fork' && car.position) {
    if (car.position.z < -63) {
      // Auto-download and clear data if recording
      if (mode === 'training' && collector.recording && collector.sampleCount > 0) {
        collector.downloadDataset();
        collector.clearData();
        els.statSamples.textContent = '0';
      }
      car.reset(startPos, startRot);
    }
  }

  // Update cameras -- snap directly for zero-latency feel
  fpCamera.position.copy(car.getFPVCameraPosition());
  fpCamera.lookAt(car.getFPVLookAt());

  tpCamera.position.copy(car.getTPCameraPosition());
  tpCamera.lookAt(car.getTPLookAt());

  // Data collection (training mode) -- action-based sampling:
  // Capture every left/right frame, but only every 10th forward-only frame.
  // Skip frames with no action at all.
  if (mode === 'training' && collector.recording) {
    const languageId = parseInt(els.languageSelect.value, 10);
    const state = car.getState();
    const now = performance.now();
    const a = state.actions;
    const isTurn = a.left || a.right;
    const isForward = a.forward && !isTurn;

    if (isTurn) {
      collector.capture(now, state, languageId);
    } else if (isForward) {
      collector._fwdCount = (collector._fwdCount || 0) + 1;
      if (collector._fwdCount >= 10) {
        collector.capture(now, state, languageId);
        collector._fwdCount = 0;
      }
    }
    // no action = skip
  }

  // Inference (inference mode)
  if (mode === 'inference' && inferenceRunning) {
    runInference();
  }

  // Update stats UI
  const state = car.getState();
  els.statSpeed.textContent = Math.abs(state.speed).toFixed(1);
  els.statSteering.textContent = state.normalizedSteering.toFixed(2);
  els.statSamples.textContent = collector.sampleCount;
  els.statFps.textContent = currentFps;

  // Render main viewport
  renderer.render(scene, activeCamera);

  // Render FPV inset to its own canvas (no flicker)
  renderFPVInset();

}

animate();

console.log('VLA Driving Simulator initialized');
console.log('Controls: Arrow keys to drive, C to toggle camera, R to record');
