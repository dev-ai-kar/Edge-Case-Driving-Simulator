import * as THREE from 'three';

// Capture resolution for the VLA model (v1: single 64x64 frame)
const CAPTURE_W = 64;
const CAPTURE_H = 64;
const FRAME_STACK = 1; // single frame for v1 model
const STACK_CHANNELS = FRAME_STACK * 3; // 3

// Language intent labels matching the select options
export const INTENT_LABELS = [
  'drive',
];

export const INTENT_TEXTS = [
  'Drive',
];

export class DataCollector {
  constructor(renderer, scene, fpCamera) {
    this.renderer = renderer;
    this.scene = scene;
    this.fpCamera = fpCamera;

    // Offscreen render target for capturing first-person view
    this.renderTarget = new THREE.WebGLRenderTarget(CAPTURE_W, CAPTURE_H, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
    });

    // Offscreen canvas for image conversion
    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width = CAPTURE_W;
    this.offCanvas.height = CAPTURE_H;
    this.offCtx = this.offCanvas.getContext('2d');

    // Pixel buffer
    this.pixels = new Uint8Array(CAPTURE_W * CAPTURE_H * 4);

    // Frame ring buffer for multi-frame stacking (inference)
    this.frameBuffer = [];
    for (let i = 0; i < FRAME_STACK; i++) {
      this.frameBuffer.push(new Float32Array(3 * CAPTURE_H * CAPTURE_W));
    }
    this.frameIdx = 0;
    this.framesCollected = 0;

    // Recording state
    this.recording = false;
    this.samples = [];
    this.captureIntervalMs = 0;
    this.lastCaptureTime = 0;
  }

  startRecording() {
    this.recording = true;
    this.lastCaptureTime = 0;
  }

  stopRecording() {
    this.recording = false;
  }

  clearData() {
    this.samples = [];
  }

  get sampleCount() {
    return this.samples.length;
  }

  // Render and read pixels into this.pixels
  _renderToPixels() {
    const currentTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.renderTarget);
    this.renderer.render(this.scene, this.fpCamera);
    this.renderer.setRenderTarget(currentTarget);
    this.renderer.readRenderTargetPixels(
      this.renderTarget, 0, 0, CAPTURE_W, CAPTURE_H, this.pixels
    );
  }

  // Convert current pixels to CHW Float32Array [3, H, W], flipped vertically
  _pixelsToTensor(target) {
    for (let y = 0; y < CAPTURE_H; y++) {
      const srcY = CAPTURE_H - 1 - y;
      for (let x = 0; x < CAPTURE_W; x++) {
        const srcIdx = (srcY * CAPTURE_W + x) * 4;
        const dstIdx = y * CAPTURE_W + x;
        target[0 * CAPTURE_H * CAPTURE_W + dstIdx] = this.pixels[srcIdx] / 255;
        target[1 * CAPTURE_H * CAPTURE_W + dstIdx] = this.pixels[srcIdx + 1] / 255;
        target[2 * CAPTURE_H * CAPTURE_W + dstIdx] = this.pixels[srcIdx + 2] / 255;
      }
    }
  }

  // Push current frame into the ring buffer
  _pushFrame() {
    this._renderToPixels();
    this._pixelsToTensor(this.frameBuffer[this.frameIdx % FRAME_STACK]);
    this.frameIdx++;
    this.framesCollected = Math.min(this.framesCollected + 1, FRAME_STACK);
  }

  // Call this every frame; captures single 64x64 frames for the dataset
  capture(timestamp, carState, languageId) {
    if (!this.recording) return false;
    if (timestamp - this.lastCaptureTime < this.captureIntervalMs) return false;

    this.lastCaptureTime = timestamp;

    this._renderToPixels();

    // Flip and write to canvas for base64 export
    const imageData = this.offCtx.createImageData(CAPTURE_W, CAPTURE_H);
    for (let y = 0; y < CAPTURE_H; y++) {
      const srcRow = (CAPTURE_H - 1 - y) * CAPTURE_W * 4;
      const dstRow = y * CAPTURE_W * 4;
      for (let x = 0; x < CAPTURE_W * 4; x++) {
        imageData.data[dstRow + x] = this.pixels[srcRow + x];
      }
    }
    this.offCtx.putImageData(imageData, 0, 0);
    const imageBase64 = this.offCanvas.toDataURL('image/png');

    this.samples.push({
      timestamp,
      image: imageBase64,
      language_id: languageId,
      language_text: INTENT_TEXTS[languageId] || 'unknown',
      actions: { ...carState.actions },
      speed: carState.normalizedSpeed,
      steering: carState.normalizedSteering,
    });

    return true;
  }

  // Get frame tensor [3, 64, 64] for inference
  // Pushes a new frame into the ring buffer and returns it
  captureStackedTensor() {
    this._pushFrame();

    const size = 3 * CAPTURE_H * CAPTURE_W;
    const stacked = new Float32Array(STACK_CHANNELS * CAPTURE_H * CAPTURE_W);

    // Stack: oldest frame first, newest last
    for (let f = 0; f < FRAME_STACK; f++) {
      // Ring buffer index: oldest to newest
      const bufIdx = (this.frameIdx - FRAME_STACK + f + FRAME_STACK * 100) % FRAME_STACK;
      const src = this.frameBuffer[bufIdx];
      stacked.set(src, f * size);
    }

    return stacked;
  }

  // Download dataset as JSON (stores individual frames; training script reconstructs stacks)
  downloadDataset() {
    if (this.samples.length === 0) return;

    const dataset = {
      metadata: {
        image_width: CAPTURE_W,
        image_height: CAPTURE_H,
        frame_stack: FRAME_STACK,
        num_intents: INTENT_LABELS.length,
        intent_labels: INTENT_LABELS,
        intent_texts: INTENT_TEXTS,
        num_samples: this.samples.length,
        capture_rate_ms: this.captureIntervalMs,
        created: new Date().toISOString(),
      },
      samples: this.samples,
    };

    const blob = new Blob([JSON.stringify(dataset)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `vla_dataset_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }
}
