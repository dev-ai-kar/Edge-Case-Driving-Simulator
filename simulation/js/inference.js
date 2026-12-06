// VLA Inference Engine (v1)
// Single 64x64 frame, 3-layer CNN + embedding + MLP
// Supports both v1 and v2 model formats for backward compatibility

const CAPTURE_W = 64;
const CAPTURE_H = 64;
const FRAME_STACK = 1;
const IN_CHANNELS = FRAME_STACK * 3; // 3
const ACTION_NAMES = ['forward', 'backward', 'left', 'right'];

export class VLAInference {
  constructor() {
    this.model = null;
    this.backend = null; // 'json' (browser) or 'server' (websocket)
    this.running = false;
    this.lastPrediction = null;

    // Server backend state
    this.ws = null;
    this.serverUrl = null;
    this._pendingResolve = null;
  }

  get isLoaded() {
    return this.model !== null || this.backend === 'server';
  }

  // Load JSON model for in-browser inference
  async loadJSONModel(file) {
    const text = await file.text();
    const data = JSON.parse(text);
    if (data.format !== 'simple_vla_v2' && data.format !== 'simple_vla_js') {
      throw new Error('Invalid model format.');
    }
    this.model = new SimpleVLAModel(data.weights, data);
    this.backend = 'json';
    return { type: 'json (browser)', params: data.num_params || 'unknown' };
  }

  // Connect to Python inference server via WebSocket
  async connectServer(url) {
    // Ensure URL has protocol
    if (!url.startsWith('http') && !url.startsWith('ws')) {
      url = 'http://' + url;
    }
    const wsUrl = url.replace(/^http/, 'ws').replace(/\/$/, '') + '/ws';
    console.log('Connecting to WebSocket:', wsUrl);
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        console.log('WebSocket connected');
        this.ws = ws;
        this.backend = 'server';
        this.serverUrl = url;
        this.model = null; // clear local model
        ws.onmessage = (event) => {
          const data = JSON.parse(event.data);
          if (this._pendingResolve) {
            this._pendingResolve(data);
            this._pendingResolve = null;
          }
        };
        resolve({ type: 'server', url });
      };
      ws.onerror = () => reject(new Error('Cannot connect to server'));
      ws.onclose = () => {
        if (this.backend === 'server') {
          this.backend = null;
          this.ws = null;
        }
      };
    });
  }

  async loadModel(fileOrUrl) {
    // If it's a string, treat as server URL
    if (typeof fileOrUrl === 'string') {
      return this.connectServer(fileOrUrl);
    }
    const name = fileOrUrl.name.toLowerCase();
    if (name.endsWith('.json')) {
      return this.loadJSONModel(fileOrUrl);
    }
    throw new Error('Unsupported format. Use .json or enter a server URL');
  }

  // Predict actions. For server backend, sends frame as base64 via WebSocket.
  // imageData: Float32Array (stacked tensor) for json, or base64 string for server
  // Returns prediction object or null
  predict(imageTensor, languageId, imageBase64) {
    if (this.backend === 'json' && this.model) {
      return this._predictLocal(imageTensor, languageId);
    }
    if (this.backend === 'server' && this.ws && this.ws.readyState === 1) {
      return this._predictServer(imageBase64, languageId);
    }
    return null;
  }

  _predictLocal(imageTensor, languageId) {
    const output = this.model.forward(imageTensor, languageId);
    const probs = output.map((x) => 1 / (1 + Math.exp(-x)));
    const confidences = {};
    for (let i = 0; i < ACTION_NAMES.length; i++) {
      confidences[ACTION_NAMES[i]] = probs[i];
    }

    // Read thresholds from UI sliders (or use defaults)
    const t = window.inferenceThresholds || { fwd: 0.50, leftMin: 0.40, rightMin: 0.35, turnDiff: 0.10 };

    const actions = {
      forward: probs[0] > t.fwd,
      backward: probs[1] > 0.5,
      left: false,
      right: false,
    };

    // Left/right: require minimum absolute confidence AND relative difference.
    const leftProb = probs[2];
    const rightProb = probs[3];
    if (leftProb > t.leftMin && leftProb > rightProb + t.turnDiff) {
      actions.left = true;
    } else if (rightProb > t.rightMin && rightProb > leftProb + t.turnDiff) {
      actions.right = true;
    }

    this.lastPrediction = { actions, confidences, raw: probs };
    return this.lastPrediction;
  }

  _predictServer(imageBase64, languageId) {
    if (!imageBase64 || this._pendingResolve) return this.lastPrediction;
    // Send frame to server (fire and forget, use last result until response)
    this.ws.send(JSON.stringify({ image: imageBase64, language_id: languageId }));
    this._pendingResolve = (data) => {
      this.lastPrediction = data;
    };
    return this.lastPrediction;
  }
}

// Pure JS neural network matching the v2 architecture from train.py
class SimpleVLAModel {
  constructor(weights, meta) {
    this.w = weights;
    // Detect model version from weights
    this.isV2 = meta.format === 'simple_vla_v2';
    // Language embedding dimension (default 32 for v1)
    this.numIntents = meta.num_intents || 2;
    this.langDim = meta.lang_dim || (weights.lang_embedding.length / this.numIntents);
  }

  forward(imageTensor, languageId) {
    if (this.isV2) {
      return this._forwardV2(imageTensor, languageId);
    }
    return this._forwardV1(imageTensor, languageId);
  }

  // V2: 4 conv layers, 128x128 input, 9 channels (3-frame stack)
  _forwardV2(imageTensor, languageId) {
    const H = CAPTURE_H, W = CAPTURE_W;

    // Conv1: 9 -> 32, stride 2 -> 64x64
    let x = this._conv(imageTensor, 9, H, W, this.w.conv1_weight, this.w.conv1_bias, 32, 2);
    x = this._relu(x);

    // Conv2: 32 -> 64, stride 2 -> 32x32
    x = this._conv(x, 32, H/2, W/2, this.w.conv2_weight, this.w.conv2_bias, 64, 2);
    x = this._relu(x);

    // Conv3: 64 -> 128, stride 2 -> 16x16
    x = this._conv(x, 64, H/4, W/4, this.w.conv3_weight, this.w.conv3_bias, 128, 2);
    x = this._relu(x);

    // Conv4: 128 -> 128, stride 2 -> 8x8
    x = this._conv(x, 128, H/8, W/8, this.w.conv4_weight, this.w.conv4_bias, 128, 2);
    x = this._relu(x);

    // Global average pool -> 128-dim
    const visionFeat = this._globalAvgPool(x, 128, H/16, W/16);

    // Language embedding -> 64-dim
    const langFeat = this._embedding(languageId, this.w.lang_embedding, 64);

    // Concat: 128 + 64 = 192
    const combined = new Float32Array(192);
    combined.set(visionFeat, 0);
    combined.set(langFeat, 128);

    // FC1: 192 -> 128
    let fc = this._linear(combined, this.w.fc1_weight, this.w.fc1_bias, 192, 128);
    fc = this._relu(fc);

    // FC2: 128 -> 4
    return Array.from(this._linear(fc, this.w.fc2_weight, this.w.fc2_bias, 128, 4));
  }

  // V1: 3 conv layers, 64x64 input, 3 channels
  _forwardV1(imageTensor, languageId) {
    let x = this._conv(imageTensor, 3, 64, 64, this.w.conv1_weight, this.w.conv1_bias, 16, 2);
    x = this._relu(x);
    x = this._conv(x, 16, 32, 32, this.w.conv2_weight, this.w.conv2_bias, 32, 2);
    x = this._relu(x);
    x = this._conv(x, 32, 16, 16, this.w.conv3_weight, this.w.conv3_bias, 64, 2);
    x = this._relu(x);
    const visionFeat = this._globalAvgPool(x, 64, 8, 8);
    const langDim = this.langDim;
    const langFeat = this._embedding(languageId, this.w.lang_embedding, langDim);
    const combined = new Float32Array(64 + langDim);
    combined.set(visionFeat, 0);
    combined.set(langFeat, 64);
    let fc = this._linear(combined, this.w.fc1_weight, this.w.fc1_bias, 64 + langDim, 64);
    fc = this._relu(fc);
    return Array.from(this._linear(fc, this.w.fc2_weight, this.w.fc2_bias, 64, 4));
  }

  _conv(input, inC, inH, inW, weight, bias, outC, stride) {
    const outH = Math.floor(inH / stride);
    const outW = Math.floor(inW / stride);
    const output = new Float32Array(outC * outH * outW);

    for (let oc = 0; oc < outC; oc++) {
      for (let oh = 0; oh < outH; oh++) {
        for (let ow = 0; ow < outW; ow++) {
          let sum = bias[oc];
          for (let ic = 0; ic < inC; ic++) {
            for (let kh = 0; kh < 3; kh++) {
              const ih = oh * stride + kh - 1;
              if (ih < 0 || ih >= inH) continue;
              for (let kw = 0; kw < 3; kw++) {
                const iw = ow * stride + kw - 1;
                if (iw < 0 || iw >= inW) continue;
                sum += input[ic * inH * inW + ih * inW + iw]
                     * weight[oc * inC * 9 + ic * 9 + kh * 3 + kw];
              }
            }
          }
          output[oc * outH * outW + oh * outW + ow] = sum;
        }
      }
    }
    return output;
  }

  _globalAvgPool(input, channels, h, w) {
    const output = new Float32Array(channels);
    const size = h * w;
    for (let c = 0; c < channels; c++) {
      let sum = 0;
      for (let i = 0; i < size; i++) sum += input[c * size + i];
      output[c] = sum / size;
    }
    return output;
  }

  _embedding(index, weights, dim) {
    return new Float32Array(weights.slice(index * dim, index * dim + dim));
  }

  _linear(input, weight, bias, inDim, outDim) {
    const output = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let sum = bias[o];
      for (let i = 0; i < inDim; i++) sum += input[i] * weight[o * inDim + i];
      output[o] = sum;
    }
    return output;
  }

  _relu(arr) {
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = Math.max(0, arr[i]);
    return out;
  }
}
