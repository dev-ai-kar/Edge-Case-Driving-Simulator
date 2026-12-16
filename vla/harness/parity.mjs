// Run the simulator's own in-browser model code (simulation/js/inference.js) on given inputs, in Node.
//   node parity.mjs model.json inputs.json  ->  prints [[p_forward, p_backward, p_left, p_right], ...]
// inputs.json: [{"tensor": [3*64*64 floats, CHW], "intent": 0}, ...]
// Used by tests/test_vla_export.py to check that a Keras model exported with vla/model.py:export_js gives the
// same outputs in the browser as in Keras.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
globalThis.window = { inferenceThresholds: { fwd: 0.5, leftMin: 0.4, rightMin: 0.35, turnDiff: 0.1 } };
// simulation/ has no package.json, so Node would read inference.js as CommonJS; import its source as a module
const src = fs.readFileSync(path.join(HERE, '..', '..', 'simulation', 'js', 'inference.js'), 'utf8');
const { VLAInference } = await import('data:text/javascript,' + encodeURIComponent(src));

const [modelPath, inputsPath] = process.argv.slice(2);
const inf = new VLAInference();
await inf.loadJSONModel({ name: 'model.json', text: async () => fs.readFileSync(modelPath, 'utf8') });
const inputs = JSON.parse(fs.readFileSync(inputsPath, 'utf8'));
const out = inputs.map(({ tensor, intent }) => inf.predict(Float32Array.from(tensor), intent).raw);
process.stdout.write(JSON.stringify(out));
