// Drive the headless harness (harness.html + harness.js) from Node through Playwright.
//
//   node run.mjs record  --map fork  --episodes 40 --noise 0.6 --seed 1  --out ../recordings/fork_dart.json
//   node run.mjs eval    --map fork  --model ../models/fork_full.json --trials 20 --seed 1000 --out ../results/closed_loop/fork_full.json
//   node run.mjs topdown --map fork  --out ../results/figures/fork_topdown.png
//   node run.mjs frames  --map fork  --poses poses.json --out frames.json
//
// Needs `npm install` in this folder once (Playwright) and internet for three.js from the jsdelivr CDN.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
  '.png': 'image/png', '.css': 'text/css' };

function args() {
  const a = { _: process.argv[2] };
  for (let i = 3; i < process.argv.length; i += 2) a[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
  return a;
}

// Minimal static file server rooted at the repo, so harness.js can import ../../simulation/js/*.js
function serve() {
  const server = http.createServer((req, res) => {
    const rel = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = path.join(REPO, rel);
    if (!file.startsWith(REPO) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404); res.end(); return;
    }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function openHarness() {
  const server = await serve();
  const browser = await chromium.launch({
    headless: true,
    args: ['--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-angle=swiftshader'],
  });
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error('page error:', e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/vla/harness/index.html`);
  await page.waitForFunction(() => window.harnessReady === true, null, { timeout: 60000 });
  return { page, close: async () => { await browser.close(); server.close(); } };
}

const writeJSON = (file, obj) => {
  fs.mkdirSync(path.dirname(path.resolve(file)), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(obj));
};

// Random camera aspect per episode (domain randomisation): main.js sets the first-person camera's aspect from the
// browser window, so the 64x64 frame is squeezed differently on every screen.
const aspectFor = (seed) => 1.6 + 0.6 * ((Math.sin(seed * 12.9898) * 43758.5453) % 1 + 1) % 1;

async function record(a) {
  const { page, close } = await openHarness();
  const episodes = +a.episodes || 10, seed = +a.seed || 1, map = a.map || 'fork';
  const samples = [], infos = [];
  const t0 = Date.now();
  // Episodes that end in a collision are skipped (the expert should never crash; with noise it sometimes does),
  // so the file always holds `episodes` clean runs.
  let skipped = 0;
  for (let e = 0, attempt = 0; e < episodes; attempt++) {
    const cfg = {
      map, seed: seed * 1000 + attempt, episode: `${a.tag || map}-${seed}-${e}`,
      instruction: map === 'fork' ? e % 2 : 0,                 // fork: alternate left / right
      noiseRate: +(a.noise ?? 0), recordEvery: +(a.every ?? 2),
      // fork runs normally start at the simulator's start; --random-start 1 drops the car anywhere along the route
      // (already moving at --start-speed m/s), so every stretch of road gets drift-and-recover examples
      randomStart: map === 'track' || a['random-start'] === '1', startSpeed: +(a['start-speed'] ?? 0),
      maxLateral: +(a.lateral ?? 1.5), maxHeading: +(a.heading ?? 0.15),
      aspect: a.aspect ? +a.aspect : aspectFor(seed * 1000 + attempt),
      maxSeconds: map === 'track' ? +(a.seconds ?? 45) : 30,
    };
    const { samples: s, info } = await page.evaluate((c) => window.harness.recordEpisode(c), cfg);
    if (info.collided) {
      skipped++;
      process.stdout.write(`  attempt ${attempt} collided (hit ${JSON.stringify(info.hit)}), skipped\n`);
      if (skipped > episodes) throw new Error('too many collisions; lower --noise');
      continue;
    }
    samples.push(...s);
    infos.push({ episode: cfg.episode, instruction: cfg.instruction, aspect: +cfg.aspect.toFixed(3), frames: s.length,
      ...info, trace: undefined });
    process.stdout.write(`episode ${e + 1}/${episodes}: ${s.length} frames, goal=${info.goal} collided=${info.collided} `
      + `branch=${info.branch} maxDev=${info.maxDev}\n`);
    e++;
  }
  writeJSON(a.out, {
    metadata: { image_width: 64, image_height: 64, frame_stack: 1, map, source: 'scripted expert (vla/harness)',
      noise_rate_per_s: +(a.noise ?? 0), record_every_steps: +(a.every ?? 2), num_samples: samples.length,
      intent_texts: map === 'fork' ? ['Always take left', 'Always take right'] : ['Drive'],
      skipped_collisions: skipped, episodes: infos, created: new Date().toISOString(), wall_seconds: (Date.now() - t0) / 1000 },
    samples,
  });
  console.log(`wrote ${samples.length} frames to ${a.out} in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  await close();
}

async function evaluate(a) {
  const { page, close } = await openHarness();
  const map = a.map || 'fork', trials = +a.trials || 20, seed = +a.seed || 1000;
  const name = path.basename(a.model, '.json');
  const info = await page.evaluate(([n, txt]) => window.harness.loadModel(n, txt), [name, fs.readFileSync(a.model, 'utf8')]);
  console.log('model', name, info);
  const instructions = map === 'fork' ? [0, 1] : [0];
  const runs = [];
  const t0 = Date.now();
  for (let t = 0; t < trials; t++) {
    for (const instruction of instructions) {
      // the same start pose (seed) is used for both instructions: the instruction-swap test
      const cfg = { map, model: name, instruction, seed: seed + t, maxLateral: +(a.lateral ?? 1.0),
        maxHeading: +(a.heading ?? 0.1), aspect: +(a.aspect ?? 1.9), randomStart: false,
        // the expert needs ~10 s for the fork and ~30 s per lap; a trial ends early once the car is lost
        maxSeconds: map === 'track' ? 60 : 20, lostDist: 12 };
      const r = await page.evaluate((c) => window.harness.evalEpisode(c), cfg);
      const wanted = map === 'fork' ? (instruction === 0 ? 'left' : 'right') : null;
      r.success = map === 'fork' ? r.goal && !r.collided && r.branch === wanted : r.goal && !r.collided;
      runs.push({ trial: t, instruction, seed: cfg.seed, ...r });
      process.stdout.write(`trial ${t} instr ${instruction}: success=${r.success} goal=${r.goal} `
        + `collided=${r.collided} lost=${r.lost} branch=${r.branch} lap=${r.lapFraction} maxDev=${r.maxDev}\n`);
    }
  }
  writeJSON(a.out, { model: name, map, trials, aspect: +(a.aspect ?? 1.9), runs, wall_seconds: (Date.now() - t0) / 1000 });
  console.log(`wrote ${runs.length} runs to ${a.out}`);
  await close();
}

async function topdown(a) {
  const { page, close } = await openHarness();
  const map = a.map || 'fork';
  const view = map === 'fork' ? { x0: -35, x1: 35, z0: -75, z1: 70, px: 700 } : { x0: -70, x1: 80, z0: -75, z1: 70, px: 900 };
  const r = await page.evaluate((c) => window.harness.topDown(c), { map, ...view });
  fs.mkdirSync(path.dirname(path.resolve(a.out)), { recursive: true });
  fs.writeFileSync(a.out, Buffer.from(r.png.split(',')[1], 'base64'));
  fs.writeFileSync(a.out.replace(/\.png$/, '.json'), JSON.stringify({ extent: r.extent, paths:
    await page.evaluate((m) => (m === 'fork' ? [0, 1] : [0]).map((i) => window.harness.pathFor(m, i)), map) }));
  console.log('wrote', a.out);
  await close();
}

async function frames(a) {
  const { page, close } = await openHarness();
  const poses = JSON.parse(fs.readFileSync(a.poses, 'utf8'));
  const out = [];
  for (const p of poses) out.push({ ...p, image: await page.evaluate((c) => window.harness.frameAt(c), p) });
  writeJSON(a.out, out);
  console.log(`wrote ${out.length} frames to ${a.out}`);
  await close();
}

const a = args();
const jobs = { record, eval: evaluate, topdown, frames };
if (!jobs[a._]) { console.error('usage: node run.mjs record|eval|topdown|frames --map fork|track ...'); process.exit(1); }
await jobs[a._](a);
