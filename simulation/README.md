# Driving simulation (three.js)

Copied from https://github.com/dev-ai-kar/vla-driving-simulation, commit `74da9d7` (2026-03-27).
Only the browser simulator is here. The training data, model weights, and Python training/server scripts were left out.

## Run

From this folder:

```
python -m http.server 3000
```

Then open http://localhost:3000. The first load needs internet, because three.js 0.163.0 comes from the jsdelivr CDN.

**Platforms:** Windows, Linux and macOS. The simulator runs in any modern browser.

## Files

| File | What it does |
|---|---|
| `index.html`, `style.css` | Page and controls |
| `js/main.js` | Entry point: scene, game loop, UI wiring |
| `js/car.js` | Car movement and collisions |
| `js/environment.js` | City grid map |
| `js/forkEnvironment.js` | Fork-in-the-road map |
| `js/trackEnvironment.js` | Track map |
| `js/npc.js` | Other cars on the city map |
| `js/datacollector.js` | Records camera frames + key presses, downloads a dataset JSON |
| `js/inference.js` | Runs a VLA model (dropped `model.json`, or a Python server over WebSocket) |
| `about.html`, `architecture.html`, `vizuara-logo.png` | Linked info pages and logo |
