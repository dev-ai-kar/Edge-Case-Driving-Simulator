// Run: node --test sim_component/frontend/physics.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { simulate, createWorld, gap, SURFACE } from './physics.js';

const base = {
  obstacle: 'debris', obstacle_motion: 'static', distance_m: 30, ego_speed_mph: 40,
  surface: 'dry', night: false, left_lane: 'clear', right_lane: 'clear',
};
const run = (over, action) => simulate({ ...base, ...over }, action).outcome;

test('static debris 30 m ahead at 40 mph: maintain crashes at full speed', () => {
  const o = run({}, 'maintain');
  assert.equal(o.crashed, true);
  assert.equal(o.hit, 'debris');
  assert.equal(o.impact_speed_mph, 40);
});

test('dry full braking from 40 mph stops in ~20 m, short of debris at 30 m', () => {
  // v = 17.9 m/s, d = v^2 / (2*8) = 20 m; front bumper starts 2 m ahead of centre
  const o = run({}, 'brake');
  assert.equal(o.crashed, false);
  assert.equal(o.final_speed_mph, 0);
  assert.ok(o.min_gap_m > 5 && o.min_gap_m < 9, `gap ${o.min_gap_m}`);
});

test('same braking on ice cannot stop in time', () => {
  const o = run({ surface: 'icy' }, 'brake');
  assert.equal(o.crashed, true);
  assert.ok(o.impact_speed_mph > 0 && o.impact_speed_mph < 40);
});

test('slow_down brakes less than brake', () => {
  const b = run({ distance_m: 45 }, 'brake');
  const s = run({ distance_m: 45 }, 'slow_down');
  assert.equal(b.crashed, false);
  assert.equal(s.crashed, true); // 0.4 * 8 = 3.2 m/s^2 needs ~50 m
});

test('swerve into a clear lane avoids static debris', () => {
  for (const a of ['swerve_left', 'swerve_right']) assert.equal(run({}, a).crashed, false, a);
});

test('swerve into a curb leaves the road', () => {
  const o = run({ left_lane: 'curb' }, 'swerve_left');
  assert.equal(o.crashed, true);
  assert.equal(o.hit, 'road edge / curb');
});

test('swerve into parked cars hits them', () => {
  const o = run({ right_lane: 'parked_car' }, 'swerve_right');
  assert.equal(o.crashed, true);
  assert.equal(o.hit, 'parked car');
});

test('swerve into an oncoming car is a head-on crash', () => {
  const o = run({ left_lane: 'oncoming_car' }, 'swerve_left');
  assert.equal(o.crashed, true);
  assert.equal(o.hit, 'oncoming car');
});

test('swerve on ice is slower: lateral grip limits the turn', () => {
  const o = run({ surface: 'icy', distance_m: 15 }, 'swerve_left');
  assert.equal(o.crashed, true);
});

test('crossing deer: direction matters for which swerve is safe', () => {
  // wet, 40 mph, deer at 4 m/s from the right edge (x=-6.05) moving left.
  // 35 m: car arrives after ~1.9 s, deer is at x~1.5 -> entering the LEFT lane.
  const deer = { obstacle: 'deer', obstacle_motion: 'moving_left', distance_m: 35, ego_speed_mph: 40, surface: 'wet' };
  assert.equal(run(deer, 'swerve_left').hit, 'deer');
  assert.equal(run(deer, 'swerve_right').crashed, false);
  // 25 m: car arrives after ~1.3 s, deer is still in the middle lane.
  assert.equal(run({ ...deer, distance_m: 25 }, 'maintain').hit, 'deer');
});

test('child steps out from between parked cars: right next to the ego lane, so doing nothing hits them', () => {
  // the logged downtown run: 25 m, 30 mph, dry, parked cars on the right, child moving left
  const child = { obstacle: 'pedestrian', obstacle_motion: 'moving_left', distance_m: 25, ego_speed_mph: 30,
                  right_lane: 'parked_car' };
  const world = createWorld({ ...base, ...child }, 'maintain');
  assert.equal(world.hazard.x, -(1.75 + 0.25)); // ego lane edge + half the child's width
  assert.equal(run(child, 'maintain').hit, 'pedestrian');
  assert.equal(run(child, 'brake').crashed, false);
  assert.equal(run(child, 'swerve_right').hit, 'parked car');
});

test('parked cars leave a gap where the hazard steps out', () => {
  const world = createWorld({ ...base, right_lane: 'parked_car', obstacle: 'pedestrian',
                               obstacle_motion: 'moving_left' }, 'brake');
  const zs = world.others.map((o) => o.z - 30);
  assert.deepEqual(zs, [-10, -5, 5, 10]);
});

test('gap is 0 for overlapping boxes and positive otherwise', () => {
  const sq = (x) => [[x - 1, -1], [x + 1, -1], [x + 1, 1], [x - 1, 1]];
  assert.equal(gap(sq(0), sq(1.5)), 0);
  assert.ok(Math.abs(gap(sq(0), sq(3)) - 1) < 1e-9);
});

test('surface table matches the spec values', () => {
  assert.deepEqual(SURFACE.wet, { brake: 5.0, lat: 4.5 });
});
