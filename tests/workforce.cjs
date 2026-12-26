// Run with node tests/workforce.cjs. No third-party dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('src/fleet/compare/workforce.js', 'utf8');
const { defaults, laborImpact } = vm.runInNewContext(source + '\n({defaults, laborImpact})');

const row = {
  fixed: 90, condition: 98, chains: 99, requests: 2,
  fixed_activity: {planned: 2, repair: 8, inspections: 0},
  condition_activity: {planned: 2, repair: 0, inspections: 4},
  chains_activity: {planned: 1, repair: 0, inspections: 4}
};
const scenario = {...defaults, check: 15, review: 60, redeploy: 25, rate: 10};
const fixed = laborImpact(row, scenario, 'fixed', 8760);
assert.equal(fixed.fixedLabor, 18);
assert.equal(fixed.conditionLabor, 3);
assert.equal(fixed.chainsLabor, 4);
assert.equal(fixed.saved, 14);
assert.equal(fixed.reused, 3.5);
assert.equal(fixed.unassigned, 10.5 / 2080);
assert.equal(fixed.fte, 14 / 2080);
assert.equal(fixed.value, 140);
const condition = laborImpact(row, scenario, 'condition', 4380);
assert.equal(condition.added, 1);
assert.equal(condition.fte, -1 / 1040);
assert.equal(condition.unassigned, 0);
assert.equal(condition.value, -10);
assert.equal(laborImpact(row, {...scenario, operator:60}, 'fixed',8760).saved,5);
assert.equal(laborImpact(row, {...scenario, repair:0.25}, 'fixed',8760).saved,0);
assert.equal(laborImpact(row, defaults, 'fixed',8760).unassigned,0);

// Verify both saved views against the same paired trial and README totals.
function panel(mode) {
  const html = fs.readFileSync('reports/' + mode + '-720.html', 'utf8');
  const data = JSON.parse(html.split('const data=')[1].split(';const outlines=')[0]);
  assert.equal(data.workforce, mode === 'workforce');
  assert.equal(data.scenario.version, 2);
  assert.equal(data.seed, '42');
  assert.equal(data.hours, 720);
  return data.countries.flatMap(country => country.rows);
}
const rows = panel('world');
assert.deepEqual(rows, panel('workforce'));
for (const [policy, online, labor] of [
  ['fixed', 4313655, 376030],
  ['condition', 4458291, 70882.75],
  ['chains', 4454431, 79669],
]) {
  let hours = 0, staff = 0;
  for (const cell of rows) {
    const events = cell[policy + '_activity'];
    const assets = Object.values(cell.controls).reduce((a, b) => a + b, 0);
    assert.equal(cell[policy] + events.planned + events.repair, 720 * assets);
    hours += cell[policy];
    staff += laborImpact(cell, defaults, 'fixed', 720)[policy + 'Labor'];
  }
  assert.equal(hours, online);
  assert.ok(Math.abs(staff - labor) < 1e-6);
}
