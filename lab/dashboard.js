const D = JSON.parse(document.querySelector('#forecast-data').textContent),
  el = (x) => document.getElementById(x);
let sortLoss = false;
// Official forecasts and the two replay fleets use disjoint engine namespaces.
let mode = 'test',
  model = 'distRF',
  horizon = 10,
  selected = 56,
  method = 'rolling_count',
  query = '',
  metric = 'mean_brier';
const H = [2, 5, 10, 15, 20, 25, 30],
  fmt = (x, d = 1) => Number(x).toFixed(d),
  id = (x) => String(x).padStart(3, '0'),
  usd = (x) => '$' + x.toLocaleString('en-US'),
  pct = (p) => (p > 0 && p < 0.0005 ? '<0.1' : p > 0.9995 && p < 1 ? '>99.9' : fmt(p * 100)) + '%';
const labels = () => ({
  none: 'No intervention',
  fixed_count: 'Fixed · coverage',
  rolling_count: 'Rolling · coverage',
  fixed_cost: 'Fixed · cost',
  rolling_cost: 'Rolling · cost',
});
const choose = (key, options, val) =>
  '<select id="' +
  key +
  '">' +
  Object.entries(options)
    .map(
      ([k, text]) => '<option value="' + k + '" ' + (k == val ? 'selected' : '') + '>' + text + '</option>',
    )
    .join('') +
  '</select>';
const table = (labels, rows, style = '') =>
  '<div class="scroll"><table class="' +
  style +
  '"><thead><tr>' +
  labels.map((h) => '<th>' + h + '</th>').join('') +
  '</tr></thead><tbody>' +
  rows.join('') +
  '</tbody></table></div>';
const tr = (a, cls = '') =>
  '<tr class="' + cls + '">' + a.map((b) => '<td>' + b + '</td>').join('') + '</tr>';
function risk(m, h) {
  return mode === 'replay' ? m.risks['0'][h] : m[model + '_p' + h];
}
function rank(m) {
  return risk(m, horizon) * (mode === 'replay' && sortLoss ? m.loss : 1);
}
function sorted() {
  return (mode === 'replay' ? D.plans.machines : D.test)
    .filter((m) => id(m.id).includes(query))
    .sort((a, b) => rank(b) - rank(a) || a.id - b.id);
}
function paint(p) {
  const scale = [
      [237, 245, 248],
      [249, 228, 164],
      [255, 189, 96],
      [217, 112, 66],
      [140, 48, 41],
    ],
    i = Math.min(3, Math.floor(4 * p)),
    f = p * 4 - i;
  return (
    'background:rgb(' +
    scale[i].map((c, j) => Math.round(c + (scale[i + 1][j] - c) * f)).join(',') +
    ');color:' +
    (p > 0.81 ? 'white' : '#123045')
  );
}
function mapSection() {
  const rep = mode === 'replay';
  el('risk').innerHTML =
    '<div class="bar"><h2>How long can each engine wait?</h2>' +
    choose('source', { replay: 'Planning replay · 93', test: 'Official test · 100' }, mode) +
    '</div>' +
    '<p>' +
    (rep
      ? 'Each row is one of 93 running engines in a separate replay at cycle 150. A and B have separate crews and inventory.'
      : 'These are the same 100 test snapshots used in the inspection list. T-056 corresponds to WO-056. Choose a model to see how its forecast changes.') +
    '</p>' +
    '<p class="caption">Select a column to rank engines by deadline. Each cell gives the chance of failure by that many more operating cycles. ' +
    (rep
      ? 'The replay uses distributional forest estimates.'
      : 'No test engine failed within 2 or 5 cycles, so those early warnings remain unverified.') +
    '</p>' +
    '<div class="panel"><div class="tools bar"><div class="row"><b>Wait · cycles</b>' +
    (rep
      ? choose('sortBy', { p: 'Sort by risk', cost: 'Sort by expected loss' }, sortLoss ? 'cost' : 'p')
      : choose(
          'model',
          { distRF: 'Distributional RF', cnn: 'CNN (5)', scrambled: 'Shuffled CNN' },
          model,
        )) +
    '<input id="query" type="search" aria-label="Engine number" placeholder="Find ID" value="' +
    query +
    '"></div><div class="legend">0% <span class="ramp"></span> 100%</div></div>' +
    '<div class="grid"><div class="scroll" id="map"></div><aside id="detail"></aside></div><div class="foot" id="footnote"></div></div>';
  el('source').onchange = (e) => {
    mode = e.target.value;
    query = '';
    selected = mode === 'test' ? 56 : 23;
    mapSection();
  };
  el('source').setAttribute('aria-label', 'Choose a set of engines');
  el(rep ? 'sortBy' : 'model').setAttribute('aria-label', rep ? 'Sort by' : 'Change forecast model');
  if (rep)
    el('sortBy').onchange = (e) => {
      sortLoss = e.target.value === 'cost';
      selected = 0;
      fillMap();
    };
  if (!rep)
    el('model').onchange = (e) => {
      model = e.target.value;
      fillMap();
    };
  el('query').oninput = (e) => {
    query = e.target.value.replace(/\D/g, '').slice(-3);
    e.target.value = query;
    fillMap();
  };
  fillMap();
}
function fillMap(keep = false) {
  const list = sorted(),
    rep = mode === 'replay',
    box = el('map'),
    old = box.scrollTop;
  const m = list.find((m) => m.id === selected) || list[0];
  selected = m?.id || 0;
  box.innerHTML =
    '<table class="heat"><thead><tr><th>ID</th>' +
    H.map(
      (h) =>
        '<th class="' +
        (h === horizon ? 'focus' : '') +
        '"><button data-sort="' +
        h +
        '">' +
        h +
        (h === horizon ? ' ↓' : '') +
        '</button></th>',
    ).join('') +
    '</tr></thead><tbody>' +
    list
      .map(
        (m) =>
          '<tr data-machine="' +
          m.id +
          '" class="' +
          (m.id === selected ? 'selected' : '') +
          '"><td><button data-e="' +
          m.id +
          '">' +
          (rep ? m.group : 'T') +
          '-' +
          id(m.id) +
          '</button></td>' +
          H.map((h) => {
            const p = risk(m, h);
            const val = pct(p);
            return (
              '<td class="' +
              (h === horizon ? 'focus ' : '') +
              (m.id === selected && h === horizon ? 'selected' : '') +
              '"><button style="' +
              paint(p) +
              '" data-e="' +
              m.id +
              '" data-h="' +
              h +
              '" aria-label="Engine ' +
              id(m.id) +
              ', ' +
              val +
              ' within ' +
              h +
              ' cycles" title="' +
              id(m.id) +
              ' · ' +
              h +
              ' cycles · ' +
              fmt(100 * p, 3) +
              '%">' +
              val.slice(0, -1) +
              '<span class="pc">%</span></button></td>'
            );
          }).join('') +
          '</tr>',
      )
      .join('') +
    '</tbody></table>';
  box.querySelectorAll('[data-sort]').forEach(
    (b) =>
      (b.onclick = () => {
        horizon = +b.dataset.sort;
        selected = 0;
        fillMap();
        el('map')
          .querySelector('[data-sort="' + horizon + '"]')
          .focus({ preventScroll: true });
      }),
  );
  box.querySelectorAll('[data-e]').forEach(
    (b) =>
      (b.onclick = () => {
        selected = +b.dataset.e;
        if (b.dataset.h && +b.dataset.h !== horizon) {
          horizon = +b.dataset.h;
          fillMap();
        } else fillMap(true);
        if (innerWidth <= 1050) el('detail').scrollIntoView({ block: 'nearest' });
      }),
  );
  box.scrollTop = keep ? old : 0;
  const active = box.querySelector('tr.selected');
  if (active && !keep) {
    const gap = active.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (gap + active.offsetHeight > box.clientHeight) box.scrollTop = gap - box.clientHeight / 2;
  }
  el('footnote').textContent =
    list.length +
    (list.length === 1 ? ' engine' : ' engines') +
    ' · All cells in %. ' +
    (rep
      ? sortLoss
        ? 'Order by probability × assumed loss. Colors still show probabilities. Scheduling also considers costs and constraints.'
        : 'Forest estimates at cycle 150. A and B are scheduled separately.'
      : 'T denotes an official test snapshot. The separate scheduling replay uses A and B identifiers.');
  if (!m) {
    box.insertAdjacentHTML('beforeend', '<p class="pad">Clear the search to see all engines.</p>');
    el('detail').innerHTML = '';
    return;
  }
  show(m);
}
function show(m) {
  const rep = mode === 'replay',
    p = risk(m, horizon),
    idx = H.indexOf(horizon),
    prev = H[idx - 1] || 0,
    delta = p - (prev ? risk(m, prev) : 0);
  const x = (h) => 35 + h * 9.75,
    y = (p) => 140 - 120 * p;
  let chart = '<svg viewBox="0 0 350 168" role="img" aria-label="Cumulative probability curve">';
  for (const h of [0, 0.5, 1])
    chart +=
      '<path stroke="#c6d6df" d="M35 ' +
      y(h) +
      'H329"/><text font-size="11" text-anchor="end" x="31" y="' +
      (y(h) + 4) +
      '" fill="#476578">' +
      h * 100 +
      '%</text>';
  const points = H.map((h) => x(h) + ' ' + y(risk(m, h))).join(' L');
  chart +=
    '<path fill="#006960" fill-opacity=".09" d="M35 140 L' +
    points +
    ' V140 Z"/><path fill="none" stroke="#006960" stroke-width="2.5" d="M35 140 L' +
    points +
    '"/><path d="M' +
    x(horizon) +
    ' 14 V140" stroke="#8c3029" stroke-dasharray="4 3"/>';
  for (const h of H)
    chart +=
      '<circle cx="' +
      x(h) +
      '" cy="' +
      y(risk(m, h)) +
      '" r="' +
      (h === horizon ? 5 : 3.2) +
      '" fill="' +
      (h === horizon ? '#8c3029' : '#006960') +
      '"/><text font-size="12" x="' +
      x(h) +
      '" text-anchor="middle" y="159" fill="#123045">' +
      h +
      '</text>';
  chart += '</svg>';
  const action = (off) => (off === null ? 'Unscheduled' : 'Cycle ' + (150 + off));
  const actual = rep ? m.remaining : m.actual;
  const timeline = rep
    ? '<details class="more"><summary>See updated 10-cycle risk</summary><p class="caption">Original trajectory only. Treated and failed engines leave the active plan.</p>' +
      table(
        ['Now', 'Through', 'Risk'],
        Object.entries(m.risks).map(([t, c]) => tr([150 + Number(t), 160 + Number(t), pct(c['10'])])),
      ) +
      '</details>'
    : '';
  const details = rep
    ? '<p>Job requires ' +
      m.hours +
      ' h and part ' +
      m.part +
      '<br>Assumed loss ' +
      usd(m.loss) +
      '<br>Expected loss during wait ' +
      usd(Math.round(p * m.loss)) +
      '</p><div class="dash"><b>Rolling · coverage</b> ' +
      action(m.actions.rolling_count) +
      '<br><b>Rolling · cost</b> ' +
      action(m.actions.rolling_cost) +
      '</div>'
    : '<p>Mean estimate ' +
      fmt(m[model + '_mean']) +
      ' cycles. Central 80% interval ' +
      m[model + '_lower'] +
      '–' +
      m[model + '_upper'] +
      '</p>';
  el('detail').innerHTML =
    '<div><div class="bar"><h2>' +
    (rep ? m.group : 'T') +
    '-' +
    id(m.id) +
    '</h2><span class="tag">At cycle ' +
    (rep ? 150 : m.cycle) +
    '</span></div><p>Failure within ' +
    horizon +
    ' cycles</p><div class="num">' +
    pct(p) +
    '</div>' +
    chart +
    '</div><div><div class="note">The chance of failure during cycles ' +
    (prev + 1) +
    '–' +
    horizon +
    ' is ' +
    pct(delta) +
    '. This is the increase in cumulative risk over that interval.</div>' +
    details +
    timeline +
    '<details class="more"><summary>Reveal the outcome</summary><p>The original run had ' +
    actual +
    ' cycles left. This is used for retrospective evaluation.</p></details></div>';
}
function jump(machine) {
  query = '';
  mode = 'replay';
  sortLoss = false;
  selected = machine;
  horizon = 10;
  mapSection();
  el('detail').querySelector('details').open = true;
  el(innerWidth > 1050 ? 'risk' : 'detail').scrollIntoView({ block: 'start' });
}
function board() {
  const primary = D.plans.summary.filter((x) => x.model === 'distRF' && x.age === 150 && x.seed === 101);
  const name = labels(),
    max = primary[0].total;
  const work = D.plans.boards[method],
    counts = primary.find((r) => r.policy === method);
  const rows = primary.map((r) =>
    tr(
      [
        '<button data-pol="' +
          r.policy +
          '" aria-pressed="' +
          (method === r.policy) +
          '">' +
          name[r.policy] +
          '</button>',
        r.jobs,
        r.hours,
        r.caught + '/22',
        r.missed,
        usd(r.preventive),
        usd(r.loss),
        usd(r.total) +
          '<div class="cost"><i style="width:' +
          (100 * r.preventive) / max +
          '%"></i><em style="width:' +
          (100 * r.loss) / max +
          '%"></em></div>',
      ],
      method === r.policy ? 'sel' : '',
    ),
  );
  el('planning').innerHTML =
    '<h2>When should we revise the schedule?</h2><p>The 100 test snapshots end too early to replay later decisions. Here we follow a different set of complete histories. Of 93 engines running at cycle 150, 22 would fail by cycle 180 without service.</p><p>Two teams share a total budget of 56 hours with separate stock limits. Fixed plans assign every job at cycle 150. Rolling plans use new readings every 10 cycles. Choose a plan to see who gets serviced.</p>' +
    '<div class="panel pad"><p class="caption">Coverage favors the most urgent cases that can be serviced in time. Cost weighs the assumed failure penalty against labor and service fees. All amounts are simulated.</p>' +
    table(
      ['Policy', 'Jobs', 'Hours', 'In time', 'Missed', 'Prevention', 'Failure loss', 'Simulated cost'],
      rows,
      'policy',
    ) +
    '<div class="note">Replanning for coverage reached 12 urgent engines instead of 9. Replanning for cost reached 7 and reduced simulated cost by $380,200 compared with replanning for coverage. Both rolling plans completed 15 jobs.</div>' +
    '<div class="bar"><h3>' +
    name[method] +
    '</h3><span class="caption">' +
    counts.jobs +
    ' jobs · ' +
    counts.hours +
    ' / 56 h</span></div><div class="time">' +
    [0, 1, 2]
      .map((i) => {
        const list = ['A', 'B'].map((g) => [g, work.rounds[g][i].jobs]);
        const hr = list
          .flatMap((q) => q[1])
          .reduce((n, v) => n + D.plans.machines.find((m) => m.id === v).hours, 0);
        return (
          '<div><strong>Cycle ' +
          (150 + 10 * i) +
          '</strong> ' +
          hr +
          ' / ' +
          [18, 18, 20][i] +
          ' h' +
          list
            .map(
              ([g, j]) =>
                '<div><span class="tag">Fleet ' +
                g +
                '</span>' +
                (j
                  .map((n) => '<button data-machine-id="' + n + '">' + g + '-' + id(n) + '</button>')
                  .join('') || '—') +
                '</div>',
            )
            .join('') +
          '</div>'
        );
      })
      .join('') +
    '</div>' +
    '<div class="story"><b>Why one job moved forward</b><p>At cycle 150, the rolling coverage plan scheduled B-023 for cycle 170. Its forecast risk by that deadline was 62.6%. At cycle 160 the risk for the same deadline rose to 74.7%. The planner moved service to 160. The simulated engine would have failed at 168.</p><button data-machine-id="23">Inspect B-023 →</button></div>' +
    '<details class="more"><summary>Cost assumptions, sensitivity and limits</summary><p>Each job costs $2,000 plus $200 per technician-hour. Synthetic failures cost $20k, $60k or $180k. An intervention is assumed immediately effective for the rest of the horizon. Each fleet has 9, 9 and 10 hours, at most four jobs per round and its own stock. Fixed plans lose slots when engines fail early. Rolling plans can reassign at no extra charge.</p><p>With 20 other loss assignments, the rolling cost plan was cheaper than the rolling coverage plan 19 times. The median reduction was $232,600. One case cost $37,600 more. These reuse the same machines. With CNN forecasts, both coverage policies reached 10 urgent engines and replanning cost $42,200 more.</p><div id="stress"></div></details></div>';
  el('planning')
    .querySelectorAll('[data-pol]')
    .forEach(
      (b) =>
        (b.onclick = () => {
          method = b.dataset.pol;
          board();
        }),
    );
  el('planning')
    .querySelectorAll('[data-machine-id]')
    .forEach((b) => (b.onclick = () => jump(+b.dataset.machineId)));
  const actions = ['fixed_count', 'rolling_count', 'fixed_cost', 'rolling_cost'];
  el('stress').innerHTML = table(
    ['Start / model', ...actions.map((a) => name[a])],
    ['distRF', 'cnn'].flatMap((md) =>
      [120, 150, 180].map((a) => {
        const group = D.plans.summary.filter((r) => r.age === a && r.seed === 101 && r.model === md);
        return tr([
          a + ' · ' + (md === 'cnn' ? 'CNN' : 'RF'),
          ...actions.map((pol) => {
            const r = group.find((s) => s.policy === pol);
            return r.caught + '/' + r.due + ' · ' + usd(r.total);
          }),
        ]);
      }),
    ),
  );
}
let cut = 100;
function example() {
  const start = cut - 11,
    left = 209 - cut,
    i = (cut - 15) / 5 + 1;
  el('age').value = cut;
  el('age').setAttribute('aria-valuetext', 'Cycle ' + cut);
  el('prevWin').disabled = cut === 15;
  el('nextWin').disabled = cut === 205;
  el('history').style.width = ((start - 1) / 209) * 100 + '%';
  el('windowInfo').innerHTML =
    '<div class="bar"><b>' +
    'Example ' +
    i +
    ' / 39</b><span>' +
    'Input cycles ' +
    start +
    '–' +
    cut +
    '</span></div><p class="mono">' +
    'Training label' +
    ' &nbsp; 209 − ' +
    cut +
    ' = <strong>' +
    left +
    ' cycles remaining' +
    '</strong></p>';
}
function validation() {
  const opts = {
    mean_brier: 'Six-horizon Brier',
    brier30: '30-cycle Brier',
    mae: 'Life MAE',
    coverage: '80% coverage',
    width: 'Interval width',
  };
  const desc = {
    mean_brier:
      'Mean Brier score at 5, 10, 15, 20, 25 and 30 cycles. Lower is better. Earlier classifiers only predicted at 30.',
    brier30:
      'Mean squared difference between the 30-cycle probability and the binary outcome. Lower is better.',
    mae: 'Average absolute error in remaining cycles. Lower is better.',
    coverage:
      'Fraction of lifetimes covered by the central interval. Compare with 80% and also inspect interval width.',
    width:
      'Number of possible whole cycles in the interval, inclusive. Wide intervals make high coverage easier.',
  };
  const modelnames = {
    age: 'Age only',
    RF: 'Original RF',
    HGB: 'Original HGB',
    XGB: 'XGBoost',
    distRF: 'Distributional RF',
    CNN3: 'CNN · 3',
    CNN5: 'CNN · 5',
    scrambled: 'Shuffled CNN',
  };
  const get = (key, m) => {
    const v = D.scores[key].models[key === 'official' && m === 'CNN5' ? 'cnn' : m];
    if (!v) return '—';
    const n = metric === 'brier30' ? v.brier['30'] : v[metric];
    return n == null
      ? '—'
      : metric === 'coverage'
        ? pct(n)
        : fmt(n, ['width', 'mae'].includes(metric) ? 2 : 4);
  };
  const body = Object.entries(modelnames)
    .map(([m, n]) => tr([n, ...['training', 'validation', 'test80', 'official'].map((k) => get(k, m))]))
    .filter((row) => !row.includes('<td>—</td><td>—</td><td>—</td><td>—</td>'));
  el('matrices').innerHTML =
    '<div class="bar"><h2>How well did the models predict?</h2>' +
    choose('metric', opts, metric) +
    '</div>' +
    '<p>The first 100 complete runs were split by engine into 80 for fitting and 20 for validation. Each of the other 100 official test engines was scored only at its last observation.</p>' +
    '<div class="panel pad"><p>' +
    desc[metric] +
    '</p>' +
    table(['Model', 'Train 80', 'Validate 20', 'Test · fit on 80', 'Test · refit on 100'], body) +
    '<p class="caption">Columns 1–3 use the same fit. The final column refits after selection. Train and validation average within each engine, then across engines, sampling every 10 cycles from cycle 100. Official final snapshots have a different case mix. The public test outcomes had been seen in previous experiments.</p>' +
    '<div class="note">The six-horizon validation score selected width 5 over 3. On the final test, CNN scored 0.0347 with the time order intact and 0.0367 after shuffling. The distributional forest scored 0.0313 on this split.</div>' +
    '<div class="learn"><div class="bar"><h3>How one engine creates 39 training examples</h3><div class="group"><button id="prevWin">−5</button><button id="nextWin">+5</button></div></div><p>Move the slider for engine 016. At each cutoff, the model gets the latest 12 cycles in teal and the engine age. The amber readings can enter later examples. This engine failed at cycle 209.</p>' +
    '<div class="life" aria-hidden="true"><div id="history"></div><i style="width:5.74163%"></i><em></em></div><div class="bar caption" style="display:grid;grid-template-columns:auto auto"><span>Cycle 1</span><span>Failure at 209</span></div><input type="range" min="15" max="205" step="5" id="age" aria-label="Training cutoff in cycles"><div aria-live="polite" id="windowInfo"></div>' +
    '<p class="caption">From cycle 15 to 205, each five-cycle step creates another example. The failure time supplies the training label. The 80 engines yield 3,031 overlapping examples. After model selection the 20 validation engines join the refit, giving 3,863 examples from 100 engines. Overlap means these examples are correlated.</p></div>' +
    '<details class="more"><summary>Check four predictions on validation engine 070</summary><p>Engine 070 was left out of the 80-engine fit. Every ten cycles the same forest predicts again with new readings and fixed parameters. The simulated failure occurred at cycle 137.</p>' +
    table(
      ['Cutoff', 'Input cycles', 'Predicted life', 'Actual life', 'Risk within 30'],
      D.validationExample.map((x) =>
        tr([x.cycle, x.cycle - 11 + '–' + x.cycle, fmt(x.distRF_mean), x.actual, pct(x.distRF_p30)]),
      ),
    ) +
    '<p class="caption">At cycle 110, the model gave only a 20.4% chance of failure within 30 cycles. This engine had just 27 left. The training and validation score tables use 854 and 252 checkpoints. Each engine has its own cycle clock.</p></details>' +
    '<details class="more"><summary>Errors and events at each deadline</summary>' +
    table(
      ['Cycles', 'Events / 100', 'RF', 'CNN', 'Shuffled CNN'],
      H.map((h) =>
        tr([
          h,
          D.test.filter((m) => m.actual <= h).length,
          ...['distRF', 'cnn', 'scrambled'].map((k) => fmt(D.scores.official.models[k].brier[h], 5)),
        ]),
      ),
    ) +
    '<p>There were no events by 2 or 5 cycles, so very short-term detection is unproven. The separate replay uses two groups of 50 engines to predict each other. Scores give engines equal weight.</p>' +
    table(
      ['Group replay', 'Mean Brier', 'MAE', '30-cycle Brier'],
      ['distRF', 'cnn', 'scrambled'].map((k) => {
        const v = D.scores.oof.models[k];
        return tr([k, fmt(v.mean_brier, 4), fmt(v.mae, 2), fmt(v.brier['30'], 4)]);
      }),
    ) +
    '</details>' +
    '<details class="more"><summary>How does a 1-D CNN turn readings into probabilities?</summary><p>' +
    'For official test engine T-056, standardize 15 signals from the latest 12 cycles. Each of the 24 first-layer filters sees all 15 channels and slides across five cycles at a time in one-cycle steps. The next layer sees three positions, covering seven original cycles.</p><p>' +
    'The largest first-layer activation here was filter 15 at cycles 131–135. Sensor S8 made the largest absolute contribution. Multiply its standardized readings by the learned weights.</p>' +
    table(
      ['Cycle', 131, 132, 133, 134, 135],
      [
        tr(['S8', ...D.trace.raw.map((x) => fmt(x, 2))]),
        tr(['Standardized', ...D.trace.x.map((x) => fmt(x, 3))]),
        tr(['Weights', ...D.trace.weights.map((x) => fmt(x, 3))]),
      ],
    ) +
    '<div class="note mono">S8 ' +
    fmt(D.trace.channel, 4) +
    ' + other channels ' +
    fmt(D.trace.rest, 4) +
    ' − ' +
    fmt(-D.trace.bias, 4) +
    ' ≈ ' +
    fmt(D.trace.total, 4) +
    '</div><p>' +
    '6.2043 measures one local response. ReLU, the next convolution, time averaging and age input follow. The model assigns probabilities to 81 disjoint remaining-life bins. Summing through a deadline gives cumulative risk. The shuffled control retrains and predicts after permuting time within each window, keeping all sensors together.</p></details>' +
    '<details class="more"><summary>Where does the forest distribution come from?</summary><p>Each tree routes the engine to a leaf. Count the training lifetimes in that leaf by bin and average the 160 normalized distributions. Bins are 1–2, 3–5 and then five cycles at a time through 400. Mean life uses the bin midpoints.</p></details></div>';
  el('age').oninput = (e) => {
    cut = +e.target.value;
    example();
  };
  el('prevWin').onclick = () => {
    cut = Math.max(15, cut - 5);
    example();
  };
  el('nextWin').onclick = () => {
    cut = Math.min(205, cut + 5);
    example();
  };
  example();
  el('metric').setAttribute('aria-label', 'Validation metric');
  el('metric').onchange = (e) => {
    metric = e.target.value;
    validation();
  };
}

function exploreTest(unit, deadline) {
  mode = 'test';
  model = 'distRF';
  selected = unit;
  horizon = deadline;
  query = '';
  sortLoss = false;
  mapSection();
  el(innerWidth > 1050 ? 'risk' : 'detail').scrollIntoView({ block: 'start' });
}

function walkthroughCurve() {
  const unit = Number(data.walkthrough.engine.split('-')[1]);
  const entry = D.test.find((t) => t.unit === unit);
  el('wait-text').textContent =
    'The distributional random forest puts failure risk at ' +
    pct(entry.distRF_p10) +
    ' within 10 cycles and ' +
    pct(entry.distRF_p30) +
    ' within 30. This is a different model from step 2.';
  for (const h of H) {
    const p = entry['distRF_p' + h];
    const b = document.createElement('button');
    b.type = 'button';
    b.innerHTML = '<span>+' + h + '</span><b style="' + paint(p) + '">' + pct(p) + '</b>';
    b.setAttribute('aria-label', 'Engine 056, ' + pct(p) + ' within ' + h + ' cycles. Inspect forecast');
    b.onclick = () => exploreTest(unit, h);
    el('signal-strip').append(b);
  }
}
walkthroughCurve();
mapSection();
board();
validation();
