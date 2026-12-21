/** Renders fleet.html from the generated demo data in fleet_data.js. */

const TYPE_COLORS = {
    microsleep: '#b91c1c',
    long_closure: '#ef4444',
    nod: '#f59e0b',
    yawn: '#00d4ff',
    distracted: '#a855f7',
};
const TYPE_LABELS = {
    microsleep: 'Microsleep',
    long_closure: 'Eyes closed > 0.5 s',
    nod: 'Head nod',
    yawn: 'Yawn',
    distracted: 'Distraction',
};

function viewTime(value) {
    if (value === 'now') return Date.now();
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return d.getTime() + Number(value) * 3600000;
}

function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function renderNeedsBreak(list) {
    const box = document.getElementById('needsBreak');
    if (list.length === 0) {
        box.replaceChildren(el('div', 'Nobody on shift needs a break right now.'));
        return;
    }
    box.replaceChildren(...list.map(d => {
        const card = el('div');
        card.append(el('strong', d.id), el('span', d.reasons.join(', ')));
        return card;
    }));
}

function renderRanking(ranking) {
    document.getElementById('ranking').replaceChildren(...ranking.map(r => {
        const tr = el('tr');
        for (const v of [r.id, r.shiftType, r.hours.toFixed(0), r.events, r.microsleeps, r.score.toFixed(2)]) {
            tr.append(el('td', String(v)));
        }
        const disputes = el('td', `${r.disputed} (${Math.round(r.disputeRate * 100)}%)`);
        if (r.reviewDisputes) disputes.append(' ', el('span', 'review', 'tag-review'));
        tr.append(disputes);
        return tr;
    }));
}

function renderByHour(byHour) {
    const width = 800, height = 240;
    const pad = { left: 36, right: 10, top: 10, bottom: 46 };
    const w = width - pad.left - pad.right;
    const h = height - pad.top - pad.bottom;
    const max = Math.max(...byHour.map(b => b.rate), 0.1);
    const barW = w / 24;
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', '100%');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Fatigue events per driving hour for each hour of the day');
    const add = (tag, attrs, text) => {
        const node = document.createElementNS(ns, tag);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        if (text !== undefined) node.textContent = text;
        svg.append(node);
        return node;
    };
    for (const frac of [0, 0.5, 1]) {
        const y = pad.top + h - frac * h;
        add('line', { x1: pad.left, x2: width - pad.right, y1: y, y2: y, stroke: '#334155' });
        add('text', { x: pad.left - 6, y: y + 4, 'font-size': 10, fill: '#94a3b8', 'text-anchor': 'end' }, (max * frac).toFixed(1));
    }
    for (const b of byHour) {
        const total = Object.values(b.counts).reduce((a, c) => a + c, 0);
        let y = pad.top + h;
        for (const type of Object.keys(TYPE_COLORS)) {
            if (!total || !b.counts[type]) continue;
            const segH = (b.rate * b.counts[type] / total / max) * h;
            y -= segH;
            const rect = add('rect', { x: pad.left + b.hour * barW + 2, y, width: barW - 4, height: segH, fill: TYPE_COLORS[type] });
            const title = document.createElementNS(ns, 'title');
            title.textContent = `${b.hour}:00, ${TYPE_LABELS[type]}: ${b.counts[type]} events, ${b.exposure.toFixed(0)} driving hours`;
            rect.append(title);
        }
        if (b.hour % 3 === 0) {
            add('text', { x: pad.left + b.hour * barW + barW / 2, y: height - 30, 'font-size': 10, fill: '#94a3b8', 'text-anchor': 'middle' }, `${b.hour}h`);
        }
    }
    let x = pad.left;
    for (const [type, color] of Object.entries(TYPE_COLORS)) {
        add('rect', { x, y: height - 14, width: 10, height: 10, fill: color });
        add('text', { x: x + 14, y: height - 5, 'font-size': 10, fill: '#94a3b8' }, TYPE_LABELS[type]);
        x += 140;
    }
    document.getElementById('byHour').replaceChildren(svg);

    const peak = [...byHour].sort((a, b) => b.rate - a.rate)[0];
    const day = byHour.filter(b => b.hour >= 9 && b.hour < 12);
    const dayRate = day.reduce((s, b) => s + b.rate, 0) / day.length;
    document.getElementById('byHourNote').textContent =
        `Events are divided by driving hours, so hours with few drivers on the road are not hidden. `
        + `The worst hour is ${peak.hour}:00 with ${peak.rate.toFixed(1)} events per driving hour, `
        + `${(peak.rate / dayRate).toFixed(1)} times the 9 am to noon average.`;
}

function render() {
    const now = viewTime(document.getElementById('viewAt').value);
    const fleet = makeDemoFleet({ now });
    const summary = fleetSummary(fleet, now);
    renderNeedsBreak(summary.needsBreak);
    renderRanking(summary.ranking);
    renderByHour(summary.byHour);
}

document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('viewAt').addEventListener('change', render);
    render();
});
