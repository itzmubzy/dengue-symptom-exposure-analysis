/* DengueScope web version: HTML + CSS + D3. Port of app/app.py (Streamlit). Models run in the browser via js/infer.js. */
(function () {
  const D = window.DATA, M = D.meta, MODELS = window.MODELS;
  const FEATURES = M.features, LABELS = M.labels, NUMERIC = M.numeric, BINARY = M.binary, NOMINAL = M.nominal;
  const CATS = M.categories, NINFO = M.numeric_info, WIN = M.temp_window, RQ_GROUPS = M.rq_groups;
  const BEST = M.best_model, MODEL_NAMES = Object.keys(MODELS);
  const PAL = { pos: "#ff4d6d", neg: "#38bdf8", pat: "#fbbf24", teal: "#2dd4bf" };
  const RQ_COLORS = ["#fbbf24", "#38bdf8", "#ff4d6d", "#2dd4bf"];
  const RQ_SHORT = { RQ1: "Fever", RQ2: "Symptoms", RQ3: "Pain & vomiting", RQ4: "Exposure" };
  const RQ_NAMES = Object.keys(RQ_GROUPS);
  const $ = (s, r = document) => r.querySelector(s);
  const f0 = d3.format(".0f"), f1 = d3.format(".1f"), f3 = d3.format(".3f"), f4 = d3.format(".4f");

  // ---------- data ----------
  const ROWS = D.rows.map((r) => Object.fromEntries(D.cols.map((c, i) => [c, r[i]])));
  const POS = ROWS.filter((r) => r.dengue_positive === 1), NEG = ROWS.filter((r) => r.dengue_positive === 0);
  const short = (c) => LABELS[c].split(" (")[0];
  const rqShort = (g) => `${g.split(" ")[0]} ${RQ_SHORT[g.split(" ")[0]] || ""}`.trim();
  const RANGE = Object.fromEntries(NUMERIC.map((c) => [c, [NINFO[c].min, NINFO[c].max]]));
  const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  const mode = (vals) => d3.mode(d3.sort(vals));   // most common value; sorted first so ties -> smallest (same as pandas .mode().iloc[0])
  function profile(rows) {
    const o = {};
    FEATURES.forEach((c) => { const v = rows.map((r) => r[c]); o[c] = NUMERIC.includes(c) ? d3.median(v) : mode(v); });
    return o;
  }
  const REFERENCE = profile(ROWS), PROFILES = { Typical: REFERENCE, Positive: profile(POS), Negative: profile(NEG) };

  // inputs: top 3 features of each RQ by permutation importance (notebook Step E)
  const INPUT_GROUPS = Object.fromEntries(RQ_NAMES.map((g) => [g, d3.sort(RQ_GROUPS[g], (a, b) => d3.descending(D.importance[a] ?? 0, D.importance[b] ?? 0)).slice(0, 3)]));
  const INPUT_FEATURES = RQ_NAMES.flatMap((g) => INPUT_GROUPS[g]);
  const RQ3_NUMERIC = INPUT_GROUPS[RQ_NAMES[2]].find((c) => NUMERIC.includes(c)) || "muscle_pain";
  const POS_RATE = Object.fromEntries(NOMINAL.map((c) => [c, d3.rollup(ROWS, (v) => d3.mean(v, (r) => r.dengue_positive), (r) => r[c])]));

  // ---------- state ----------
  const S = { v: { ...REFERENCE }, page: "overview" };
  let animate = true, lastProb = null;   // animate = first draw of a page; slider updates tween from the previous value instead
  const norm = (c, x) => c === "temp_f" ? clip(+x, WIN[0], WIN[1]) : NUMERIC.includes(c) ? Math.round(clip(+x, ...RANGE[c])) : BINARY.includes(c) ? +x : x;
  function applyProfile(name) { INPUT_FEATURES.forEach((c) => { S.v[c] = norm(c, PROFILES[name][c]); }); refreshInputs(); update(); }

  // ---------- model helpers ----------
  const predict = (rec, name = BEST) => Infer.predict(MODELS[name], rec, WIN);
  const grid = (c) => c === "temp_f" ? d3.range(WIN[0], WIN[1] + 0.01, 0.5) : d3.range(RANGE[c][0], RANGE[c][1] + 1, 1);
  function analyse() {
    const v = S.v, prob = predict(v);
    const drivers = INPUT_FEATURES.map((c) => ({ label: short(c), delta: (prob - predict({ ...v, [c]: REFERENCE[c] })) * 100 }));
    const rq = RQ_NAMES.map((g, i) => ({ label: rqShort(g), color: RQ_COLORS[i],
      delta: (prob - predict({ ...v, ...Object.fromEntries(INPUT_GROUPS[g].map((c) => [c, REFERENCE[c]])) })) * 100 }));
    const sweeps = ["temp_f", "fever_days", RQ3_NUMERIC].map((c) => ({ c, pts: grid(c).map((x) => [x, predict({ ...v, [c]: x }) * 100]) }));
    const xs = grid("temp_f"), ys = grid(RQ3_NUMERIC);
    const heat = ys.flatMap((y) => xs.map((x) => ({ x, y, z: predict({ ...v, temp_f: x, [RQ3_NUMERIC]: y }) * 100 })));
    const agree = MODEL_NAMES.map((m) => ({ label: m, p: predict(v, m) * 100 }));
    return { prob, drivers, rq, sweeps, heat, xs, ys, agree };
  }
  const risk = (p) => p >= 0.6 ? [PAL.pos, "High"] : p >= 0.3 ? [PAL.pat, "Moderate"] : [PAL.teal, "Low"];

  // ---------- DOM helpers ----------
  const tip = d3.select("body").append("div").attr("class", "tip");
  const showTip = (e, html) => tip.style("opacity", 1).html(html).style("left", e.clientX + 12 + "px").style("top", e.clientY + 12 + "px");
  const hideTip = () => tip.style("opacity", 0);
  const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };

  // Draw at the real container width (not a scaled 640px viewBox) so text keeps its size on any screen.
  function mount(node, h, draw) {
    const W = Math.max(300, Math.floor(node.clientWidth - 28)), H = typeof h === "function" ? h(W) : h;
    const svg = d3.select(node).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", W).attr("height", H);
    draw(svg, W, H);
    return svg;
  }
  function card(parent, title, h, draw, legend) {
    const c = d3.select(parent).append("div").attr("class", "card");
    if (title) c.append("h3").text(title);
    if (legend) c.append("div").attr("class", "legend").html(legend.map(([n, col]) => `<span><i style="background:${col}"></i>${n}</span>`).join(""));
    mount(c.node(), h, draw);
    return c;
  }
  const axisStyle = (g) => g.attr("class", "axis");
  function hbars(svg, W, H, data, o = {}) {   // horizontal diverging/plain bars with value labels
    const empty = o.diverge && d3.max(data, (d) => Math.abs(d.value)) < 0.05, longest = d3.max(data, (d) => d.label.length) || 8;
    const m = { t: empty ? 34 : 10, r: 56, b: o.xlabel ? 38 : 24, l: Math.min(W * 0.46, Math.max(o.left || 0, longest * 7 + 18)) };
    const maxA = o.max ?? Math.max(1, d3.max(data, (d) => Math.abs(d.value)) ?? 1);
    const x = d3.scaleLinear().domain(o.diverge ? [-maxA * 1.15, maxA * 1.15] : [0, maxA]).range([m.l, W - m.r]);
    const y = d3.scaleBand().domain(data.map((d) => d.label)).range([m.t, H - m.b]).padding(0.28);
    if (empty) svg.append("text").attr("x", W / 2).attr("y", 16).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 13).text(W < 520 ? "No change vs typical yet. Move a slider." : "No change vs a typical participant yet. Move a slider or pick a profile.");
    svg.append("g").attr("class", "axis grid-l").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(6).tickSize(-(H - m.t - m.b)));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).tickSize(0)).select(".domain").remove();
    svg.selectAll("rect.b").data(data).join("rect").attr("class", "b").attr("y", (d) => y(d.label)).attr("height", y.bandwidth()).attr("rx", 4)
      .attr("x", (d) => animate ? x(0) : x(Math.min(0, d.value))).attr("width", (d) => animate ? 0 : Math.abs(x(d.value) - x(0))).attr("fill", (d) => d.color)
      .on("mousemove", (e, d) => showTip(e, `${d.label}: ${o.fmt ? o.fmt(d.value) : f1(d.value)}`))
      .on("mouseover.dim", function () { svg.selectAll("rect.b").attr("opacity", 0.4); d3.select(this).attr("opacity", 1); })
      .on("mouseleave", () => { hideTip(); svg.selectAll("rect.b").attr("opacity", 1); });
    if (animate) svg.selectAll("rect.b").transition().duration(650).delay((_, i) => i * 40).ease(d3.easeCubicOut)
      .attr("x", (d) => x(Math.min(0, d.value))).attr("width", (d) => Math.abs(x(d.value) - x(0)));
    svg.selectAll("text.v").data(data).join("text").attr("class", "v").attr("y", (d) => y(d.label) + y.bandwidth() / 2 + 4)
      .attr("x", (d) => x(d.value) + (d.value >= 0 ? 6 : -6)).attr("text-anchor", (d) => d.value >= 0 ? "start" : "end").attr("fill", "#e6eaf5").attr("font-size", 13)
      .text((d) => o.fmt ? o.fmt(d.value) : (o.diverge ? (d.value > 0 ? "+" : "") + f1(d.value) : f1(d.value)));
    if (o.vline != null) svg.append("line").attr("x1", x(o.vline)).attr("x2", x(o.vline)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#fff").attr("stroke-dasharray", "3 3");
    if (o.xlabel) svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 4).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text(o.xlabel);
  }

  // ---------- charts ----------
  function gauge(svg, W, H, prob) {
    const [col] = risk(prob), cx = W / 2, cy = H - 60, R = Math.min(W / 2 - 30, H - 90), r0 = R - Math.max(22, Math.min(34, R * 0.2));
    const arc = d3.arc().innerRadius(r0).outerRadius(R).cornerRadius(5);
    const a = (p) => -Math.PI / 2 + (p / 100) * Math.PI;
    const zones = d3.pie().sort(null).startAngle(-Math.PI / 2).endAngle(Math.PI / 2)([30, 30, 40]);   // low / moderate / high bands
    svg.selectAll("path.zone").data(zones).join("path").attr("class", "zone").attr("transform", `translate(${cx},${cy})`).attr("d", arc)
      .attr("fill", (_, i) => ["rgba(45,212,191,.2)", "rgba(251,191,36,.2)", "rgba(255,77,109,.22)"][i]);
    const from = animate ? 0 : (lastProb ?? prob), fill = d3.arc().innerRadius(r0 + 6).outerRadius(R - 6).cornerRadius(5), at = (p) => fill({ startAngle: a(0), endAngle: a(Math.max(p * 100, 0.8)) });
    const arcPath = svg.append("path").attr("transform", `translate(${cx},${cy})`).attr("fill", col).attr("d", at(from));
    const t = a(50); svg.append("line").attr("stroke", "#fff").attr("stroke-width", 3)
      .attr("x1", cx + Math.sin(t) * (r0 - 4)).attr("y1", cy - Math.cos(t) * (r0 - 4)).attr("x2", cx + Math.sin(t) * (R + 4)).attr("y2", cy - Math.cos(t) * (R + 4));
    const big = svg.append("text").attr("x", cx).attr("y", cy - 6).attr("text-anchor", "middle").attr("font-size", Math.max(30, Math.min(52, R * 0.36))).attr("font-weight", 800).attr("fill", col).text(`${f1(from * 100)}%`);
    if (from !== prob) {
      const dur = animate ? 900 : 380, ip = d3.interpolateNumber(from, prob);
      arcPath.transition().duration(dur).ease(d3.easeCubicOut).attrTween("d", () => (t) => at(ip(t)));
      big.transition().duration(dur).ease(d3.easeCubicOut).tween("text", () => (t) => big.text(`${f1(ip(t) * 100)}%`));
    }
    lastProb = prob;
    svg.append("text").attr("x", cx).attr("y", cy + 24).attr("text-anchor", "middle").attr("font-size", 13).attr("fill", "#aab6cc").text("Probability of dengue positive");
    [0, 50, 100].forEach((p) => svg.append("text").attr("x", cx + Math.sin(a(p)) * (R + 16)).attr("y", cy - Math.cos(a(p)) * (R + 16) + (p === 50 ? -2 : 14))
      .attr("text-anchor", "middle").attr("font-size", 12).attr("fill", "#93a0b8").text(p));
  }

  function radar(svg, W, H) {
    const cx = W / 2, cy = H / 2 + 6, R = Math.min(W / 2 - (W < 520 ? 100 : 150), H / 2 - 44), n = INPUT_FEATURES.length, narrow = W < 520;
    const ang = (i) => (i / n) * 2 * Math.PI - Math.PI / 2;
    const scaled = (c, val) => NUMERIC.includes(c) ? clip((val - RANGE[c][0]) / (RANGE[c][1] - RANGE[c][0]), 0, 1) : BINARY.includes(c) ? +val : (POS_RATE[c].get(val) ?? 0.5);
    const gmean = (c, rows) => d3.mean(rows, (r) => scaled(c, r[c]));
    [0.25, 0.5, 0.75, 1].forEach((k) => svg.append("path").datum(INPUT_FEATURES).attr("transform", `translate(${cx},${cy})`).attr("fill", "none").attr("stroke", "rgba(255,255,255,.10)")
      .attr("d", d3.lineRadial().curve(d3.curveLinearClosed).angle((_, i) => ang(i) + Math.PI / 2).radius(R * k)));
    INPUT_FEATURES.forEach((c, i) => {
      svg.append("line").attr("x1", cx).attr("y1", cy).attr("x2", cx + Math.cos(ang(i)) * R).attr("y2", cy + Math.sin(ang(i)) * R).attr("stroke", "rgba(255,255,255,.10)");
      const x = cx + Math.cos(ang(i)) * (R + 12), anchor = Math.cos(ang(i)) > 0.2 ? "start" : Math.cos(ang(i)) < -0.2 ? "end" : "middle";
      svg.append("text").attr("x", x).attr("y", cy + Math.sin(ang(i)) * (R + 14) + 4).attr("text-anchor", anchor).attr("font-size", 12).attr("fill", "#cbd5e1").text(narrow && short(c).length > 15 ? short(c).slice(0, 14) + "…" : short(c));
    });
    const line = d3.lineRadial().curve(d3.curveLinearClosed).angle((_, i) => ang(i) + Math.PI / 2).radius((d) => d * R);
    [["Positive group (mean)", INPUT_FEATURES.map((c) => gmean(c, POS)), PAL.pos, 0.12, 1.6], ["Negative group (mean)", INPUT_FEATURES.map((c) => gmean(c, NEG)), PAL.neg, 0.12, 1.6],
     ["This patient", INPUT_FEATURES.map((c) => scaled(c, S.v[c])), PAL.pat, 0.3, 3]].forEach(([, vals, col, fill, w]) =>
      svg.append("path").attr("transform", `translate(${cx},${cy})`).attr("d", line(vals)).attr("fill", col).attr("fill-opacity", fill).attr("stroke", col).attr("stroke-width", w));
  }

  function heatmap(svg, W, H, a) {
    const m = { t: 10, r: W < 420 ? 58 : 70, b: 44, l: 54 }, cw = (W - m.l - m.r) / a.xs.length, ch = (H - m.t - m.b) / a.ys.length;
    const x = d3.scaleLinear().domain([a.xs[0] - 0.25, a.xs.at(-1) + 0.25]).range([m.l, W - m.r]);
    const y = d3.scaleLinear().domain([a.ys[0] - 0.5, a.ys.at(-1) + 0.5]).range([H - m.b, m.t]);
    const col = d3.scaleDiverging([0, 50, 100], [PAL.neg, "#3b4560", PAL.pos]).clamp(true);
    svg.selectAll("rect").data(a.heat).join("rect").attr("x", (d) => x(d.x) - cw / 2).attr("y", (d) => y(d.y) - ch / 2).attr("width", cw + 0.5).attr("height", ch + 0.5).attr("fill", (d) => col(d.z))
      .style("cursor", "pointer")
      .on("mousemove", (e, d) => showTip(e, `${short("temp_f")}: ${d.x}<br>${short(RQ3_NUMERIC)}: ${d.y}<br>P(Positive): ${f1(d.z)}%<br><i>click to set the patient here</i>`))
      .on("mouseenter", function () { d3.select(this).attr("stroke", "#fff").attr("stroke-width", 1.5).raise(); })
      .on("mouseleave", function () { hideTip(); d3.select(this).attr("stroke", null); })
      .on("click", (e, d) => { S.v.temp_f = norm("temp_f", d.x); S.v[RQ3_NUMERIC] = norm(RQ3_NUMERIC, d.y); refreshInputs(); update(); });
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b + 4})`).call(d3.axisBottom(x).ticks(8));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l - 4},0)`).call(d3.axisLeft(y).ticks(6));
    svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text(LABELS.temp_f);
    svg.append("text").attr("transform", `translate(14,${H / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text(LABELS[RQ3_NUMERIC]);
    const id = "lg" + Math.random().toString(36).slice(2, 7), defs = svg.append("defs").append("linearGradient").attr("id", id).attr("x1", 0).attr("x2", 0).attr("y1", 1).attr("y2", 0);
    d3.range(0, 101, 10).forEach((p) => defs.append("stop").attr("offset", p + "%").attr("stop-color", col(p)));
    svg.append("rect").attr("x", W - m.r + 18).attr("y", m.t).attr("width", 12).attr("height", H - m.t - m.b).attr("rx", 4).attr("fill", `url(#${id})`);
    [0, 50, 100].forEach((p) => svg.append("text").attr("x", W - m.r + 36).attr("y", m.t + (1 - p / 100) * (H - m.t - m.b) + 4).attr("font-size", 12).attr("fill", "#93a0b8").text(p + "%"));
    svg.append("path").attr("d", d3.symbol(d3.symbolDiamond, 260)()).attr("transform", `translate(${x(S.v.temp_f)},${y(S.v[RQ3_NUMERIC])})`).attr("fill", PAL.pat).attr("stroke", "#fff").attr("stroke-width", 2.5);
  }

  function sweeps(svg, W, H, a, prob) {
    const stack = W < 520, gw = (W - 20) / 3, ph = stack ? H / 3 : H;
    a.sweeps.forEach((s, i) => {
      const g = svg.append("g").attr("transform", stack ? `translate(54,${i * ph})` : `translate(${i * gw + 40},0)`), w = stack ? W - 74 : gw - 56, H = ph;
      const x = d3.scaleLinear().domain(d3.extent(s.pts, (p) => p[0])).range([0, w]), y = d3.scaleLinear().domain([0, 100]).range([H - 38, 30]);
      g.append("text").attr("x", w / 2).attr("y", 16).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", "#cbd5e1").text(short(s.c));
      g.append("g").attr("class", "axis grid-l").call(d3.axisLeft(y).ticks(4).tickSize(-w)).attr("transform", "translate(0,0)");
      g.append("g").attr("class", "axis").attr("transform", `translate(0,${H - 38})`).call(d3.axisBottom(x).ticks(4));
      g.append("path").datum(s.pts).attr("fill", PAL.pos).attr("fill-opacity", 0.12).attr("d", d3.area().x((p) => x(p[0])).y0(y(0)).y1((p) => y(p[1])).curve(d3.curveMonotoneX));
      g.append("path").datum(s.pts).attr("fill", "none").attr("stroke", PAL.pos).attr("stroke-width", 3).attr("d", d3.line().x((p) => x(p[0])).y((p) => y(p[1])).curve(d3.curveMonotoneX));
      g.append("circle").attr("cx", x(clip(S.v[s.c], ...x.domain()))).attr("cy", y(prob * 100)).attr("r", 7).attr("fill", PAL.pat).attr("stroke", "#fff").attr("stroke-width", 2);
      const cross = g.append("g").style("display", "none").attr("pointer-events", "none"), bis = d3.bisector((p) => p[0]).center;
      cross.append("line").attr("y1", 30).attr("y2", H - 38).attr("stroke", "#fff").attr("stroke-dasharray", "3 3").attr("opacity", 0.6);
      const dot = cross.append("circle").attr("r", 5).attr("fill", "#fff");
      g.append("rect").attr("x", 0).attr("y", 30).attr("width", w).attr("height", H - 68).attr("fill", "transparent").style("cursor", "crosshair")
        .on("mousemove", (e) => { const px = d3.pointer(e, g.node())[0], pt = s.pts[bis(s.pts, x.invert(px))]; cross.style("display", null);
          cross.select("line").attr("x1", x(pt[0])).attr("x2", x(pt[0])); dot.attr("cx", x(pt[0])).attr("cy", y(pt[1]));
          showTip(e, `${short(s.c)}: ${pt[0]}<br>P(Positive): ${f1(pt[1])}%<br><i>click to set</i>`); })
        .on("mouseleave", () => { cross.style("display", "none"); hideTip(); })
        .on("click", (e) => { const pt = s.pts[bis(s.pts, x.invert(d3.pointer(e, g.node())[0]))]; S.v[s.c] = norm(s.c, pt[0]); refreshInputs(); update(); });
    });
    svg.append("text").attr("transform", `translate(12,${H / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text("P(Positive) %");
  }

  function hists(svg, W, H) {
    const stack = W < 440, gw = (W - 20) / 2, ph = stack ? H / 2 : H;
    [["temp_f", 0], [RQ3_NUMERIC, 1]].forEach(([c, i]) => {
      const g = svg.append("g").attr("transform", stack ? `translate(54,${i * ph})` : `translate(${i * gw + 46},0)`), w = stack ? W - 74 : gw - 62, H = ph;
      const ext = c === "temp_f" ? WIN : RANGE[c], x = d3.scaleLinear().domain(ext).range([0, w]);
      const bin = d3.bin().domain(ext).thresholds(14).value((r) => r[c]);
      const bp = bin(POS.filter((r) => r[c] != null)), bn = bin(NEG.filter((r) => r[c] != null));
      const y = d3.scaleLinear().domain([0, d3.max([...bp.map((b) => b.length / POS.length), ...bn.map((b) => b.length / NEG.length)]) * 100 * 1.1]).range([H - 38, 28]);
      g.append("text").attr("x", w / 2).attr("y", 16).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", "#cbd5e1").text(short(c));
      g.append("g").attr("class", "axis grid-l").call(d3.axisLeft(y).ticks(4).tickSize(-w));
      g.append("g").attr("class", "axis").attr("transform", `translate(0,${H - 38})`).call(d3.axisBottom(x).ticks(5));
      [[bp, POS.length, PAL.pos], [bn, NEG.length, PAL.neg]].forEach(([b, n, col]) => g.selectAll(null).data(b).join("rect").attr("x", (d) => x(d.x0) + 1).attr("width", (d) => Math.max(0, x(d.x1) - x(d.x0) - 2))
        .attr("y", (d) => y(d.length / n * 100)).attr("height", (d) => y(0) - y(d.length / n * 100)).attr("fill", col).attr("opacity", 0.62));
      g.append("line").attr("x1", x(S.v[c])).attr("x2", x(S.v[c])).attr("y1", 24).attr("y2", H - 38).attr("stroke", PAL.pat).attr("stroke-width", 3).attr("stroke-dasharray", "6 4");
    });
    svg.append("text").attr("transform", `translate(12,${H / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text("% of group");
  }

  function boxes(svg, W, H, specs, ylabel) {   // specs: [{label, pos:[..], neg:[..]}]
    const m = { t: 12, r: 14, b: 44, l: 46 }, ext = [Math.min(...specs.map((s) => d3.min([...s.pos, ...s.neg]))), Math.max(...specs.map((s) => d3.max([...s.pos, ...s.neg])))];
    const x = d3.scaleBand().domain(specs.map((s) => s.label)).range([m.l, W - m.r]).padding(0.25), y = d3.scaleLinear().domain([ext[0] - 0.5, ext[1] + 0.5]).nice().range([H - m.b, m.t]);
    svg.append("g").attr("class", "axis grid-l").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(W - m.l - m.r)));
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickSize(0));
    if (ylabel) svg.append("text").attr("transform", `translate(12,${H / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text(ylabel);
    specs.forEach((s) => [[s.pos, PAL.pos, 0], [s.neg, PAL.neg, 1]].forEach(([v, col, k]) => {
      const s2 = [...v].sort(d3.ascending), q1 = d3.quantile(s2, 0.25), q2 = d3.quantile(s2, 0.5), q3 = d3.quantile(s2, 0.75), iqr = q3 - q1;
      const lo = d3.min(s2.filter((d) => d >= q1 - 1.5 * iqr)), hi = d3.max(s2.filter((d) => d <= q3 + 1.5 * iqr));
      const bw = x.bandwidth() / 2 - 4, cx = x(s.label) + k * x.bandwidth() / 2 + bw / 2 + 4 - (k ? 0 : 0), g = svg.append("g");
      g.append("line").attr("x1", cx).attr("x2", cx).attr("y1", y(lo)).attr("y2", y(hi)).attr("stroke", col);
      g.append("rect").attr("x", cx - bw / 2).attr("width", bw).attr("y", y(q3)).attr("height", Math.max(1, y(q1) - y(q3))).attr("fill", col).attr("fill-opacity", 0.3).attr("stroke", col).attr("rx", 3);
      g.append("line").attr("x1", cx - bw / 2).attr("x2", cx + bw / 2).attr("y1", y(q2)).attr("y2", y(q2)).attr("stroke", "#fff").attr("stroke-width", 2);
      g.append("circle").attr("cx", cx).attr("cy", y(d3.mean(s2))).attr("r", 3).attr("fill", "#fff");
      g.selectAll("circle.o").data(s2.filter((d) => d < lo || d > hi)).join("circle").attr("class", "o").attr("cx", cx).attr("cy", (d) => y(d)).attr("r", 2).attr("fill", col).attr("opacity", 0.5);
      g.append("rect").attr("x", cx - bw / 2).attr("width", bw).attr("y", y(hi)).attr("height", y(lo) - y(hi)).attr("fill", "transparent")
        .on("mousemove", (e) => showTip(e, `${s.label} (${k ? "Negative" : "Positive"})<br>median ${f1(q2)}, mean ${f1(d3.mean(s2))}<br>IQR ${f1(q1)} to ${f1(q3)}`)).on("mouseleave", hideTip);
    }));
  }

  // ---------- page pieces ----------
  const kpiRow = (items) => `<div class="kpis">${items.map(([l, v, n, c]) => `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v" style="color:${c}">${v}</div><div class="kpi-n">${n}</div></div>`).join("")}</div>`;
  const pageHeader = (t, s, icon) => `<div class="ph"><img src="assets/icon-${icon}.svg" alt=""><div><div class="ph-t">${t}</div>${s ? `<div class="ph-s">${s}</div>` : ""}</div></div>`;
  const legendPN = [["Positive", PAL.pos], ["Negative", PAL.neg]];

  // inputs (shared state; rebuilt on a page change, values kept in S.v)
  const fieldEls = {};
  function field(c) {
    const lab = LABELS[c], wrap = el(`<div class="fld"></div>`);
    if (c === "temp_f" || NUMERIC.includes(c)) {
      const [lo, hi] = c === "temp_f" ? WIN : RANGE[c], step = c === "temp_f" ? 0.5 : 1;
      wrap.innerHTML = `<label><span>${lab}</span><span class="val"></span></label><input type="range" min="${lo}" max="${hi}" step="${step}">`;
      const inp = $("input", wrap), val = $(".val", wrap);
      inp.oninput = () => { S.v[c] = +inp.value; val.textContent = inp.value; update(); };
      fieldEls[c] = () => { inp.value = S.v[c]; val.textContent = S.v[c]; };
    } else if (BINARY.includes(c)) {
      wrap.innerHTML = `<label class="sw" style="margin:0"><span>${lab}</span><input type="checkbox"><i></i></label>`;
      const inp = $("input", wrap); inp.onchange = () => { S.v[c] = inp.checked ? 1 : 0; update(); };
      fieldEls[c] = () => { inp.checked = !!S.v[c]; };
    } else {
      wrap.innerHTML = `<label><span>${lab}</span></label><select>${CATS[c].map((o) => `<option>${o}</option>`).join("")}</select>`;
      const sel = $("select", wrap); sel.onchange = () => { S.v[c] = sel.value; update(); };
      fieldEls[c] = () => { sel.value = S.v[c]; };
    }
    fieldEls[c]();
    return wrap;
  }
  const refreshInputs = () => INPUT_FEATURES.forEach((c) => fieldEls[c] && fieldEls[c]());
  function pills(parent) {
    const p = el(`<div class="pills">${Object.keys(PROFILES).map((n) => `<button>${n}</button>`).join("")}</div>`);
    p.querySelectorAll("button").forEach((b) => (b.onclick = () => applyProfile(b.textContent)));
    parent.appendChild(p);
  }

  // ---------- pages ----------
  let redraw = () => {};
  function update() { redraw(); }
  const main = $("#main"), side = $("#sideInputs");

  const PAGES = {
    overview() {
      const t = M.test_metrics_best;
      main.innerHTML = `<div class="page">
        <div class="hero"><img src="assets/hero.svg" alt=""><div class="hero-x"><span class="hero-k">Dengue analytics · Bangladesh survey</span>
          <div class="hero-h">Dengue risk, read from <b>symptoms</b> and <b>exposure</b></div><div class="hero-p">Set a patient profile below and the model responds instantly.</div>
          <div class="hero-stats"><div><b>${d3.format(",")(M.n_rows)}</b><span>participants</span></div><div><b>${f3(t.AUC)}</b><span>test AUC</span></div>
          <div><b>${d3.format(".1%")(t.Accuracy)}</b><span>test accuracy</span></div><div><b>${BEST}</b><span>selected model</span></div></div></div></div>
        <div class="scene"><img src="assets/chase.svg" alt=""></div>
        <div class="sec"><span class="dot"></span>Patient details<small>top 3 features of each research question</small></div>
        <div id="pp"></div><div class="grid g4" id="cards" style="margin-top:8px"></div>
        <div class="sec"><span class="dot"></span>Live prediction</div>
        <div class="grid g2"><div><div class="card" id="gauge"></div><div class="verdict" id="verdict"></div></div><div class="card" id="drv"></div></div>
        <div class="note" style="margin-top:8px">Red pushes towards Positive, blue towards Negative. Open Live Visualizations for more charts.</div>
        <div class="disc">Educational project, not a medical tool. If you have a high fever or warning signs, see a doctor.</div></div>`;
      pills($("#pp"));
      RQ_NAMES.forEach((g, i) => { const c = el(`<div class="card" style="padding:8px 12px"><div class="rq-h" style="color:${RQ_COLORS[i]}"><span style="color:#e6eaf5">${rqShort(g)}</span></div></div>`);
        INPUT_GROUPS[g].forEach((f) => c.appendChild(field(f))); $("#cards").appendChild(c); });
      redraw = () => {
        const a = analyse(), [col, label] = risk(a.prob);
        d3.select("#gauge").html(""); mount($("#gauge"), (W) => Math.round(Math.min(360, Math.max(250, W * 0.5))), (sv, W, H) => gauge(sv, W, H, a.prob));
        $("#verdict").style.cssText = `background:${col}1a;border-color:${col}73`;
        $("#verdict").innerHTML = `<div class="verdict-l" style="color:${col}">${label} probability</div><div class="verdict-v">Model output: ${a.prob >= 0.5 ? "Positive" : "Negative"}</div><div class="verdict-d">Threshold 0.5. The model recognises a pattern from the survey, it does not diagnose.</div>`;
        const d = d3.sort(a.drivers, (p, q) => d3.descending(Math.abs(p.delta), Math.abs(q.delta))).map((x) => ({ label: x.label, value: x.delta, color: x.delta > 0 ? PAL.pos : PAL.neg }));
        const box = d3.select("#drv").html(""); box.append("h3").text("What moves this patient's probability");
        mount($("#drv"), 470, (sv, W, H) => hbars(sv, W, H, d, { diverge: true, xlabel: "Change in probability vs a typical participant (pp)" }));
      };
    },

    live() {
      main.innerHTML = `<div class="page">${pageHeader("Live Visualizations", "Every chart is computed from the patient input in the sidebar and redraws on each change.", "ecg")}<div id="kp"></div>
        <div class="grid g2e" id="r1"></div><div class="grid g2c" id="r2" style="margin-top:14px"></div><div class="grid g2b" id="r3" style="margin-top:14px"></div><div class="grid g2b" id="r4" style="margin-top:14px"></div>
        <div class="note" style="margin-top:8px">Radar axes are scaled 0 to 1 (survey range). Category inputs show the positive share of the chosen category. Tip: click the risk map or a sensitivity curve to set the patient there.</div></div>`;
      side.innerHTML = `<div class="side-h">Patient input</div>`; pills(side);
      RQ_NAMES.forEach((g, i) => { side.appendChild(el(`<span class="rq-tag" style="color:${RQ_COLORS[i]}">${rqShort(g)}</span>`)); INPUT_GROUPS[g].forEach((f) => side.appendChild(field(f))); });
      side.appendChild(el(`<div class="note">Quick profiles use the survey median of all, positive or negative participants. All other model inputs stay at the typical value.</div>`));
      redraw = () => {
        const a = analyse(), [col, label] = risk(a.prob), top = d3.sort(a.drivers, (p, q) => d3.descending(Math.abs(p.delta), Math.abs(q.delta)))[0];
        const nSame = a.agree.filter((x) => (x.p >= 50) === (a.prob >= 0.5)).length;
        $("#kp").innerHTML = kpiRow([["Probability", `${f1(a.prob * 100)}%`, `${label} band`, col], ["Model output", a.prob >= 0.5 ? "Positive" : "Negative", BEST, a.prob >= 0.5 ? PAL.pos : PAL.neg],
          ["Strongest driver", top.label, `${top.delta > 0 ? "+" : ""}${f1(top.delta)} percentage points`, PAL.pat], ["Models agreeing", `${nSame} / ${MODEL_NAMES.length}`, "with the selected model", PAL.teal]]);
        ["#r1", "#r2", "#r3", "#r4"].forEach((s) => ($(s).innerHTML = ""));
        card("#r1", "Probability of dengue positive", 400, (s, W, H) => gauge(s, W, H, a.prob));
        card("#r1", "Patient profile against the two survey groups", 400, (s, W, H) => radar(s, W, H), [["Positive group (mean)", PAL.pos], ["Negative group (mean)", PAL.neg], ["This patient", PAL.pat]]);
        card("#r2", "Risk map: temperature x pain", 400, (s, W, H) => heatmap(s, W, H, a));
        card("#r2", "Sensitivity: one input changes, the rest stay", (W) => W < 520 ? 600 : 400, (s, W, H) => sweeps(s, W, H, a, a.prob));
        const d = d3.sort(a.drivers, (p, q) => d3.descending(Math.abs(p.delta), Math.abs(q.delta))).map((x) => ({ label: x.label, value: x.delta, color: x.delta > 0 ? PAL.pos : PAL.neg }));
        card("#r3", "Driver of each input", 400, (s, W, H) => hbars(s, W, H, d, { diverge: true, xlabel: "percentage points vs typical participant" }));
        card("#r3", "Contribution of each research question", 400, (s, W, H) => hbars(s, W, H, a.rq.map((r) => ({ label: r.label, value: r.delta, color: r.color })), { diverge: true, left: 120, xlabel: "percentage points" }));
        card("#r4", "Where the patient sits in the survey (dashed line)", (W) => W < 440 ? 560 : 380, (s, W, H) => hists(s, W, H), legendPN);
        const ag = d3.sort(a.agree, (p, q) => d3.descending(p.p, q.p)).map((x) => ({ label: x.label, value: x.p, color: x.p >= 50 ? PAL.pos : PAL.neg }));
        card("#r4", `Do the ${MODEL_NAMES.length} models agree?`, 380, (s, W, H) => hbars(s, W, H, ag, { max: 100, vline: 50, fmt: (v) => `${f0(v)}%`, xlabel: "P(Positive) %" }));
      };
    },

    performance() {
      const t = M.test_metrics_best, tb = D.cvD, selected = BEST;
      const hi = ["Accuracy", "Precision", "Recall", "F1", "AUC"], lo = ["MAE", "MSE", "RMSE", "Mean rank"];
      const cols = [...hi, ...lo].filter((c) => c in tb[0]), best = {};
      cols.forEach((c) => { const ext = (hi.includes(c) ? d3.max : d3.min)(tb, (r) => r[c]); best[c] = tb.find((r) => r[c] === ext).Model; });
      const sorted = d3.sort(tb, (a, b) => d3.descending(a.AUC, b.AUC));
      const rowCols = ["Model", ...cols], testCols = ["Model", ...hi, "MAE", "MSE", "RMSE"];
      main.innerHTML = `<div class="page">${pageHeader("Model Performance", "", "cells")}
        ${kpiRow([["Accuracy", f3(t.Accuracy), "hold-out test", PAL.teal], ["F1", f3(t.F1), "hold-out test", PAL.neg], ["AUC", f3(t.AUC), "hold-out test", PAL.pat], ["RMSE", f3(t.RMSE), "lower is better", PAL.pos]])}
        <div class="glass" id="race"></div>
        <div class="side-h">Tuned models (cross-validated)</div><div class="glass" id="tbl1" style="overflow-x:auto"></div>
        <div class="note">Best value per column in green. Mean rank = average rank on Accuracy, F1, AUC and RMSE. MAE, MSE and RMSE compare the predicted probability with the true 0/1 label.</div>
        <div class="side-h">Hold-out test set</div><div class="glass" id="tbl2" style="overflow-x:auto"></div></div>`;
      // AUC ranking: bars from a d3 scale, drawn with a data join and a width transition
      const rx = d3.scaleLinear().domain([0.5, 1]).range([4, 100]).clamp(true), race = d3.select("#race");
      race.append("div").attr("class", "side-h").style("margin-top", 0).text(`AUC ranking, tuned models (${tb.length} models)`);
      const rr = race.selectAll("div.race-r").data(sorted).join("div").attr("class", "race-r");
      rr.append("span").attr("class", "race-n").text((d) => d.Model);
      rr.append("div").attr("class", "race-t").append("i").attr("class", (d) => "race-f" + (d.Model === selected ? " sel" : "")).style("width", "0%")
        .transition().duration(900).delay((_, i) => i * 140).ease(d3.easeCubicOut).style("width", (d) => rx(d.AUC) + "%");
      rr.append("span").attr("class", "race-v").text((d) => f3(d.AUC));
      // tables: header and body built with nested data joins
      const table = (sel, columns, rows, cls) => {
        const tb_ = d3.select(sel).append("table").attr("class", "tbl");
        tb_.append("thead").append("tr").selectAll("th").data(columns).join("th").text((d) => d);
        tb_.append("tbody").selectAll("tr").data(rows).join("tr").selectAll("td").data((r) => columns.map((c) => ({ c, r }))).join("td")
          .attr("class", (d) => cls(d.c, d.r)).text((d) => d.c === "Model" ? d.r.Model : d.r[d.c] == null ? "" : f4(d.r[d.c]));
      };
      table("#tbl1", rowCols, tb, (c, r) => c === "Model" ? (r.Model === selected ? "sel" : "") : best[c] === r.Model ? "best" : "");
      table("#tbl2", testCols, D.test, (c, r) => c === "Model" && r.Model === selected ? "sel" : "");
      redraw = () => {};
    },

    insights() {
      main.innerHTML = `<div class="page">${pageHeader("Research Insights", "What the data says about each research question.", "mosquito")}
        <div class="picker"><select id="rqSel">${RQ_NAMES.map((g) => `<option>${g}</option>`).join("")}</select></div><div id="kp"></div><div id="ch"></div>
        <div class="note" style="margin-top:8px">Descriptive comparison inside this survey sample, not a causal claim and not a prevalence estimate.</div></div>`;
      const draw = () => {
        const g = $("#rqSel").value, i = RQ_NAMES.indexOf(g), pv = (c, rows) => rows.map((r) => r[c]).filter((x) => x != null), med = (c, rows) => d3.median(pv(c, rows));
        $("#ch").innerHTML = ""; let facts;
        if (i === 0) {
          facts = [["Median temperature", `${f0(med("temp_f", POS))} vs ${f0(med("temp_f", NEG))} °F`, "positive vs negative"], ["Median fever duration", `${f0(med("fever_days", POS))} vs ${f0(med("fever_days", NEG))} days`, "positive vs negative"]];
          const grid2 = d3.select("#ch").append("div").attr("class", "grid g2b").node();
          ["temp_f", "fever_days"].forEach((c) => card(grid2, short(c), 400, (s, W, H) => boxes(s, W, H, [{ label: short(c), pos: pv(c, POS), neg: pv(c, NEG) }], LABELS[c]), legendPN));
        } else if (i === 1) {
          const rows = d3.sort(BINARY.map((c) => ({ c, p: d3.mean(POS, (r) => r[c]) * 100, n: d3.mean(NEG, (r) => r[c]) * 100 })), (a, b) => d3.ascending(a.p - a.n, b.p - b.n));
          const big = rows.reduce((a, b) => (Math.abs(b.p - b.n) > Math.abs(a.p - a.n) ? b : a));
          facts = [["Largest gap", short(big.c), `${f0(big.p)}% vs ${f0(big.n)}%`]];
          card("#ch", `${g}: positive vs negative participants`, 440, (s, W, H) => {
            const m = { t: 10, r: 20, b: 40, l: 150 }, y = d3.scaleBand().domain(rows.map((r) => short(r.c))).range([m.t, H - m.b]).padding(0.25), x = d3.scaleLinear().domain([0, 100]).range([m.l, W - m.r]);
            s.append("g").attr("class", "axis grid-l").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(5).tickSize(-(H - m.t - m.b)));
            s.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).tickSize(0)).select(".domain").remove();
            rows.forEach((r) => [[r.p, PAL.pos, 0], [r.n, PAL.neg, 1]].forEach(([v, col, k]) => s.append("rect").attr("x", m.l).attr("y", y(short(r.c)) + k * y.bandwidth() / 2).attr("height", y.bandwidth() / 2 - 1).attr("width", x(v) - m.l).attr("fill", col).attr("rx", 3)
              .on("mousemove", (e) => showTip(e, `${short(r.c)} (${k ? "Negative" : "Positive"}): ${f1(v)}%`)).on("mouseleave", hideTip)));
            s.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 4).attr("text-anchor", "middle").attr("fill", "#93a0b8").attr("font-size", 12).text("% reporting the symptom");
          }, legendPN);
        } else if (i === 2) {
          const cols = RQ_GROUPS[g];
          facts = INPUT_GROUPS[g].map((c) => [short(c), `${f0(med(c, POS))} vs ${f0(med(c, NEG))}`, "median, positive vs negative"]);
          card("#ch", `${g}: positive vs negative participants`, 440, (s, W, H) => boxes(s, W, H, cols.map((c) => ({ label: short(c), pos: pv(c, POS), neg: pv(c, NEG) })), "Score / episodes per day"), legendPN);
        } else {
          const items0 = RQ_GROUPS[g].flatMap((c) => [...d3.rollup(ROWS, (v) => ({ p: d3.mean(v, (r) => r.dengue_positive) * 100, n: v.length }), (r) => r[c])].map(([cat, v]) => ({ label: `${short(c)}: ${cat}`, value: v.p, n: v.n })));
          const items = d3.sort(items0, (a, b) => d3.ascending(a.value, b.value)), share = M.positive_share * 100;
          facts = [["Overall positive share", `${f0(share)}%`, "dashed line"]];
          card("#ch", `${g}: positive vs negative participants`, 440, (s, W, H) => hbars(s, W, H, items.map((d) => ({ ...d, color: d.value >= share ? PAL.pos : PAL.neg })), { max: 100, left: 230, vline: share, fmt: (v) => `${f0(v)}%`, xlabel: "% tested positive" }));
        }
        $("#kp").innerHTML = kpiRow(facts.map(([a, b, c]) => [a, b, c, RQ_COLORS[i]]));
      };
      $("#rqSel").onchange = draw; draw(); redraw = () => {};
    },
  };

  const TITLES = { overview: "Overview", live: "Live Visualizations", performance: "Model Performance", insights: "Research Insights" };
  function go(page) {
    S.page = PAGES[page] ? page : "overview"; history.replaceState(null, "", "#" + S.page);
    $("#nav").innerHTML = Object.keys(TITLES).map((k) => `<button class="${k === S.page ? "on" : ""}" data-p="${k}">${TITLES[k]}</button>`).join("");
    $("#nav").querySelectorAll("button").forEach((b) => (b.onclick = () => go(b.dataset.p)));
    Object.keys(fieldEls).forEach((k) => delete fieldEls[k]); side.innerHTML = ""; redraw = () => {};
    animate = true; lastProb = null; PAGES[S.page](); redraw(); animate = false; window.scrollTo(0, 0);
  }
  let lastW = main.clientWidth, rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => {
    if (Math.abs(main.clientWidth - lastW) < 24) return;
    lastW = main.clientWidth; const y = window.scrollY;
    Object.keys(fieldEls).forEach((k) => delete fieldEls[k]); side.innerHTML = ""; redraw = () => {};
    animate = false; PAGES[S.page](); redraw(); window.scrollTo(0, y);
  }, 150); });
  window.DengueScope = { S, predict, analyse, go, INPUT_FEATURES, PROFILES, applyProfile };   // handy for tests in the console
  go(location.hash.slice(1));
})();
