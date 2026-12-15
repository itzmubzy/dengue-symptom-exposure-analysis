/* Plain-JS inference for the exported models. Works in the browser (window.Infer) and in node (module.exports). */
(function (root) {
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  // one record {feature: value} -> encoded vector in the same column order as the sklearn ColumnTransformer
  function encode(prep, rec, win) {
    const v = [];
    prep.num.forEach((c, i) => {
      let x = Number(rec[c]);
      if (c === "temp_f" && !(x >= win[0] && x <= win[1])) x = NaN;
      if (Number.isNaN(x)) x = prep.median[i];
      v.push((x - prep.mean[i]) / prep.scale[i]);
    });
    prep.bin.forEach((c) => v.push(Number(rec[c])));
    prep.cat.forEach((c, i) => prep.levels[i].forEach((lv) => v.push(String(rec[c]) === lv ? 1 : 0)));
    return v;
  }

  // libsvm probability for two classes: Platt sigmoid on the (sign-flipped) decision value, then libsvm's
  // iterative pairwise coupling, which stops at a tolerance, so this loop is needed to match sklearn exactly.
  function platt(f, A, B) {
    const clamp = (x) => Math.min(Math.max(x, 1e-7), 1 - 1e-7);
    const r01 = clamp(1 / (1 + Math.exp(A * -f + B))), r10 = 1 - r01;          // r01 = P(class 0 | 0 or 1)
    const Q = [[r10 * r10, -r10 * r01], [-r01 * r10, r01 * r01]], p = [0.5, 0.5], eps = 0.0025;
    const Qp = [Q[0][0] * p[0] + Q[0][1] * p[1], Q[1][0] * p[0] + Q[1][1] * p[1]];
    let pQp = p[0] * Qp[0] + p[1] * Qp[1];
    for (let it = 0; it < 100; it++) {
      if (Math.max(Math.abs(Qp[0] - pQp), Math.abs(Qp[1] - pQp)) < eps) break;
      for (let t = 0; t < 2; t++) {
        const diff = (-Qp[t] + pQp) / Q[t][t];
        p[t] += diff;
        pQp = (pQp + diff * (diff * Q[t][t] + 2 * Qp[t])) / (1 + diff) / (1 + diff);
        for (let j = 0; j < 2; j++) { Qp[j] = (Qp[j] + diff * Q[t][j]) / (1 + diff); p[j] /= 1 + diff; }
      }
    }
    return p[1];
  }

  function treeP(t, v) {
    let n = 0;
    while (t.l[n] !== -1) n = Math.fround(v[t.f[n]]) <= t.t[n] ? t.l[n] : t.r[n];   // sklearn casts X to float32 and compares with the double threshold
    return t.p[n];
  }

  function predict(m, rec, win) {
    const v = encode(m.prep, rec, win);
    if (m.type === "lr") return sigmoid(m.coef.reduce((s, c, i) => s + c * v[i], 0) + m.b);
    if (m.type === "svc") {
      let f = m.b;
      for (let i = 0; i < m.sv.length; i++) {
        let d = 0; const s = m.sv[i];
        for (let j = 0; j < v.length; j++) { const e = s[j] - v[j]; d += e * e; }
        f += m.dual[i] * Math.exp(-m.gamma * d);
      }
      return platt(f, m.A, m.B);
    }
    return m.trees.reduce((s, t) => s + treeP(t, v), 0) / m.trees.length;
  }

  const api = { encode, predict };
  if (typeof module !== "undefined") module.exports = api; else root.Infer = api;
})(typeof window !== "undefined" ? window : globalThis);
