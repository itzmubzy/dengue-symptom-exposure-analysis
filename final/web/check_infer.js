// node web/check_infer.js : the JS models must reproduce sklearn's probabilities for every survey row
const fs = require("fs"), path = require("path");
const { predict } = require("./js/infer.js");
global.window = {}; eval(fs.readFileSync(path.join(__dirname, "js/models.js"), "utf8").replace("window.MODELS", "global.MODELS"));
const meta = JSON.parse(fs.readFileSync(path.join(__dirname, "../models/model_metadata.json"), "utf8"));
const chk = JSON.parse(fs.readFileSync(path.join(__dirname, "check.json"), "utf8"));
let ok = true;
for (const [name, m] of Object.entries(global.MODELS)) {
  let worst = 0;
  chk.rows.forEach((r, i) => { worst = Math.max(worst, Math.abs(predict(m, r, meta.temp_window) - chk.proba[name][i])); });
  console.log(name.padEnd(22), "max |JS - sklearn| =", worst.toExponential(2));
  if (!(worst < 1e-6)) ok = false;
}
console.log(ok ? "PASS" : "FAIL"); process.exit(ok ? 0 : 1);
