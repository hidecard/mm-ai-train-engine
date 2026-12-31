// Node smoke test for the WASM demo exports (no browser needed).
//
//   cargo build --target wasm32-unknown-unknown --release --lib
//   node web/test-wasm.mjs [path-to-mm_ai_train_engine.wasm]
//
// Default path: target/wasm32-unknown-unknown/release/… (repo root).
// Exits non-zero on the first failed check. This exercises the real
// compiled module through the same alloc/call/output protocol the
// page uses — forecast intervals and CSV evaluate metrics included.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const wasmPath = process.argv[2] ||
  join(here, "..", "target", "wasm32-unknown-unknown", "release",
       "mm_ai_train_engine.wasm");

const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
const ex = instance.exports;
const enc = new TextEncoder(), dec = new TextDecoder();

function readOutput() {
  const bytes = new Uint8Array(ex.memory.buffer,
    ex.mmte_wasm_output_ptr(), ex.mmte_wasm_output_len());
  return JSON.parse(dec.decode(bytes.slice()));
}
function call(fn, text, args) {
  if (typeof ex[fn] !== "function") throw new Error(fn + " export missing");
  const data = enc.encode(text);
  const ptr = ex.mmte_wasm_alloc(data.length);
  try {
    new Uint8Array(ex.memory.buffer, ptr, data.length).set(data);
    ex[fn](ptr, data.length, ...args);
    return readOutput();
  } finally {
    ex.mmte_wasm_free(ptr, data.length);
  }
}
let checks = 0;
function ok(cond, what) {
  checks++;
  if (!cond) { console.error("FAIL:", what); process.exit(1); }
  console.log("ok -", what);
}
const finite = v => typeof v === "number" && Number.isFinite(v);

// Version + exports
ex.mmte_wasm_version();
const version = readOutput();
ok(version.ok && typeof version.version === "string",
   "mmte_wasm_version -> " + version.version);
for (const name of ["mmte_wasm_train_csv", "mmte_wasm_train_gpt",
                    "mmte_wasm_generate", "mmte_wasm_forecast",
                    "mmte_wasm_evaluate_csv"]) {
  ok(typeof ex[name] === "function", "export " + name);
}

// CSV classification + evaluate block (in-sample, labelled)
let csv = "x1,x2,label\n";
const centers = [[-2, -2, "alpha"], [2, -1, "beta"], [0, 2.5, "gamma"]];
for (let i = 0; i < 90; i++) {
  const c = centers[i % 3];
  csv += `${c[0] + (i % 5) * 0.05},${c[1] + (i % 7) * 0.04},${c[2]}\n`;
}
const cls = call("mmte_wasm_train_csv", csv, [200, 0.03, 0, 32]);
ok(cls.ok && cls.task === "classification", "CSV classification trains");
ok(cls.evaluate && cls.evaluate.scope === "training",
   "evaluate.scope is 'training' (in-sample, honest)");
ok(finite(cls.evaluate.accuracy) && finite(cls.evaluate.log_loss) &&
   finite(cls.evaluate.brier) && finite(cls.evaluate.macro_f1),
   "evaluate accuracy/log_loss/brier/macro_f1 finite");
ok(Array.isArray(cls.evaluate.per_class) &&
   cls.evaluate.per_class.length === 3 &&
   cls.evaluate.per_class.every(c => finite(c.precision) &&
     finite(c.recall) && finite(c.f1) && c.support === 30),
   "evaluate per_class x3 with support 30 each");
ok(Array.isArray(cls.evaluate.confusion) &&
   cls.evaluate.confusion.length === 3 &&
   cls.evaluate.confusion.flat().reduce((a, b) => a + b, 0) === 90,
   "evaluate confusion matrix sums to 90 rows");
ok(cls.evaluate.roc_auc_macro_ovr === null ||
   finite(cls.evaluate.roc_auc_macro_ovr),
   "evaluate ROC AUC finite or null (never NaN)");

// CSV regression + evaluate block
let reg = "x,y\n";
for (let i = 0; i < 60; i++) reg += `${i},${2 * i + 1}\n`;
const regR = call("mmte_wasm_train_csv", reg, [300, 0.03, 2, 16]);
ok(regR.ok && regR.task === "regression", "CSV regression trains");
ok(regR.evaluate && regR.evaluate.scope === "training" &&
   finite(regR.evaluate.mae) && finite(regR.evaluate.rmse) &&
   (regR.evaluate.r2 === null || finite(regR.evaluate.r2)),
   "regression evaluate MAE/RMSE/R2 present");

// Forecast without interval (old-page ABI: no last argument)
const series = Array.from({ length: 60 },
  (_, i) => (20 + 5 * Math.sin(i / 4) + i * 0.1).toFixed(3)).join(", ");
const fc0 = call("mmte_wasm_forecast", series, [12, 6, 60]);
ok(fc0.ok && fc0.forecast.length === 6 && fc0.forecast.every(finite),
   "forecast (no interval arg) returns 6 finite values");
ok("interval" in fc0 && fc0.interval === null,
   "forecast interval is null when level 0 / omitted");

// Forecast with 90% interval
const fc90 = call("mmte_wasm_forecast", series, [12, 6, 60, 90]);
ok(fc90.ok && fc90.interval && fc90.interval.level === 90,
   "forecast interval level 90 returned");
ok(fc90.interval.calibration_windows >= 1,
   "interval calibration_windows >= 1 (" +
   fc90.interval.calibration_windows + ")");
ok(fc90.interval.lower.length === 6 && fc90.interval.upper.length === 6 &&
   fc90.interval.lower.every((lo, i) =>
     finite(lo) && lo <= fc90.forecast[i] &&
     fc90.forecast[i] <= fc90.interval.upper[i]),
   "interval lower <= point <= upper for every step");

// 80% interval is never wider than 95% (same seed/data/epochs)
const fc80 = call("mmte_wasm_forecast", series, [12, 6, 60, 80]);
const fc95 = call("mmte_wasm_forecast", series, [12, 6, 60, 95]);
ok(fc80.ok && fc95.ok &&
   fc80.interval.lower.every((lo, i) =>
     fc95.interval.lower[i] <= lo &&
     fc80.interval.upper[i] <= fc95.interval.upper[i]),
   "80% interval inside 95% interval");

// Invalid interval level is a clear error, never clamped
const fcBad = call("mmte_wasm_forecast", series, [12, 6, 60, 50]);
ok(!fcBad.ok && /80, 90, or 95/.test(fcBad.error),
   "interval level 50 -> clear error: " + fcBad.error);

// Held-out evaluate: retrain classification, score separate rows
const retrain = call("mmte_wasm_train_csv", csv, [200, 0.03, 0, 32]);
ok(retrain.ok, "retrain classification for evaluate");
let evalCsv = "label,x2,x1\n"; // reordered columns
for (let i = 0; i < 30; i++) {
  const c = centers[i % 3];
  evalCsv += `${c[2]},${c[1]},${c[0]}\n`;
}
const ev = call("mmte_wasm_evaluate_csv", evalCsv, [0]);
ok(ev.ok && ev.basis === "pasted_eval_rows" && ev.train_rows === 90 &&
   ev.rows === 30, "evaluate basis/train_rows/rows honest");
ok(ev.classification && finite(ev.classification.accuracy) &&
   ev.classification.accuracy > 0.9,
   "held-out accuracy high on separate rows (" +
   ev.classification.accuracy + ")");
ok(ev.drift && finite(ev.drift.max_psi), "drift max_psi present");
const evBad = call("mmte_wasm_evaluate_csv", "x1,x2,label\n0,0,delta\n", [0]);
ok(!evBad.ok && /delta/.test(evBad.error),
   "unknown eval class -> clear error: " + evBad.error);

console.log(`\nAll ${checks} WASM checks passed (${wasmPath})`);
