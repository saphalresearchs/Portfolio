(() => {
const MODEL_DIR = "models/";
const YOLO_SIZE = 640, CNN_SIZE = 224, CONF = 0.5, IOU = 0.45;
const CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

// ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.1/dist/";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const $ = id => document.getElementById(id);
const video = $("cam"), overlay = $("overlay"), octx = overlay.getContext("2d");
const startBtn = $("start"), snapBtn = $("snap"), resumeBtn = $("resume");
const liveBox = $("live"), statusEl = $("status"), resultEl = $("result");

const frame = document.createElement("canvas");
const fctx = frame.getContext("2d", { willReadFrequently: true });
const lb = Object.assign(document.createElement("canvas"), { width: YOLO_SIZE, height: YOLO_SIZE });
const lbctx = lb.getContext("2d", { willReadFrequently: true });
const cc = Object.assign(document.createElement("canvas"), { width: CNN_SIZE, height: CNN_SIZE });
const cctx = cc.getContext("2d", { willReadFrequently: true });
cctx.imageSmoothingQuality = "high";

let yolo, cnn, busy = false;

/* ---------- Load models ---------- */
(async () => {
  try {
    yolo = await ort.InferenceSession.create(MODEL_DIR + "best.onnx", { executionProviders: ["wasm"] });
    cnn  = await ort.InferenceSession.create(MODEL_DIR + "custom_cnn.onnx", { executionProviders: ["wasm"] });
    statusEl.textContent = "Models ready. Start the camera.";
    startBtn.disabled = false;
    } catch (e) {
    console.error(e);
    statusEl.textContent = "Couldn’t load the models: " + (e.message || e);
  }
})();

/* ---------- YOLO: preprocess ---------- */
function letterbox(src) {
  const w = src.width, h = src.height;
  const scale = Math.min(YOLO_SIZE / w, YOLO_SIZE / h);
  const nw = Math.round(w * scale), nh = Math.round(h * scale);
  const padX = Math.floor((YOLO_SIZE - nw) / 2), padY = Math.floor((YOLO_SIZE - nh) / 2);
  lbctx.fillStyle = "rgb(114,114,114)";
  lbctx.fillRect(0, 0, YOLO_SIZE, YOLO_SIZE);
  lbctx.drawImage(src, padX, padY, nw, nh);
  const { data } = lbctx.getImageData(0, 0, YOLO_SIZE, YOLO_SIZE);
  const n = YOLO_SIZE * YOLO_SIZE, f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    f[i] = data[i * 4] / 255;
    f[n + i] = data[i * 4 + 1] / 255;
    f[2 * n + i] = data[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", f, [1, 3, YOLO_SIZE, YOLO_SIZE]), scale, padX, padY };
}

/* ---------- YOLO: postprocess (output shape [1, 4+classes, anchors]) ---------- */
function decode(out, scale, padX, padY, W, H) {
  const [, rows, n] = out.dims, d = out.data, nc = rows - 4, boxes = [];
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let c = 0; c < nc; c++) best = Math.max(best, d[(4 + c) * n + i]);
    if (best < CONF) continue;
    const cx = d[i], cy = d[n + i], bw = d[2 * n + i], bh = d[3 * n + i];
    boxes.push({
      x1: Math.max(0, (cx - bw / 2 - padX) / scale),
      y1: Math.max(0, (cy - bh / 2 - padY) / scale),
      x2: Math.min(W, (cx + bw / 2 - padX) / scale),
      y2: Math.min(H, (cy + bh / 2 - padY) / scale),
      score: best
    });
  }
  return nms(boxes);
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const area = r => (r.x2 - r.x1) * (r.y2 - r.y1);
  return inter / (area(a) + area(b) - inter + 1e-6);
}
function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) if (keep.every(k => iou(k, b) < IOU)) keep.push(b);
  return keep;
}

/* ---------- CNN: classify one cropped hand ---------- */
async function classify(b) {
  const x = Math.floor(b.x1), y = Math.floor(b.y1);
  const w = Math.floor(b.x2) - x, h = Math.floor(b.y2) - y;
  if (w <= 0 || h <= 0) return null;
  cctx.drawImage(frame, x, y, w, h, 0, 0, CNN_SIZE, CNN_SIZE);
  const { data } = cctx.getImageData(0, 0, CNN_SIZE, CNN_SIZE);
  const n = CNN_SIZE * CNN_SIZE, f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++)
    f[c * n + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  const out = await cnn.run({ [cnn.inputNames[0]]: new ort.Tensor("float32", f, [1, 3, CNN_SIZE, CNN_SIZE]) });
  const logits = out[cnn.outputNames[0]].data;
  const max = Math.max(...logits);
  const exps = Array.from(logits, v => Math.exp(v - max));
  const sum = exps.reduce((a, v) => a + v, 0);
  let k = 0;
  exps.forEach((v, i) => { if (v > exps[k]) k = i; });
  return { label: CLASSES[k], conf: exps[k] / sum };
}

/* ---------- Detect + classify the current camera frame ---------- */
async function detect() {
  frame.width = video.videoWidth;
  frame.height = video.videoHeight;
  fctx.drawImage(video, 0, 0);
  const { tensor, scale, padX, padY } = letterbox(frame);
  const out = await yolo.run({ [yolo.inputNames[0]]: tensor });
  const boxes = decode(out[yolo.outputNames[0]], scale, padX, padY, frame.width, frame.height);
  const results = [];
  for (const b of boxes) {
    const r = await classify(b);
    if (r) results.push({ ...b, ...r });
  }
  return results;
}

/* ---------- Drawing ---------- */
function draw(results, showFrame) {
  overlay.width = frame.width;
  overlay.height = frame.height;
  if (showFrame) octx.drawImage(frame, 0, 0);
  const lw = Math.max(3, frame.width / 200);
  octx.lineWidth = lw;
  octx.strokeStyle = octx.fillStyle = "#00c853";
  octx.font = `600 ${Math.round(lw * 7)}px Inter, sans-serif`;
  for (const r of results) {
    octx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
    octx.fillText(`${r.label} ${(r.conf * 100).toFixed(1)}%`, r.x1, Math.max(r.y1 - 8, lw * 7));
  }
  resultEl.textContent = results.length
    ? results.map(r => `${r.label} (${(r.conf * 100).toFixed(1)}%)`).join(", ")
    : "No hand detected.";
}

/* ---------- Controls ---------- */
startBtn.addEventListener("click", async () => {
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } }, audio: false });
    await video.play();
    startBtn.disabled = true;
    snapBtn.disabled = liveBox.disabled = resumeBtn.disabled = false;
    statusEl.textContent = "Camera on.";
  } catch (e) {
    statusEl.textContent = "Camera blocked. Allow camera access in your browser and reload (HTTPS or localhost is required).";
  }
});

snapBtn.addEventListener("click", async () => {
  if (busy) return;
  liveBox.checked = false;
  busy = true;
  statusEl.textContent = "Detecting hand and classifying gesture…";
  try { draw(await detect(), true); statusEl.textContent = "Done."; }
  finally { busy = false; }
});

resumeBtn.addEventListener("click", () => {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  resultEl.textContent = "";
});

liveBox.addEventListener("change", () => { if (liveBox.checked) liveLoop(); });

async function liveLoop() {
  if (!liveBox.checked) return;
  if (!busy) {
    busy = true;
    try { draw(await detect(), false); } finally { busy = false; }
  }
  requestAnimationFrame(liveLoop);
}
})();