// Yoga pose classifier, in the browser.
// 1. MediaPipe Pose Landmarker finds 33 body landmarks in each frame.
// 2. The frame is re-rendered the way the training images were made: red/blue channels swapped
//    (the training frames were saved RGB<->BGR), green skeleton lines, joint circles.
// 3. That image, resized to 224x224 and scaled to 0..1, goes to the MobileNetV2 classifier (TFLite).
import { PoseLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

const CLASSES = [
  { id: 'natrajasana', name: 'Natarajasana', en: 'Dancer pose' },
  { id: 'utkatasana', name: 'Utkatasana', en: 'Chair pose' },
  { id: 'vrikshasana', name: 'Vrikshasana', en: 'Tree pose' },
];
// Same connections the training images were drawn with (app.py, POSE_LANDMARK_CONNECTIONS).
const LINKS = [[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],
  [11,13],[13,15],[15,17],[17,19],[19,15],[15,21],[12,14],[14,16],[16,18],[18,20],[20,16],[16,22],
  [11,12],[12,24],[24,23],[23,11],[23,25],[25,27],[27,29],[29,31],[24,26],[26,28],[28,30],[30,32]];

const $ = id => document.getElementById(id);
const view = $('view'), vctx = view.getContext('2d');
const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });
const small = $('input224'), sctx = small.getContext('2d', { willReadFrequently: true });
const msg = $('msg');

let pose, clf, source = null, mode = null, raf = null, lastT = -1, lastCls = 0;
const history = [];

// Probability bars
$('bars').innerHTML = CLASSES.map((c, i) =>
  `<div class="bar" id="b${i}"><div class="row"><span>${c.name} <span style="color:var(--muted)">· ${c.en}</span></span><b id="p${i}">0%</b></div><div class="track"><div class="fill" id="f${i}"></div></div></div>`).join('');

async function init() {
  const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  pose = await PoseLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
      delegate: 'GPU',
    },
    runningMode: 'VIDEO', numPoses: 1,
  });
  tflite.setWasmPath('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/wasm/');
  clf = await tflite.loadTFLiteModel('model/yoga_pose.tflite');
  msg.textContent = 'Ready. Start the sample video, your webcam, or upload a photo.';
  $('btnSample').disabled = false; $('btnCam').disabled = false;
}

// Render a frame like the training data, then draw the skeleton on it.
function renderTrainingStyle(img, w, h, lms) {
  const scale = Math.min(1, 720 / Math.max(w, h));
  const W = Math.round(w * scale), H = Math.round(h * scale);
  work.width = W; work.height = H;
  wctx.drawImage(img, 0, 0, W, H);
  const d = wctx.getImageData(0, 0, W, H), p = d.data;
  for (let i = 0; i < p.length; i += 4) { const r = p[i]; p[i] = p[i + 2]; p[i + 2] = r; }
  wctx.putImageData(d, 0, 0);
  if (lms) {
    wctx.lineWidth = 2; wctx.strokeStyle = 'rgb(0,255,0)';
    for (const [a, b] of LINKS) {
      wctx.beginPath(); wctx.moveTo(lms[a].x * W, lms[a].y * H); wctx.lineTo(lms[b].x * W, lms[b].y * H); wctx.stroke();
    }
    wctx.strokeStyle = 'rgb(0,0,255)';
    for (const l of lms) { wctx.beginPath(); wctx.arc(l.x * W, l.y * H, 4, 0, 6.283); wctx.stroke(); }
  }
  return work;
}

// Display: the original frame with a clean skeleton overlay.
function drawView(img, w, h, lms) {
  const s = Math.min(view.width / w, view.height / h), dw = w * s, dh = h * s;
  const ox = (view.width - dw) / 2, oy = (view.height - dh) / 2;
  vctx.fillStyle = '#000'; vctx.fillRect(0, 0, view.width, view.height);
  vctx.drawImage(img, ox, oy, dw, dh);
  if (!lms) return;
  vctx.lineWidth = 3; vctx.strokeStyle = '#22c55e'; vctx.lineCap = 'round';
  for (const [a, b] of LINKS.slice(9)) {
    vctx.beginPath(); vctx.moveTo(ox + lms[a].x * dw, oy + lms[a].y * dh); vctx.lineTo(ox + lms[b].x * dw, oy + lms[b].y * dh); vctx.stroke();
  }
  vctx.fillStyle = '#fff';
  for (const l of lms.slice(11)) { vctx.beginPath(); vctx.arc(ox + l.x * dw, oy + l.y * dh, 4, 0, 6.283); vctx.fill(); }
}

function classify(canvas) {
  const t0 = performance.now();
  sctx.drawImage(canvas, 0, 0, 224, 224);
  const probs = tf.tidy(() => {
    const x = tf.expandDims(tf.div(tf.cast(tf.browser.fromPixels(small), 'float32'), 255), 0);
    return clf.predict(x).dataSync();
  });
  $('tCls').textContent = (performance.now() - t0).toFixed(0) + ' ms';
  return Array.from(probs);
}

function show(probs, hasPerson) {
  if (!hasPerson) {
    $('top').innerHTML = 'No person found<small>Step back so your whole body is in view.</small>';
    CLASSES.forEach((_, i) => { $('f' + i).style.width = '0%'; $('p' + i).textContent = '–'; $('b' + i).classList.remove('best'); });
    return;
  }
  const best = probs.indexOf(Math.max(...probs));
  $('top').innerHTML = `${CLASSES[best].name}<small>${CLASSES[best].en} · ${(probs[best] * 100).toFixed(0)}% confidence</small>`;
  probs.forEach((p, i) => {
    $('f' + i).style.width = (p * 100).toFixed(1) + '%';
    $('p' + i).textContent = (p * 100).toFixed(0) + '%';
    $('b' + i).classList.toggle('best', i === best);
  });
}

function processFrame(img, w, h, ts, still) {
  const t0 = performance.now();
  const res = still ? pose.detectForVideo(img, ts) : pose.detectForVideo(img, ts);
  $('tPose').textContent = (performance.now() - t0).toFixed(0) + ' ms';
  const lms = res.landmarks && res.landmarks[0];
  drawView(img, w, h, lms);
  if (!lms) { history.length = 0; show(null, false); return; }
  const probs = classify(renderTrainingStyle(img, w, h, lms));
  history.push(probs); if (history.length > 6) history.shift();
  const avg = probs.map((_, i) => history.reduce((s, p) => s + p[i], 0) / history.length);
  show(still ? probs : avg, true);
}

function loop() {
  if (!source || source.paused || source.ended) { raf = null; return; }
  const now = performance.now();
  if (source.currentTime !== lastT && now - lastCls > 120) {
    lastT = source.currentTime; lastCls = now;
    processFrame(source, source.videoWidth, source.videoHeight, now, false);
  }
  raf = requestAnimationFrame(loop);
}

function stop() {
  if (source && source.srcObject) source.srcObject.getTracks().forEach(t => t.stop());
  if (source) source.pause();
  source = null; mode = null;
  $('btnSample').classList.remove('on'); $('btnCam').classList.remove('on');
}

function startVideo(el, kind) {
  source = el; mode = kind; history.length = 0;
  $(kind === 'cam' ? 'btnCam' : 'btnSample').classList.add('on');
  msg.style.display = 'none';
  el.play().then(() => { if (!raf) raf = requestAnimationFrame(loop); });
}

$('btnSample').onclick = () => {
  const was = mode; stop(); if (was === 'sample') return;
  const v = document.createElement('video');
  v.src = 'sample.mp4'; v.muted = true; v.loop = true; v.playsInline = true; v.crossOrigin = 'anonymous';
  startVideo(v, 'sample');
};

$('btnCam').onclick = async () => {
  const was = mode; stop(); if (was === 'cam') return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 600 }, audio: false });
    const v = document.createElement('video');
    v.srcObject = stream; v.muted = true; v.playsInline = true;
    startVideo(v, 'cam');
  } catch (e) {
    msg.style.display = ''; msg.textContent = 'Camera unavailable: ' + e.message;
  }
};

$('file').onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  stop();
  const img = new Image();
  img.onload = () => { msg.style.display = 'none'; history.length = 0; processFrame(img, img.naturalWidth, img.naturalHeight, performance.now(), true); URL.revokeObjectURL(img.src); };
  img.src = URL.createObjectURL(f);
  e.target.value = '';
};

init().catch(e => { msg.textContent = 'Could not load the models: ' + e.message; console.error(e); });
