const S_FLIP = new THREE.Matrix4().makeScale(1, -1, -1);
const ACCENT = 0x8cd68c, GT_COL = 0xecedf0;

let renderer, scene, camera, controls, root;
let relief = null, objPred = null, pathLine = null;
let meta = null, playing = false, tPos = 0, lastT = 0, camHome = null;

function el(id) { return document.getElementById(id); }

function initGL(canvas) {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false,
                                       logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputEncoding = THREE.sRGBEncoding;
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0c0e);
  root = new THREE.Group();
  scene.add(root);
  scene.add(new THREE.AmbientLight(0xffffff, 0.85));
  const d = new THREE.DirectionalLight(0xffffff, 0.9);
  d.position.set(0.3, 0.4, 1.0);
  scene.add(d);

  camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.05, 60);
  camera.userData.zoomIn = 1.28;
  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.keyPanSpeed = 14;
  controls.listenToKeyEvents(window);
  addEventListener('resize', resize);
}

function resize() {
  const c = renderer.domElement, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== w || c.height !== h) {
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
}

function buildRelief(img, m, tex) {
  const cv = document.createElement('canvas');
  cv.width = m.depth.w; cv.height = m.depth.h;
  const cx = cv.getContext('2d', { willReadFrequently: true });
  cx.drawImage(img, 0, 0);
  const px = cx.getImageData(0, 0, cv.width, cv.height).data;
  const W = m.depth.w, H = m.depth.h;
  const [fx, fy, ppx, ppy] = m.K;
  const lo = m.depth.lo, span = m.depth.hi - m.depth.lo;

  const pos = new Float32Array(W * H * 3), uv = new Float32Array(W * H * 2);
  const Z = new Float32Array(W * H);
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    const o = i * 4;
    const z = lo + ((px[o] << 8) | px[o + 1]) / 65535 * span;
    Z[i] = z;
    pos[i * 3] = (x - ppx) / fx * z;
    pos[i * 3 + 1] = -((y - ppy) / fy * z);
    pos[i * 3 + 2] = -z;
    uv[i * 2] = x / (W - 1); uv[i * 2 + 1] = 1 - y / (H - 1);
  }
  const idx = [];
  const k = m.edge_k;
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const a = y * W + x, b = a + 1, c = a + W, d = c + 1;
    for (const tri of [[a, c, b], [b, c, d]]) {
      const z0 = Z[tri[0]], z1 = Z[tri[1]], z2 = Z[tri[2]];
      const mx = Math.max(z0, z1, z2), mn = Math.min(z0, z1, z2);
      if (mn > 1e-4 && (mx - mn) < k * ((z0 + z1 + z2) / 3)) idx.push(tri[0], tri[1], tri[2]);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide }));
}

function poseToGL(p) {

  const M = new THREE.Matrix4();
  M.set(p[0][0], p[0][1], p[0][2], p[0][3],
        p[1][0], p[1][1], p[1][2], p[1][3],
        p[2][0], p[2][1], p[2][2], p[2][3],
        0, 0, 0, 1);
  return M.premultiply(S_FLIP);
}

function resetCam() {
  if (!camHome) return;

  const fovY = 2 * Math.atan(meta.depth.h / (2 * meta.K[1] * camera.userData.zoomIn))
               * 180 / Math.PI;
  camera.fov = fovY;
  camera.updateProjectionMatrix();
  camera.position.set(0, 0, 0);
  controls.target.copy(camHome);
  camera.lookAt(camHome);
  controls.update();
}

function clearScene() {
  while (root.children.length) root.remove(root.children[0]);
  relief = objPred = pathLine = null;
}

async function loadClip(key) {
  el('status').textContent = 'loading…';
  document.querySelectorAll('#pager .pnum').forEach(
    b => b.classList.toggle('on', b.dataset.key === key));
  const base = 'data/' + key;
  el('orig').src = base + '/orig.jpg';

  meta = await (await fetch(base + '/meta.json?_=' + Date.now())).json();
  clearScene();

  const texL = new THREE.TextureLoader();
  const tex = await new Promise(r => texL.load(base + '/scene.jpg', t => {
    t.encoding = THREE.sRGBEncoding; t.flipY = true; r(t);
  }));
  const dimg = await new Promise(r => { const i = new Image(); i.onload = () => r(i); i.src = base + '/depth.png'; });
  relief = buildRelief(dimg, meta, tex);
  root.add(relief);

  const gltf = await new Promise((res, rej) =>
    new THREE.GLTFLoader().load(base + '/object.glb', res, undefined, rej));
  const src = gltf.scene;

  const matP = new THREE.MeshBasicMaterial({ vertexColors: true });
  objPred = src.clone(true);
  objPred.traverse(o => { if (o.isMesh) o.material = matP; });
  root.add(objPred);

  const pts = meta.poses.map(p => new THREE.Vector3(p[0][3], -p[1][3], -p[2][3]));
  pathLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: ACCENT, linewidth: 2 }));
  root.add(pathLine);

  camHome = pts.reduce((a, p) => a.add(p), new THREE.Vector3()).multiplyScalar(1 / pts.length);
  resetCam();

  el('meta').innerHTML = '';
  el('instr').textContent = meta.instruction ? '\u201c' + meta.instruction + '\u201d' : '';
  el('t').max = meta.poses.length - 1;
  setT(0);
  el('status').textContent = '';
}

function setMat(o, M) {

  o.matrixAutoUpdate = false;
  o.matrix.copy(M);
  o.matrix.decompose(o.position, o.quaternion, o.scale);
  o.matrixWorldNeedsUpdate = true;
}

function setT(t) {
  if (!meta) return;
  tPos = t;
  const i = Math.round(t);
  el('t').value = t;
  el('tlab').textContent = `${i} / ${meta.poses.length - 1}`;
  setMat(objPred, poseToGL(meta.poses[i]));
  if (pathLine) pathLine.geometry.setDrawRange(0, i + 1);
}

function tick(now) {
  requestAnimationFrame(tick);
  resize();
  if (playing && meta) {
    const dt = (now - lastT) / 1000; lastT = now;
    tPos += dt * 3.2;
    if (tPos > meta.poses.length - 1) tPos = 0;
    setT(tPos);
  } else lastT = now;
  controls.update();
  renderer.render(scene, camera);
}

async function boot() {
  initGL(el('gl'));
  const idx = await (await fetch('data/index.json')).json();

  const GROUPS = [['域内', 'MOVE'], ['泛化', 'Generalization']];
  const pager = el('pager');
  for (const [kind, label] of GROUPS) {
    const items = idx.filter(x => (x.kind === '泛化' ? '泛化' : '域内') === kind);
    if (!items.length) continue;
    const g = document.createElement('div'); g.className = 'pgroup';
    const l = document.createElement('span'); l.className = 'plabel'; l.textContent = label;
    const nums = document.createElement('div'); nums.className = 'pnums';
    items.forEach((x, i) => {
      const b = document.createElement('button');
      b.className = 'pnum'; b.textContent = i + 1; b.dataset.key = x.key;

      b.title = x.object || x.clip;
      b.onclick = () => loadClip(x.key);
      nums.appendChild(b);
    });
    g.appendChild(l); g.appendChild(nums); pager.appendChild(g);
  }
  el('t').oninput = e => { playing = false; el('play').textContent = '▶'; setT(+e.target.value); };
  el('play').onclick = () => {
    playing = !playing; el('play').textContent = playing ? '❚❚' : '▶'; lastT = performance.now();
  };
  el('reset').onclick = resetCam;

  el('origbtn').onclick = () => {
    const on = el('origbox').classList.toggle('on');
    el('origbtn').style.display = on ? 'none' : '';
  };
  el('origbox').onclick = () => { el('origbox').classList.remove('on');
                                  el('origbtn').style.display = ''; };
  await loadClip(idx[0].key);
  requestAnimationFrame(tick);
}
boot();
