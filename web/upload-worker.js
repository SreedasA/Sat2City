// Runs the height model on an uploaded image, inside the visitor's browser. The image is never sent anywhere.
//
// In:  { file, gsd }   gsd in metres per pixel; may be left out for a georeferenced GeoTIFF
// Out: { progress }, then { geojson, image } or { error }

import { resize, toFeatures, pixelToLonLat } from "./buildings.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const GEOTIFF = "https://cdn.jsdelivr.net/npm/geotiff@3.0.5/+esm";
const TRAINED_GSD = 0.3, WINDOW = 518, OVERLAP = 128;
const MAX_SIDE = 1536;                 // pixels after resizing, about 460 m on the ground
const MIN_HEIGHT = 2.5, MIN_AREA = 10;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const DEFAULT_ORIGIN = [-81.6581, 30.327];   // Jacksonville, for images that don't say where they are

const progress = text => postMessage({ progress: text });

async function download(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not download the model (${r.status})`);
  const total = +r.headers.get("content-length"), parts = [], reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return new Uint8Array(await new Blob(parts).arrayBuffer());
    parts.push(value);
    got += value.length;
    progress(`Downloading the model… ${total ? `${Math.min(100, Math.round(100 * got / total))}%` : `${Math.round(got / 1e6)} MB`}`);
  }
}

async function createModel(useGpu) {
  const ort = await import(`${ORT}ort.webgpu.min.mjs`);
  ort.env.wasm.wasmPaths = ORT;
  const weights = await download(`model/height_518_${useGpu ? "fp16" : "int8"}.onnx`);
  progress("Starting the model…");
  const session = await ort.InferenceSession.create(weights, { executionProviders: [useGpu ? "webgpu" : "wasm"] });
  const run = async input => {
    const tensor = useGpu ? new ort.Tensor("float16", Float16Array.from(input), [1, 3, WINDOW, WINDOW])
                          : new ort.Tensor("float32", input, [1, 3, WINDOW, WINDOW]);
    const { height } = await session.run({ pixel_values: tensor });
    return height.getData();
  };
  await run(new Float32Array(3 * WINDOW * WINDOW));   // fails here, not halfway, if the GPU can't do it
  return { run, device: useGpu ? "GPU" : "CPU" };
}

async function pickModel() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if (adapter?.features.has("shader-f16") && typeof Float16Array !== "undefined") {
    try { return await createModel(true); } catch (e) { console.warn("WebGPU failed, using the CPU", e); }
  }
  return createModel(false);
}

let model;
const getModel = () => model ??= pickModel().catch(e => { model = undefined; throw e; });

// Pixel size in metres and rough position of the top-left corner, from the GeoTIFF tags.
function georeference(tiff) {
  const keys = tiff.getGeoKeys();
  if (!keys?.GTModelTypeGeoKey) return {};
  const [resX, resY] = tiff.getResolution().map(Math.abs), [x, y] = tiff.getOrigin();
  if (keys.GTModelTypeGeoKey === 2)
    return { gsd: resY * 111320 * Math.sqrt(Math.cos(y * Math.PI / 180)), origin: [x, y] };
  const unit = { 9002: 0.3048, 9003: 1200 / 3937 }[keys.ProjLinearUnitsGeoKey] ?? 1;
  const gsd = Math.sqrt(resX * resY) * unit, epsg = keys.ProjectedCSTypeGeoKey;
  const north = epsg > 32600 && epsg <= 32660, south = epsg > 32700 && epsg <= 32760;
  if (!north && !south) return { gsd };
  // UTM: close enough for the sun angle, which is all the position is used for.
  const lat = (south ? y - 1e7 : y) / 110600;
  const lon = (epsg % 100) * 6 - 183 + (x - 5e5) / (111320 * Math.cos(lat * Math.PI / 180));
  return { gsd, origin: [lon, lat] };
}

// The middle `side` x `side` pixels, or everything if the image is smaller.
function centre(width, height, side) {
  const w = Math.min(width, side), h = Math.min(height, side);
  return { x: (width - w) >> 1, y: (height - h) >> 1, w, h, cropped: w < width || h < height };
}

function checkGsd(gsd) {
  if (!gsd) throw new Error("this image doesn't say how large its pixels are. Enter the pixel size in metres.");
  if (gsd < 0.05 || gsd > 2) throw new Error(`a pixel size of ${+gsd.toPrecision(3)} m won't work. The model needs detailed imagery, 0.05 to 2 m.`);
  return Math.max(1, Math.floor(MAX_SIDE * TRAINED_GSD / gsd));
}

async function readTiff(file, typedGsd) {
  const { fromBlob } = await import(GEOTIFF);
  const tiff = await fromBlob(file).then(t => t.getImage()).catch(() => { throw new Error("the file isn't a readable GeoTIFF."); });
  const geo = georeference(tiff), gsd = typedGsd || geo.gsd;
  const box = centre(tiff.getWidth(), tiff.getHeight(), checkGsd(gsd));
  if (tiff.getSamplesPerPixel() < 3) throw new Error("the image needs red, green and blue bands.");
  let rgb = await tiff.readRasters({ window: [box.x, box.y, box.x + box.w, box.y + box.h], samples: [0, 1, 2], interleave: true });
  if (!(rgb instanceof Uint8Array)) {   // 11 or 16 bit: stretch between the 1st and 99th percentile
    const sorted = Float32Array.from(rgb).sort();
    const lo = sorted[Math.floor(0.01 * sorted.length)], hi = sorted[Math.floor(0.99 * sorted.length)];
    rgb = Uint8ClampedArray.from(rgb, v => (v - lo) / Math.max(hi - lo, 1e-6) * 255);
  }
  return { rgb, gsd, origin: geo.origin, ...box };
}

async function readPicture(file, gsd) {
  const side = checkGsd(gsd);
  const bitmap = await createImageBitmap(file).catch(() => { throw new Error("the file isn't an image this browser can open."); });
  const box = centre(bitmap.width, bitmap.height, side);
  const ctx = new OffscreenCanvas(box.w, box.h).getContext("2d");
  ctx.drawImage(bitmap, -box.x, -box.y);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, box.w, box.h).data, rgb = new Uint8Array(box.w * box.h * 3);
  for (let i = 0; i < box.w * box.h; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = rgba[i * 4 + c];
  return { rgb, gsd, ...box };
}

function windowStarts(length) {
  const last = Math.max(length - WINDOW, 0), starts = [];
  for (let s = 0; s < last; s += WINDOW - OVERLAP) starts.push(s);
  return [...starts, last];
}

// Same as predict_large in src/sat2city/infer.py: overlapping windows, blended so seams don't show.
async function predict(run, rgb, w, h) {
  const mirror = (i, n) => { i %= 2 * n; return i < n ? i : 2 * n - 1 - i; };
  const ramp = i => Math.min(i + 1, WINDOW - i, OVERLAP) / OVERLAP;
  const sum = new Float32Array(w * h), weight = new Float32Array(w * h);
  const ys = windowStarts(h), xs = windowStarts(w), count = ys.length * xs.length;
  let done = 0;
  for (const y0 of ys) for (const x0 of xs) {
    progress(`Predicting heights… ${Math.round(100 * done++ / count)}%`);
    const input = new Float32Array(3 * WINDOW * WINDOW);
    for (let y = 0; y < WINDOW; y++) for (let x = 0; x < WINDOW; x++) {
      const p = 3 * (mirror(y0 + y, h) * w + mirror(x0 + x, w));
      for (let c = 0; c < 3; c++) input[(c * WINDOW + y) * WINDOW + x] = (rgb[p + c] / 255 - MEAN[c]) / STD[c];
    }
    const heights = await run(input);
    for (let y = 0; y < Math.min(WINDOW, h); y++) for (let x = 0; x < Math.min(WINDOW, w); x++) {
      const k = Math.min(ramp(y), ramp(x)), p = (y0 + y) * w + x0 + x;
      sum[p] += k * heights[y * WINDOW + x];
      weight[p] += k;
    }
  }
  return sum.map((v, i) => v / weight[i]);
}

function toPng(rgb, w, h) {
  // Cesium smears the outermost pixels across the globe, so make them transparent. The odd canvas
  // size matters: Cesium builds mipmaps for power-of-two images, and those blur the border away.
  const canvas = new OffscreenCanvas(w | 1, h | 1), ctx = canvas.getContext("2d");
  const picture = ctx.createImageData(w, h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    for (let c = 0; c < 3; c++) picture.data[4 * i + c] = rgb[3 * i + c];
    picture.data[4 * i + 3] = 255;
  }
  ctx.putImageData(picture, 0, 0);
  return canvas.convertToBlob();
}

async function handle({ file, gsd: typedGsd }) {
  progress("Reading the image…");
  const image = await (/\.tiff?$/i.test(file.name) ? readTiff : readPicture)(file, typedGsd);
  const scale = image.gsd / TRAINED_GSD;
  const w = Math.max(14, Math.round(image.w * scale)), h = Math.max(14, Math.round(image.h * scale));
  const rgb = Uint8ClampedArray.from(resize(image.rgb, image.w, image.h, 3, w, h));

  const { run, device } = await getModel();
  const start = performance.now();
  const height = await predict(run, rgb, w, h);
  const seconds = (performance.now() - start) / 1000;

  const origin = image.origin ?? DEFAULT_ORIGIN;
  const features = toFeatures(height, w, h, { gsd: TRAINED_GSD, origin, minHeight: MIN_HEIGHT, minArea: MIN_AREA });
  const [east, south] = pixelToLonLat(w, h, origin, TRAINED_GSD);
  const metadata = { footprints: "from heights", bounds: [origin[0], south, east, origin[1]], buildings: features.length,
                     gsd: image.gsd, cropped: image.cropped, device, seconds };
  postMessage({ geojson: { type: "FeatureCollection", features, metadata }, image: await toPng(rgb, w, h) });
}

onmessage = e => handle(e.data).catch(err => postMessage({ error: err.message }));
