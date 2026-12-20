# Cutaway

Turn videos into GIFs and short MP4s, and cut out as much of the background as you like. It runs entirely in the browser, so videos never leave the device.

There is no build step. The page is `index.html`, `style.css`, `app.js`, `matte-worker.js` (the cutout AI) and `track.js` (makes brush marks follow movement).

## Other people's work in here

| Files | From | Licence |
| --- | --- | --- |
| `models/rvm.onnx` | [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) | GPL-3.0 |
| `models/isnet.part*` | [IS-Net / DIS](https://github.com/xuebinqin/DIS), as converted by [rembg](https://github.com/danielgatis/rembg) | Apache-2.0 |
| `vendor/ort*` | [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) | MIT |
| `vendor/mediabunny.min.mjs` | [Mediabunny](https://github.com/Vanilagy/mediabunny) | MPL-2.0 |
| `vendor/gifenc.esm.js` | [gifenc](https://github.com/mattdesl/gifenc) | MIT |

Licence texts are in `licenses/`. The object model is split into parts because GitHub limits files to 100 MB.
