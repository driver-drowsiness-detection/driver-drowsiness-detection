# Switch from Windows to the original Jetson Nano

This plan targets the project’s original 4 GB Nano and the proposed CSI NoIR camera. All board results remain open. NVIDIA lists the original Nano in the [JetPack 4.6.6 release family](https://developer.nvidia.com/jetpack-sdk-466). Confirm the actual installed release before choosing dependencies. A working Windows wheel set gives no evidence that ARM packages exist for this board.

## 1. Bring the same model to the board

Extract the MARVEL runtime ZIP locally. Keep the folder structure. Start from the extracted directory. A full source checkout can produce the same kit with `python scripts/package_runtime.py dist/marvel.zip` once the models, metadata and evidence files are present. Do not transfer the virtual environments, recordings, private reports, training checkpoints or language model. Keep the existing board installation intact.

```bash
sha256sum -c SHA256SUMS
mkdir -p reports/local
cat /etc/os-release
uname -m
python3 -V
python3 scripts/jetson_check.py inventory | tee reports/local/board.json
```

The inventory prints board details, interpreter, OpenCV file, GStreamer support and module availability. A module being discoverable does not establish that it can load. The independent probes target Python 3.6 or newer. The full application targets Python 3.11.

## 2. Test each component independently

Run one camera owner at a time. Stop the native window with Ctrl+C before the Python probe. The existing project pipeline assumes CSI sensor zero.

```bash
gst-launch-1.0 -e nvarguscamerasrc sensor-id=0 ! nvvidconv ! 'video/x-raw,format=I420' ! xvimagesink sync=false
python3 scripts/jetson_camera_probe.py --no-display --max-frames 90
python3 scripts/jetson_check.py cnn
aplay -l
python3 scripts/jetson_check.py tone
```

| Check | Pass condition | First adjustment on failure |
| --- | --- | --- |
| Native camera | Stable preview with the intended sensor | Verify sensor selection and negotiated camera format on this board |
| Python camera | BGR frames with increasing IDs and read ages | Inspect the OpenCV path and GStreamer flag. Preserve system OpenCV. Pass the proven pipeline to the probe with `--pipeline` |
| CNN | Hash matches and the ramp logit passes absolute and relative tolerance 0.0001 | Verify the archive and OpenCV DNN support for this graph. Keep the original graph as reference |
| Tone | A short tone is actually audible from the intended speaker | Select the intended ALSA default output. Check the speaker and mixer. The adapter uses [aplay](https://manpages.ubuntu.com/manpages/jammy/en/man1/aplay.1.html) |

The RGB kit uses profile `phase1.c08667da`. The inference probe sends a synthetic tensor of shape 1 × 3 × 32 × 64 through the actual ONNX network. Expect a logit near 5.34667349. This bypasses landmarks and preprocessing. The tone test uses the same audio function as the runtime.

Preserve the camera's BGR output. The runtime converts each eye to RGB, resizes it to 64 by 32 and standardizes the channels individually. Do this exactly once. On a replacement inference backend keep float32 channels first. Read the preprocessing contract from `models/exports/rgb_v1.onnx.json`. A NoIR sensor under infrared light is a new image domain. Test it separately in daylight and with the intended illumination. Record disagreement and unknown counts before considering any model or threshold change. See [RGB transfer evidence](RGB_GENERALIZATION.md).

## 3. Establish a compatible interpreter

Use a separate interpreter that already has a compatible OpenCV build with GStreamer, MediaPipe Tasks, NumPy, Pillow and PyYAML. The repository has no verified Nano dependency lock. Avoid replacing system Python or installing the Windows lock. Substitute the actual executable for `python3.11` below. Run all full application checks through that same interpreter.

```bash
PY=python3.11
"$PY" scripts/jetson_check.py inventory
"$PY" -c "import cv2,numpy,yaml,PIL; from mediapipe.tasks.python import vision; print(cv2.__file__,vision.FaceLandmarker)"
"$PY" scripts/jetson_check.py cnn
"$PY" scripts/jetson_camera_probe.py --no-display --max-frames 90
```

If there is no compatible interpreter, keep the independent probe outputs. The blocker is the full landmark and capture stack. Continue the laptop demo. A port would require another compatible landmark backend implementing `detect_bgr` and `close` in `src/marvel/perception/detection.py`, with verified index mapping, pixel geometry and a new calibration. Running the eye classifier alone cannot replace face detection.

## 4. Adjust hardware settings and verify the whole path

```bash
cp -n configs/jetson-camera.yaml configs/local-nano.yaml
```

Edit the copy. Match `capture.source` to the proven pipeline, including `sensor-id`, resolution and caps when required. Keep BGR output and a one frame appsink. A USB camera instead uses `kind: camera` and an integer `source`. Set `driver_roi` to normalized left, top, right and bottom fractions. Measure brightness, blur and read age before changing quality limits. Slow samples beyond 0.25 seconds interrupt closure confirmation. Loosening that limit changes the experiment.

Use a local, authorized test image and a labelled video with increasing media timestamps. Set `FACE` and `CLIP` to their actual file paths. The kit contains neither. Use fresh log names.

```bash
CFG=configs/local-nano.yaml
"$PY" scripts/monitor.py --config "$CFG" --image "$FACE" --silent --headless --output reports/local/still.jsonl
"$PY" scripts/monitor.py --config "$CFG" --video "$CLIP" --silent --headless --output reports/local/video.jsonl
"$PY" scripts/monitor.py --config "$CFG" --ear-only --seconds 30 --headless --silent --output reports/local/geometry.jsonl
"$PY" scripts/monitor.py --config "$CFG" --mode ear --seconds 600 --headless --output reports/local/combined.jsonl
"$PY" scripts/profile_runtime.py reports/local/combined.jsonl reports/local/combined.json
"$PY" scripts/timeline.py reports/local/combined.jsonl reports/local/combined.svg
```

The combined run computes all three histories and routes only EAR events to sound. For stationary routing tests repeat with `--mode cnn` and `--mode fusion` and different filenames. For a window remove `--headless`. Keep Windows voice off. Capture resource usage in another terminal with `tegrastats --interval 1000` if available. Check the board’s cooling setup before a sustained run.

Use `"$PY" scripts/check_marvel.py` with the full interpreter for the silent model and timer probes. For a decision comparison, use the same private, authorized source and identical prediction settings on both computers. Preserve the two logs locally. Run the following on one machine with both logs available.

```bash
"$PY" scripts/compare_replays.py reports/local/laptop.jsonl reports/local/video.jsonl reports/local/parity.json
```

This checks source identity, timing, configuration, bilateral observations, controller states, active alarms and event kinds across all three modes. A mismatch returns a failing exit code. Inspect the first differing frame in the JSON. Log paths, selected sound source and playback speed may differ. Compare raw eye scores separately. A matching replay says nothing about actual NoIR footage, capture latency or speaker output.

## 5. Record the outcome

| Item | Record on the board |
| --- | --- |
| Device | Board revision, OS, JetPack, cooling, power configuration, camera and speaker |
| Software | Python and OpenCV paths, versions, GStreamer flag, MediaPipe import result |
| Equivalence | Bundle ID, graph hash, ramp logit, same image eye scores and same video event times on each platform |
| Throughput | Frames processed, p50 and p95 decision age, peak memory, temperature, stalls and unknown rate |
| Behavior | Audio heard, no repeated closure alarm until recovery, missing faces marked unknown, camera reopens |
| Accuracy | Repeat calibration and independent event annotation under the actual NoIR conditions |

The provisional laptop budget is p95 below 500 ms after camera read completion. Report board misses openly. Benchmark the unchanged CPU path first. Compare a later optimized backend against the exact same inputs before switching. No board result or TensorRT engine is included.
