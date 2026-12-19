#!/usr/bin/env bash
# Launch only the passive H65 viewer and a depth estimator. No serial control.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=250000
export PYTHONPATH="$PWD" QT_QPA_PLATFORM=wayland QT_WAYLAND_DISABLE_WINDOWDECORATION=1
ulimit -c 0
models=${2:-models}
mode=${1:-}
if [[ -z "$mode" ]]; then
    mode=live
    if [[ -s "$models/midas-384x288-q8k1.vqf" ]]; then mode=native; fi
    if [[ -s "$models/midas-512x384-q8k1.vqf" ]]; then mode=quality; fi
    if [[ -s "$models/dav2-616-q8.vqf" && "$mode" == live ]]; then mode=dav2; fi
fi
export OMP_DYNAMIC=FALSE
case "$mode" in
 dav2|dav2-448)
     width=616
     if [[ "$mode" == dav2-448 ]]; then width=448;fi
     model=dav2-$width-q8.vqf
     export K1_DEPTH_PAIRED=1
     export KESTREL_DAV2_ATTN=${KESTREL_DAV2_ATTN:-0}
     [[ "$KESTREL_DAV2_ATTN" =~ ^[012]$ ]] || { echo "Invalid attention mode" >&2;exit 1; }
     [[ -s "$models/libkestrel_dav2.so" ]] || { echo "Missing DA V2 library" >&2;exit 1; }
     args=(--kind dav2 --provider kestrel --require-ime --library "$models/libkestrel_dav2.so") ;;
 quality|sensor|hybrid|realtime|native|native256)
     res=384x288
     if [[ "$mode" == quality ]]; then res=512x384;fi
     if [[ "$mode" == sensor ]]; then res=640x480;fi
     if [[ "$mode" != hybrid ]];then export K1_DEPTH_PAIRED=1;fi
     if [[ "$mode" == realtime || "$mode" == hybrid ]]; then res=128x96;fi
     if [[ "$mode" == native256 ]]; then res=256x192;fi
     model=midas-$res-q8k1.vqf
     args=(--kind midas --provider kestrel --require-ime --library "$models/libkestrel_depth.so")
     [[ -s "$models/libkestrel_depth.so" ]] || { echo "Missing native library" >&2;exit 1; } ;;
 fp32) model=midas-384x288-f32.vqf; args=(--kind midas --provider kestrel --library "$models/libkestrel_depth.so") ;;
 live)     model=midas-384x288-ep.onnx; args=(--kind midas --provider ep) ;;
 medium)   model=midas-256x192-ep.onnx; args=(--kind midas --provider ep) ;;
 detail)   model=depth.onnx; args=(--kind dav2 --width 616 --provider cpu) ;;
 balanced) model=depth.onnx; args=(--kind dav2 --width 392 --provider cpu) ;;
 speed)    model=fastdepth_192x160.onnx; args=(--kind fastdepth --provider ep) ;;
 *) echo "Usage: bash tools/depth_start.sh [dav2|dav2-448|quality|sensor|hybrid|realtime|native|native256|fp32|live|medium|detail|balanced|speed] [model-directory]" >&2;exit 2;;
esac
[[ -f "$models/$model" ]] || { echo "Missing $models/$model" >&2;exit 1; }
: "${XDG_RUNTIME_DIR:?Run from the K1 desktop terminal}"
mkdir -p runs/field
exec 9>"$XDG_RUNTIME_DIR/k1-depth-$UID.lock"
flock -n 9 || { echo 'Depth session already open' >&2; exit 1; }
ram=runs/field/ram
if [[ ! -e "$ram" ]];then
    fresh=$(mktemp -d "$XDG_RUNTIME_DIR/kestrel.XXXXXXXX")
    ln -sfn "$fresh" "$ram"
fi
[[ -L "$ram" && -d "$ram" && -O "$ram" && "$(realpath "$ram")" == "$XDG_RUNTIME_DIR"/kestrel.* ]] || exit 1
camera=${K1_CAMERA:-/dev/v4l/by-id/usb-H65_USB_CAMERA_H65_USB_CAMERA-video-index0}
if [[ ! -f runs/fixed.json ]];then
  python3 -c 'import json,sys; json.dump(dict(camera=sys.argv[1],rotate=True,motion_enabled=False),open("runs/fixed.json","x"))' "$camera"
fi
camera=$(python3 -c 'import json; cfg=json.load(open("runs/fixed.json")); assert cfg["motion_enabled"] is False; print(cfg["camera"])')
[[ -c "$camera" ]] || { echo "Cannot find $camera" >&2;exit 1; }
if fuser "$camera" 2>/dev/null;then echo 'Camera already in use' >&2;exit 1;fi
if pgrep -f '^python3 -u -m k1_gimbal.fast_depth ' >/dev/null;then echo 'Depth worker already running' >&2; exit 1;fi
rm -f "$ram/stop-depth"
gui= worker=
cleanup() {
    trap - EXIT INT TERM
    for pid in "$worker" "$gui"; do
        if [[ -n "$pid" ]];then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true;fi
    done
    rm -f runs/scene.pid runs/fast-depth.pid
}
trap cleanup EXIT
trap 'exit 0' TERM INT
touch "$ram/launch"
gui_prefix=()
if [[ "$mode" == realtime || "$mode" == hybrid ]];then
    export K1_DEPTH_CACHE=1
    gui_prefix=(taskset -c 4-7)
    args+=(--frame-cache)
fi
warmup=0
if [[ "$mode" == hybrid ]];then
    high="$models/midas-384x288-q8k1.vqf"
    update="$models/midas-384x288-f32.vqf"
    [[ -s "$high" && -s "$update" ]] || { echo "Missing reference weights" >&2;exit 1; }
    args+=(--anchor "$high" --refresh-model "$update")
    warmup=3
fi
if [[ -n "${K1_DEPTH_REPORT:-}" ]];then
    [[ ! -e "$K1_DEPTH_REPORT" ]] || { echo 'Recording directory exists' >&2;exit 1; }
    args+=(--out "$K1_DEPTH_REPORT" --seconds 65 --continue-live)
    warmup=4
fi
"${gui_prefix[@]}" python3 -u tools/scene_hdmi.py >runs/scene.log 2>&1 &
gui=$!
echo "$gui" >runs/scene.pid
for i in {1..180};do
    kill -0 "$gui" 2>/dev/null || { tail runs/scene.log >&2; exit 1; }
    [[ "$ram/scene-stats.json" -nt "$ram/launch" ]] && break
    sleep .1
done
[[ "$ram/scene-stats.json" -nt "$ram/launch" ]] || { echo 'No fresh frame' >&2;exit 1; }
taskset -c 0-3 python3 -u -m k1_gimbal.fast_depth "$models/$model" "${args[@]}" --threads 4 --warmup "$warmup" >runs/fast-depth.log 2>&1 &
worker=$!
echo "$worker" >runs/fast-depth.pid
echo "HDMI $gui / $model $worker"
wait -n "$gui" "$worker" || { tail runs/fast-depth.log runs/scene.log >&2;exit 1; }
