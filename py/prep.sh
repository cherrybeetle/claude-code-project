#!/bin/bash
# Make the working copies of the five source clips that every other script reads (work/c<name>.mkv):
# upright, constant 30 fps, intra-only, no audio. The four HDR (HLG) clips are tone-mapped to SDR BT.709;
# IMG_9274 is already SDR.
# usage: bash py/prep.sh <folder with the source clips> [output folder, default: work]
set -e
SRC="$1"; OUT="${2:-work}"
[ -d "$SRC" ] || { echo "usage: bash py/prep.sh <folder with the source clips> [output folder]" >&2; exit 1; }
mkdir -p "$OUT" out preview audio
TM="zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv444p"
ENC="-c:v libx264 -qp 6 -g 1 -preset veryfast -an -fps_mode cfr -r 30"
clip() { # path of the clip whose file name contains IMG_<number>
  local f
  f=$(ls "$SRC"/*IMG_"$1".* 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "IMG_$1 not found in $SRC" >&2; return 1; }
  echo "$f"
}
f9272=$(clip 9272); f9274=$(clip 9274); f9275=$(clip 9275); f9278=$(clip 9278); f9283=$(clip 9283)
ffmpeg -v error -y -i "$f9272" -vf "$TM" $ENC "$OUT/c9272.mkv" & p1=$!
ffmpeg -v error -y -i "$f9275" -vf "$TM" $ENC "$OUT/c9275.mkv" & p2=$!
wait $p1; wait $p2
ffmpeg -v error -y -i "$f9278" -vf "$TM" $ENC "$OUT/c9278.mkv" & p1=$!
ffmpeg -v error -y -i "$f9283" -vf "$TM" $ENC "$OUT/c9283.mkv" & p2=$!
ffmpeg -v error -y -i "$f9274" -vf "format=yuv444p" $ENC "$OUT/c9274.mkv" & p3=$!
wait $p1; wait $p2; wait $p3
for f in "$OUT"/c92*.mkv; do
  echo "$f $(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,nb_read_frames,r_frame_rate -of csv=p=0 "$f") $(du -h "$f" | cut -f1)"
done
