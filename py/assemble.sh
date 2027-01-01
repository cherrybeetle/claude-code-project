#!/bin/bash
# usage: assemble.sh <chunk dir> <music wav> <out mp4> [crf]
set -e
D="$1"; A="$2"; O="$3"; CRF="${4:-18}"
printf "file 'c0.mkv'\nfile 'c1.mkv'\nfile 'c2.mkv'\nfile 'c3.mkv'\n" > "$D/list.txt"
ffmpeg -v error -stats -y -f concat -safe 0 -i "$D/list.txt" -i "$A" \
  -vf "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p" \
  -c:v libx264 -preset slow -crf "$CRF" -profile:v high -level 4.2 -pix_fmt yuv420p \
  -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
  -r 30 -g 60 -bf 2 -x264-params "aq-mode=3:aq-strength=0.9:deblock=-1,-1" \
  -c:a aac -b:a 256k -ar 48000 -ac 2 -t 43.2 -movflags +faststart "$O"
ls -la "$O"
