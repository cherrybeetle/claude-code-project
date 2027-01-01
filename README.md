# claude-code-project

새해 카운트다운 불꽃놀이를 찍은 영상 5개를 43초짜리 세로(1080×1920, 30fps) 뮤직 에디트로 만드는 편집 파이프라인입니다.
음악은 코드로 직접 합성했고(120 BPM), 컷과 효과는 그 박자에 맞춰져 있습니다.

## 들어 있는 것

| 경로 | 내용 |
| --- | --- |
| `py/prep.sh` | 원본 영상을 작업용 중간 파일(`work/c*.mkv`)로 변환. HDR 영상은 SDR로 톤매핑 |
| `py/align_refs.py`, `py/track.py` | 다섯 영상을 같은 좌표로 맞추고, 프레임마다 흔들림을 보정하는 데이터를 계산 |
| `py/timeline_scan.py` | 영상별 밝기 변화를 분석해 불꽃이 터지는 프레임을 찾음 |
| `py/music.py` | 사운드트랙 합성 |
| `py/render.py` | 편집 렌더러. 컷 목록, 줌, 플래시, 슬로모션, 자막이 모두 여기에 있음 |
| `py/core.py`, `py/geom.py`, `py/fx.py` | 렌더러가 쓰는 공용 함수(정렬, 색 보정, 효과, 글자) |
| `py/assemble.sh` | 렌더 결과와 음악을 합쳐 MP4로 인코딩 |
| `py/qa.py`, `py/seq.py`, `py/sheet.py`, `py/check_lock.py`, `py/coverage.py` | 결과를 검사하고 프레임을 모아 보는 도구 |
| `py/test_*.py`, `py/fetch_fonts.py` | 구도, 색감, 타이틀 글꼴을 고를 때 쓴 실험 스크립트 |
| `video/NewYear2027_Fireworks_Edit.mp4` | 완성 영상(43.2초, 1080×1920, 음악 포함) |
| `audio/music_final.wav` | 완성된 음악(43.2초, 48kHz 스테레오) |
| `work/align_refs.json`, `work/track_*.npy` | 정렬 데이터와 흔들림 보정 데이터 |
| `work/scan_stats.json`, `work/music_meta.json` | 밝기 분석 결과, 음악의 박자 정보 |
| `fonts/` | 자막에 쓴 Josefin Sans 두 굵기와 라이선스(`fonts/OFL.txt`, SIL Open Font License) |

## 들어 있지 않은 것

원본 영상, 중간 렌더 파일, 미리보기 이미지는 저장소에 올리지 않습니다(`.gitignore` 참고).
영상을 다시 만들려면 원본 영상 5개(IMG_9272, IMG_9274, IMG_9275, IMG_9278, IMG_9283)가 있어야 합니다.

## 다시 만드는 방법

ffmpeg(libx264, zscale, tonemap 필터 포함)와 Python 3이 필요합니다. 모든 명령은 저장소 최상위 폴더에서 실행합니다.

```bash
pip install -r requirements.txt
```

1. 원본 영상을 작업용 파일로 변환합니다.

   ```bash
   bash py/prep.sh <원본 영상이 있는 폴더>
   ```

2. 네 구간을 렌더링합니다. 구간은 컷 위치에서 시작해야 하고, 네 개를 동시에 돌려도 됩니다.
   4코어에서 동시에 돌리면 6분쯤 걸리고, 무손실 파일이 합쳐서 약 3.6GB 나옵니다.

   ```bash
   mkdir -p out/v2
   ```

   ```bash
   python3 py/render.py --range 0 341 out/v2/c0.mkv
   ```

   ```bash
   python3 py/render.py --range 341 641 out/v2/c1.mkv
   ```

   ```bash
   python3 py/render.py --range 641 1001 out/v2/c2.mkv
   ```

   ```bash
   python3 py/render.py --range 1001 1296 out/v2/c3.mkv
   ```

3. 음악을 붙여 인코딩합니다. 마지막 숫자는 화질(CRF)이고, 21이면 약 54MB가 나옵니다.

   ```bash
   bash py/assemble.sh out/v2 audio/music_final.wav out/final.mp4 21
   ```

4. 결과를 검사합니다(컷 위치, 길이, 소리와 화면의 싱크, 음량).

   ```bash
   python3 py/qa.py out/final.mp4
   ```

정렬 데이터와 음악은 이미 들어 있어서 다시 만들 필요가 없습니다. 바꾸고 싶을 때만 실행하면 됩니다.

```bash
python3 py/align_refs.py
```

```bash
python3 py/track.py
```

```bash
python3 py/music.py audio/music_final.wav
```

## 편집 구조

- 전체 1296프레임(43.2초)이고, 한 박은 15프레임입니다. 첫 드롭은 161번째 프레임(5.37초)입니다.
- 컷 목록은 `py/render.py`의 샷 목록에 있고, 아래 명령으로 볼 수 있습니다.

  ```bash
  python3 py/render.py --list
  ```

- 자막 문구(`SEOUL`, 날짜, 3·2·1 카운트, `HAPPY NEW YEAR 2027`)는 `py/render.py`의 `mask` 함수에서, 자막이 나오는 시점은 `texts` 함수에서 바꿉니다.
- 곡의 구성, 화음, 악기 음량은 `py/music.py`에서 바꿉니다.
