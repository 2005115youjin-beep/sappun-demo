# -*- coding: utf-8 -*-
"""
사뿐사뿐 층간소음 소리 분류 데모 (웹)

- 소리 파일을 올리면, 메인허브(ESP32-S3)에 올린 것과 같은 8bit 모델이 5초 단위로 소리 종류를 답합니다.
- 실행: streamlit run app.py
- 같은 폴더에 모델 파일이 있어야 합니다: yamnet_int8.tflite, mobilenetv2_int8.tflite
"""
import io
import os
import threading
from math import gcd

import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import resample_poly

# ---------------------------------------------------------------- 설정 (학습 때와 같은 값)
SR = 16000                      # 샘플링 주파수
WIN, HOP, NFFT = 400, 160, 512  # 창 25ms, 이동 10ms, FFT 512
NMEL, FMIN, FMAX = 64, 125.0, 7500.0
LOG_OFFSET = 0.001
PATCH, PATCH_HOP = 96, 48       # YAMNet: 0.96초씩 보고 0.48초씩 이동
CLIP = 5 * SR                   # 5초 = 80,000 샘플
MAX_SEC = 60                    # 한 파일에서 앞쪽 60초까지만 분석
QUIET_DB = -50.0                # 이보다 작은 소리는 '매우 조용함'으로 표시

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("YAMNet", "yamnet_int8.tflite"), ("MobileNetV2", "mobilenetv2_int8.tflite")]

CODES = ["A1a", "A1b", "A1c", "A2a", "A2b", "A2c", "A2d", "A3a", "A3b", "A3c", "A3d", "A3e", "A3f", "A4a", "A4b", "A5a", "A5b"]
NAMES = ["어른 발걸음", "아이들 발걸음", "망치질", "가구 끌기", "문 여닫기", "런닝머신", "골프 퍼팅", "화장실 물내림", "샤워",
         "드럼세탁기", "통돌이세탁기", "진공청소기", "식기세척기", "바이올린", "피아노", "강아지", "고양이"]


# ---------------------------------------------------------------- 소리 → 모델 입력(log-mel)
def _hann():
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN) / WIN)


def _mel_matrix():
    hz_to_mel = lambda f: 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)
    bin_mel = hz_to_mel(np.linspace(0.0, SR / 2.0, NFFT // 2 + 1)[1:])
    edges = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), NMEL + 2)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    up = (bin_mel[:, None] - lower) / (center - lower)
    down = (upper - bin_mel[:, None]) / (upper - center)
    return np.vstack([np.zeros((1, NMEL)), np.maximum(0.0, np.minimum(up, down))])


_HANN, _MEL = _hann(), _mel_matrix()


def logmel(x):
    """x: -1~1 범위의 16kHz 소리. 5초(80,000 샘플)면 (498, 64)."""
    x = np.asarray(x, np.float64)
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * _HANN, NFFT, axis=1))
    return np.log(spec @ _MEL + LOG_OFFSET).astype(np.float32)


def read_audio(data):
    """파일 내용(bytes) → 16kHz 모노 소리(-1~1), 원래 샘플링 주파수, 원래 길이(초)"""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)                       # 스테레오면 좌우 평균
    sec = len(x) / float(sr)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x, int(sr), sec


def split_clips(x):
    """5초씩 자름. 마지막 조각이 2.5초보다 짧으면 버리고, 5초보다 짧은 조각은 뒤를 0으로 채움."""
    x = x[: MAX_SEC * SR]
    clips = []
    for s in range(0, max(len(x), 1), CLIP):
        part = x[s:s + CLIP]
        if s > 0 and len(part) < CLIP // 2:
            break
        real = len(part)
        if real < CLIP:
            part = np.concatenate([part, np.zeros(CLIP - real, np.float32)])
        clips.append((s / SR, min((s + CLIP), s + real) / SR, part, real))
    return clips


def level_db(part, real):
    """조각의 소리 크기(dBFS, 0에 가까울수록 큼). 채운 0은 빼고 계산."""
    v = part[:real]
    rms = float(np.sqrt(np.mean(np.square(v)))) if len(v) else 0.0
    return 20.0 * np.log10(max(rms, 1e-7))


# ---------------------------------------------------------------- 모델
class Model:
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:                                   # 예비: tensorflow가 설치된 환경
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.i, self.o = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.frames = int(self.i["shape"][1])
        self.size_kb = os.path.getsize(path) / 1024.0
        self.lock = threading.Lock()

    def _run(self, f):
        si, zi = self.i["quantization"]
        so, zo = self.o["quantization"]
        if self.i["dtype"] == np.int8:
            f = np.clip(np.round(f / si + zi), -128, 127).astype(np.int8)   # 실수 → 8bit
        shape = [int(v) for v in self.i["shape"]]
        f = f[None, :, :, None] if len(shape) == 4 else f[None, :, :]
        self.it.set_tensor(self.i["index"], f.astype(self.i["dtype"]))
        self.it.invoke()
        raw = self.it.get_tensor(self.o["index"])[0]
        if self.o["dtype"] == np.int8:
            return (raw.astype(np.float32) - zo) * so                        # 8bit → 확률
        return raw.astype(np.float32)

    def predict(self, feat):
        """feat: (498, 64). YAMNet은 창 9개의 확률을 평균, MobileNetV2는 한 번에 넣음."""
        with self.lock:
            if self.frames == PATCH:
                parts = [feat[s:s + PATCH] for s in range(0, feat.shape[0] - PATCH + 1, PATCH_HOP)]
            else:
                parts = [feat[: self.frames]]
            return np.mean([self._run(p) for p in parts], axis=0)


@st.cache_resource(show_spinner="모델을 불러오는 중...")
def load_models():
    out, missing = [], []
    for title, fname in MODELS:
        path = os.path.join(HERE, fname)
        if os.path.exists(path):
            out.append((title, Model(path)))
        else:
            missing.append(fname)
    return out, missing


def analyze(data, models):
    """파일 하나를 분석. 반환: 정보(dict), 조각별 결과(list), 모델별 평균 확률(dict)"""
    x, sr, sec = read_audio(data)
    clips = split_clips(x)
    rows, sums = [], {t: 0.0 for t, _ in models}
    for start, end, part, real in clips:
        feat = logmel(part)
        row = {"start": start, "end": end, "db": level_db(part, real)}
        for title, m in models:
            p = m.predict(feat)
            row[title] = p
            sums[title] = sums[title] + p
        rows.append(row)
    mean = {t: sums[t] / len(rows) for t, _ in models}
    return {"sr": sr, "sec": sec, "clips": len(rows)}, rows, mean


def label(k, n):
    names = NAMES + ["기타(경고 안 함)"] if n == 18 else NAMES
    return names[k] if k < len(names) else f"{k}번"


# ---------------------------------------------------------------- 화면
def main():
    st.set_page_config(page_title="사뿐사뿐 소리 분류 데모", page_icon="🔊", layout="centered")
    st.title("사뿐사뿐 층간소음 소리 분류 데모")
    st.write("소리 파일을 올리면 **5초 단위로 어떤 층간소음인지** 답합니다. "
             "메인허브(ESP32-S3)에 올린 것과 같은 8bit 모델 두 개를 그대로 씁니다.")

    models, missing = load_models()
    if missing:
        st.error("모델 파일이 없습니다: " + ", ".join(missing) + " — app.py와 같은 폴더에 올려 주세요.")
    if not models:
        st.stop()

    with st.expander("이 데모가 알아듣는 소리 17종과 주의할 점", expanded=False):
        st.write(" · ".join(NAMES))
        st.markdown(
            "- 모델은 **17종 중 하나를 반드시 고릅니다.** 말소리나 조용한 소리를 넣어도 17종 중 하나로 답합니다. "
            "실제 기기에서는 소리 크기 조건과 '기타' 학습으로 걸러낼 예정입니다.\n"
            "- AI-Hub 생활환경소음 녹음으로 학습했고, 같은 데이터의 평가용 5,397조각에서 두 모델 모두 약 97%를 맞혔습니다. "
            "다른 환경에서 녹음한 소리(ESC-50)에서는 75~82%였습니다.\n"
            "- 5초보다 짧은 파일은 뒤를 무음으로 채워 분석하고, 긴 파일은 앞쪽 60초까지 5초씩 나눠 분석합니다.")

    up = st.file_uploader("소리 파일 올리기 (wav, flac, ogg)", type=["wav", "flac", "ogg"])
    rec = st.audio_input("또는 마이크로 직접 녹음") if hasattr(st, "audio_input") else None
    src = up or rec
    if src is None:
        st.info("파일을 올리거나 녹음하면 결과가 아래에 나옵니다.")
        return

    data = src.getvalue()
    st.audio(data)
    try:
        with st.spinner("분석 중..."):
            info, rows, mean = analyze(data, models)
    except Exception as e:                                   # 읽을 수 없는 파일 등
        st.error(f"이 파일은 읽을 수 없습니다. wav 파일인지 확인해 주세요. ({type(e).__name__}: {e})")
        return

    st.caption(f"길이 {info['sec']:.1f}초 · 원래 샘플링 {info['sr']:,}Hz → 16,000Hz로 바꿔 분석 · 5초 조각 {info['clips']}개")

    st.subheader("파일 전체 결과")
    cols = st.columns(len(models))
    for col, (title, m) in zip(cols, models):
        p = mean[title]
        order = np.argsort(-p)[:3]
        with col:
            st.metric(f"{title} ({m.size_kb / 1024:.2f}MB)", label(int(order[0]), len(p)), f"확률 {p[order[0]] * 100:.0f}%", delta_color="off")
            st.dataframe(
                {"순위": [1, 2, 3], "소리": [label(int(k), len(p)) for k in order], "확률(%)": [round(float(p[k]) * 100, 1) for k in order]},
                hide_index=True)

    if len(models) == 2:
        a, b = (int(np.argmax(mean[t])) for t, _ in models)
        st.write("두 모델의 답이 **같습니다.**" if a == b else "두 모델의 답이 **다릅니다.** 헷갈리기 쉬운 소리이거나 학습하지 않은 소리일 수 있습니다.")

    st.subheader("5초 조각별 결과")
    table = {"구간(초)": [f"{r['start']:.0f}~{r['end']:.1f}" for r in rows],
             "소리 크기(dB)": [round(r["db"], 1) for r in rows]}
    for title, _ in models:
        table[title] = [f"{label(int(np.argmax(r[title])), len(r[title]))} ({np.max(r[title]) * 100:.0f}%)" for r in rows]
    table["비고"] = ["매우 조용함" if r["db"] < QUIET_DB else "" for r in rows]
    st.dataframe(table, hide_index=True)
    if any(r["db"] < QUIET_DB for r in rows):
        st.warning("매우 조용한 조각이 있습니다. 모델은 조용해도 17종 중 하나를 답하므로, 이 조각의 결과는 믿기 어렵습니다.")
    st.caption("소리 크기는 파일 안에서의 상대값(dBFS)입니다. 0에 가까울수록 큰 소리이고, 실제 소음계의 dB와는 다릅니다.")

    with st.expander("17종 확률 모두 보기"):
        for title, _ in models:
            p = mean[title]
            st.write(f"**{title}**")
            names = [label(k, len(p)) for k in range(len(p))]
            st.bar_chart({"소리": names, "확률(%)": [float(v) * 100 for v in p]}, x="소리", y="확률(%)", horizontal=True)


if __name__ == "__main__":
    main()
