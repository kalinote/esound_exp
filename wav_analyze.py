from pathlib import Path
from time import perf_counter
import wave

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
audio = base_dir / "audio"
out = base_dir / "wav_results"
out.mkdir(exist_ok=True)

BLUE, ORANGE, PURPLE = "#2864a5", "#b4491b", "#7653a6"
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC",
                        "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.17,
    "legend.frameon": False, "savefig.dpi": 160,
})


def save_plot(fig, name):
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)



def read_wav(path, channel=0):
    rate, raw = wavfile.read(str(path))

    # 单声道也整理成“行是采样时刻、列是声道”的形式
    tracks = raw[:, None] if raw.ndim == 1 else raw
    channels = tracks.shape[1]
    if not isinstance(channel, (int, np.integer)) or not 0 <= channel < channels:
        raise ValueError(f"声道编号应在 0 到 {channels - 1} 之间")
    if rate <= 0 or len(raw) < 2:
        raise ValueError("采样率无效或录音过短")

    try:
        with wave.open(str(path), "rb") as header:
            encoding = f"{8 * header.getsampwidth()} 位整数"
    except (wave.Error, EOFError):
        encoding = f"{8 * raw.itemsize} 位浮点数" if raw.dtype.kind == "f" else "整数"

    values = tracks[:, channel].astype(np.float64)
    if raw.dtype == np.uint8:
        values = (values - 128) / 128
    elif raw.dtype.kind == "i":
        values /= np.iinfo(raw.dtype).max
    elif raw.dtype.kind != "f":
        raise ValueError(f"不支持的采样格式 {raw.dtype}")
    if not np.isfinite(values).all():
        raise ValueError("所选声道存在无效数值")
    return rate, values, channels, encoding


source = audio / "symphony_good_beat_harmonic.wav"
CHANNEL = 0
fs, samples, channels, encoding = read_wav(source, CHANNEL)
print(encoding, fs, channels, len(samples))
print(f"音频时长 {len(samples) / fs:.6f} 秒")
print(samples[:8])

# 截取需要分析的部分


def select(samples, fs, start_s, duration_s):
    if not np.isfinite([start_s, duration_s]).all() or start_s < 0 or duration_s <= 0:
        raise ValueError("请检查起点和分析时长")
    start = round(fs * start_s)
    stop = min(len(samples), start + round(fs * duration_s))
    x = samples[start:stop]
    if len(x) < 2:
        raise ValueError("选区不足两个采样点")
    return start, stop, x


START_S = 0.20
DURATION_S = 0.10
start, stop, x = select(samples, fs, START_S, DURATION_S)
N = len(x)
print(start, stop, N)
print(np.round(x[:8], 5))

CONTEXT_S = 8.0
span = min(len(samples), max(N, round(CONTEXT_S * fs)))
left = max(0, min((start + stop - span) // 2, len(samples) - span))
context = samples[left:left + span]

fig, (ax, detail) = plt.subplots(2, 1, figsize=(10, 5), layout="constrained")

# 绘制选区周围的波形
ax.plot((left + np.arange(span)) / fs, context, color=BLUE, lw=0.65)

# 标记需要分析的区域
ax.axvspan(start / fs, stop / fs, color=ORANGE, alpha=0.18)
ax.plot(np.arange(start, stop) / fs, x, color=ORANGE, lw=0.7)
ax.set(xlabel="文件时间（秒）", ylabel="采样值",
       xlim=(left / fs, (left + span) / fs))

# 放大绘制选区内的波形
detail.plot(1000 * np.arange(N) / fs, x, color=ORANGE, lw=0.9)
detail.set(xlabel="选区内时间（毫秒）", ylabel="采样值", xlim=(0, 1000 * N / fs))
save_plot(fig, "01_waveform.png")


# %% 使用离散傅里叶变换分析音频


def dft_at(x, k):
    n = np.arange(len(x))
    return np.sum(x * np.exp(-2j * np.pi * k * n / len(x)))


# 不指定频率，全部算一遍

t0 = perf_counter()
X_direct = np.array([
    dft_at(x, k)
    for k in range(N // 2 + 1)
])
print(f"按定义求和用时 {1000 * (perf_counter() - t0):.3f} 毫秒")

f_raw = np.arange(len(X_direct)) * fs / N
k_test = 1 + int(np.argmax(np.abs(X_direct[1:])))
print(k_test, f_raw[k_test], f"{X_direct[k_test]:.6f}")

t0 = perf_counter()
X = np.fft.rfft(x)
elapsed = perf_counter() - t0
f_fft = np.fft.rfftfreq(N, d=1 / fs)

print(f"FFT用时 {1000 * elapsed:.3f} 毫秒")
print(f"按定义计算 {X_direct[k_test]:.6f}")
print(f"使用FFT计算 {X[k_test]:.6f}")
print(f"该格点误差 {abs(X_direct[k_test] - X[k_test]):.3e}")
assert np.allclose(f_raw, f_fft)
assert np.allclose(X_direct, X, atol=1e-8, rtol=1e-7)


# %% 频率格点与补零

print(f_raw[36:44])


def dtft_at(x, fs, f):
    n = np.arange(len(x))
    return np.sum(x * np.exp(-2j * np.pi * f * n / fs))


for f in (390, 391, 392, 393, 400):
    print(f, f"{abs(dtft_at(x, fs, f)):.4f}")

# 在采样序列的末尾补一些0

PAD_FACTOR = 10
M = N * PAD_FACTOR
X_pad = np.fft.rfft(x, n=M)
freq = np.fft.rfftfreq(M, d=1 / fs)
k_pad = 1 + int(np.argmax(np.abs(X_pad[1:])))
print(N, M, fs / N, fs / M)
print(k_pad, freq[k_pad])
assert np.allclose(X_pad[k_pad], dtft_at(x, fs, freq[k_pad]))

assert np.allclose(freq[::PAD_FACTOR], f_raw)
assert np.allclose(X_pad[::PAD_FACTOR], X, atol=1e-8, rtol=1e-7)

fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
dense = (freq >= 350) & (freq <= 435)
old = (f_raw >= 350) & (f_raw <= 435)
ax.plot(freq[dense], np.abs(X_pad[dense]), color=BLUE, lw=1.8,
        label="补零后每隔 1 Hz 计算一次")
ax.scatter(f_raw[old], np.abs(X[old]), s=34, color=ORANGE, zorder=3,
           label="原来每隔 10 Hz 计算一次")
for f, value, pos in [(390, abs(X[39]), (373, 465)),
                      (392, abs(X_pad[k_pad]), (404, 487))]:
    ax.annotate(f"{f} Hz", (f, value), xytext=pos, ha="center",
                arrowprops=dict(arrowstyle="->", color="#495765"))
ax.set(xlim=(350, 435), ylim=(0, 545), xlabel="频率（Hz）", ylabel="复数系数的模")
ax.legend(loc="upper right", fontsize=9)
save_plot(fig, "02_padding.png")


# %% 窗函数与频谱泄漏

# 一个正弦波能分析出几个峰？

PEAK_RATIO = 0.10


def find_peaks(values, ratio=0.10):
    if not 0 <= ratio < 1:
        raise ValueError("门限比例应在 [0, 1) 内")
    # 找到局部峰
    ids = np.flatnonzero(
        (values[1:-1] > values[:-2])
        & (values[1:-1] >= values[2:])
    ) + 1

    # 过滤低于或等于门限的峰
    ids = ids[values[ids] > ratio * values.max()]

    # 按照峰值从大到小排列
    return ids[np.argsort(-values[ids], kind="stable")]


fs_a, tone, _, _ = read_wav(audio / "sine_440hz.wav")
xa = tone[:round(0.1 * fs_a)]
ka = round(440 * len(xa) / fs_a)

for p in (1, 10):
    m = len(xa) * p
    fa = np.fft.rfftfreq(m, d=1 / fs_a)
    magnitude = np.abs(np.fft.rfft(xa, n=m))
    ids = find_peaks(magnitude, PEAK_RATIO)
    print(p, fa[ids])

# 尝试更换窗函数


def hann(length):
    n = np.arange(length)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / length)


# 矩形窗
rect = np.ones(N)

# Hann窗
win = hann(N)
assert np.allclose(win, np.hanning(N + 1)[:-1])

fig, (a, b) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                           layout="constrained")
ms = 1000 * np.arange(N) / fs

# 绘制窗函数
a.plot(ms, rect, color=BLUE, label="矩形窗")
a.plot(ms, win, color=PURPLE, label="Hann 窗")
a.set(ylabel="窗函数值", ylim=(-0.06, 1.2))
a.legend(ncol=2, loc="lower center")

# 绘制加窗前后的波形
b.plot(ms, x, color=BLUE, alpha=0.30, lw=0.85)
b.plot(ms, x * win, color=PURPLE, lw=1)
b.set(xlim=(0, 1000 * N / fs), xlabel="选区内时间（毫秒）", ylabel="采样值")
save_plot(fig, "03_window_time.png")

# 对比两种窗函数下的频谱


def db(amplitude):
    # 0不能直接取对数，给绘图用的数值设置一个下限
    return 20 * np.log10(np.maximum(amplitude, 1e-12))


X_rect = X_pad
X_hann = np.fft.rfft(x * win, n=M)
local = (freq >= 305) & (freq <= 480)
dots = local & (np.arange(len(freq)) % PAD_FACTOR == 0)
fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
for z, color, name in [(X_rect, BLUE, "矩形窗"), (X_hann, PURPLE, "Hann 窗")]:
    mag = np.abs(z)
    level = db(mag / max(mag.max(), 1e-12))
    ax.plot(freq[local], level[local], color=color, lw=1.6, label=name)
    ax.scatter(freq[dots], level[dots], color=color, s=20)
ax.axhline(-20, ls="--", color="#647381", lw=1, label="10% 门限")
ax.set(xlim=(305, 480), ylim=(-75, 6), xlabel="频率（Hz）",
       ylabel="相对峰顶的振幅（dB）")
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=9)
save_plot(fig, "04_windows.png")

# 补零能不能把两个相邻的频率分开？

fs_test = 44100
t_test = np.arange(fs_test) / fs_test
two = (0.25 * np.sin(2 * np.pi * 440 * t_test)
       + 0.25 * np.sin(2 * np.pi * 445 * t_test))

f_test = np.fft.rfftfreq(fs_test, d=1 / fs_test)
band = (f_test >= 415) & (f_test <= 470)
fig, axes = plt.subplots(2, 1, figsize=(10, 4.9), sharex=True,
                         layout="constrained")
for ax, count, color in zip(axes, (4410, 44100), (ORANGE, BLUE)):
    z = np.fft.rfft(two[:count] * hann(count), n=fs_test)
    mag = np.abs(z)
    y = mag / mag.max()
    ids = find_peaks(y)
    print(count, f_test[ids])
    ax.plot(f_test[band], y[band], ".-", ms=3, color=color)
    ax.scatter(f_test[ids], y[ids], color=color, s=35)
    for target in (440, 445):
        ax.axvline(target, color="#566677", lw=1, ls="--")
    ax.set(ylabel="相对振幅", ylim=(-0.04, 1.20), xlim=(415, 470))
    ax.text(0.02, 0.82, f"实际观察 {count / fs_test:g} 秒", transform=ax.transAxes)
axes[-1].set_xlabel("频率（Hz）")
save_plot(fig, "05_resolution.png")


# %% 获取频率、振幅和相位

# 分母到底用4410还是44100？

for p in (1, 10):
    m = len(xa) * p
    za = np.fft.rfft(xa, n=m)
    print(p, f"{2 * abs(za[p * ka]) / m:.6f}",
          f"{2 * abs(za[p * ka]) / len(xa):.6f}")

za = np.fft.rfft(xa * hann(len(xa)))
print(f"{2 * abs(za[ka]) / len(xa):.6f}")

# 窗函数对振幅的影响

print(rect.sum(), win.sum())
print(f"{2 * abs(za[ka]) / hann(len(xa)).sum():.8f}")

# 单边振幅谱


def spectrum(values, window, length):
    if len(values) != len(window) or length < len(values):
        raise ValueError("请检查窗长和变换长度")

    # 加窗并进行FFT
    coeffs = np.fft.rfft(
        values * window,
        n=length
    )

    # 使用窗函数值之和进行振幅标定
    amps = np.abs(coeffs) / window.sum()

    # 计算单边振幅谱
    if length % 2 == 0:
        amps[1:-1] *= 2
    else:
        amps[1:] *= 2
    return amps, coeffs


rect_amp, rect_X = spectrum(x, rect, M)
hann_amp, hann_X = spectrum(x, win, M)
for name, values in [("矩形窗", rect_amp), ("Hann窗", hann_amp)]:
    ids = find_peaks(values, PEAK_RATIO)
    print(name, len(ids), freq[ids])

MAX_HZ = 2200
upper = min(fs / 2, MAX_HZ) if MAX_HZ is not None else fs / 2
visible = freq <= upper
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, sharey=True,
                         layout="constrained")
for ax, values, color, name in zip(axes, (rect_amp, hann_amp),
                                   (BLUE, PURPLE), ("矩形窗", "Hann 窗")):
    ids = find_peaks(values, PEAK_RATIO)
    shown = ids[freq[ids] <= upper]
    ax.plot(freq[visible], values[visible], color=color, lw=1.2)
    ax.axhline(PEAK_RATIO * values.max(), color="#63717c", ls="--", lw=1)
    ax.scatter(freq[shown], values[shown], color=ORANGE, s=24, zorder=3)
    ax.text(0.98, 0.82, f"{name}，全谱共 {len(ids)} 个候选峰",
            transform=ax.transAxes, ha="right", color=color)
    ax.set(ylabel="振幅", xlim=(0, upper), ylim=(0, 0.26))
axes[-1].set_xticks([0, 392, 784, 1176, 1568, 1960])
axes[-1].set_xlabel("频率（Hz）")
save_plot(fig, "06_spectrum.png")

# 从复数系数中获取正弦波的相位


def wrap_phase(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


WINDOW = "hann"
if WINDOW == "hann":
    amp, Xw = hann_amp, hann_X
elif WINDOW == "rect":
    amp, Xw = rect_amp, rect_X
else:
    raise ValueError("窗函数只能选 hann 或 rect")

# 找到候选峰
peaks = find_peaks(amp, PEAK_RATIO)

# 余弦相位
cos_phase = wrap_phase(np.angle(Xw[peaks]))

# 转换成正弦相位
sin_phase = wrap_phase(cos_phase + np.pi / 2)
for j, k in enumerate(peaks[:10]):
    rel = db(amp[k] / amp[peaks[0]])
    print(f"{k:5d} {freq[k]:8.2f} {amp[k]:.6f} {rel:7.2f} "
          f"{cos_phase[j]:8.4f} {sin_phase[j]:8.4f}")

if peaks.size:
    print(np.round(amp[peaks] / amp[peaks[0]], 6))

# 既然振幅比例是对的，为什么第一个振幅是0.216931？

harmonics = [1.0, 0.5, 0.25, 0.125]
harmonics_coefficients = np.array(harmonics) / np.sqrt(sum(a * a for a in harmonics))
print(harmonics_coefficients)
print(0.5 * 0.5 * harmonics_coefficients)

# 合成时的初始相位明明都是0

note_start = round(fs * 60 / (170 * 2))
offset_s = (start - note_start) / fs
print(f"相差 {start - note_start} 个采样间隔")
print(f"理论正弦相位 {wrap_phase(2 * np.pi * 391.995 * offset_s):.6f}")
print(f"取392Hz格点 {sin_phase[0]:.6f}")

# 已经知道答案以后，再专门在合成时的频率上验证一次
exact_f = dtft_at(x * win, fs, 391.995)
print(f"取391.995Hz处 {wrap_phase(np.angle(exact_f) + np.pi / 2):.6f}")

for start_s in (0.20, 0.21):
    _, _, piece = select(samples, fs, start_s, 0.10)
    a, z = spectrum(piece, hann(len(piece)), M)
    k = find_peaks(a)[0]
    phi = wrap_phase(np.angle(z[k]) + np.pi / 2)
    print(f"{start_s:.2f} 秒  {freq[k]:.0f} Hz  {a[k]:.6f}  {phi:.4f}")


# %% 绘制分解后的正弦波并验证结果

t = np.arange(N) / fs

# 取振幅最大的四个候选峰
picked = peaks[:4]
parts = []
for j, k in enumerate(picked):
    component = amp[k] * np.sin(
        2 * np.pi * freq[k] * t
        + sin_phase[j]
    )

    parts.append(component)

# 只显示前10毫秒
count = min(N, round(0.010 * fs))
fig, axes = plt.subplots(1 + len(parts), 1, sharex=True, sharey=True,
                         figsize=(10, 1.28 * (1 + len(parts))),
                         squeeze=False, layout="constrained")
axes = axes[:, 0]
for ax, y, label, color in zip(axes, [x] + parts,
                                ["原始波形"] + [f"{freq[k]:g} Hz" for k in picked],
                                [BLUE] + [PURPLE] * len(parts)):
    ax.plot(1000 * t[:count], y[:count], color=color, lw=1.6)
    ax.axhline(0, color="#75879a", alpha=0.4, lw=0.7)
    ax.set_ylabel(label, rotation=0, labelpad=34, va="center")
    ax.set_xlim(0, 1000 * count / fs)
axes[-1].set_xlabel("选区内时间（毫秒）")
save_plot(fig, "07_components.png")

# 先找一个采样点试一下

at_zero = amp[picked] * np.sin(sin_phase[:len(picked)])
print(np.round(at_zero, 8))
print(f"原始采样值 {x[0]:.10f}")
print(f"四个分量之和 {at_zero.sum():.10f}")
print(f"相差 {abs(x[0] - at_zero.sum()):.10f}")

estimate = np.sum(parts, axis=0) if parts else np.zeros_like(x)
error = x - estimate
print(f"最大绝对误差 {np.max(np.abs(error)):.8f}")
print(f"均方根误差 {np.sqrt(np.mean(error ** 2)):.8f}")

fig, (ax, diff) = plt.subplots(2, 1, figsize=(10, 4.9), layout="constrained")

# 原始波形
ax.plot(ms[:count], x[:count], color=BLUE, lw=2.3, label="原始采样值")

# 分解得到的正弦波之和
ax.plot(ms[:count], estimate[:count], "--", color=ORANGE, lw=1.4,
        label="四个正弦分量之和")
ax.set(xlim=(0, 10), ylabel="采样值", xlabel="选区内时间（毫秒）")
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=9)

# 误差
diff.plot(ms, error, lw=0.9, color=PURPLE)
diff.set(xlim=(0, 1000 * N / fs), ylabel="原始值减去估计值",
         xlabel="选区内时间（毫秒）")
save_plot(fig, "08_residual.png")

# 那前面的逆离散傅里叶变换还能不能把数据还原回来？

terms = X.real.copy()
terms[1:(N + 1) // 2] *= 2
print(f"按公式计算第一个点 {terms.sum() / N:.12f}")
print(f"从文件读取第一个点 {x[0]:.12f}")

# 再检查其余采样点
restored = np.fft.irfft(X, n=N)
print(f"全部采样点的最大绝对误差 {np.max(np.abs(x - restored)):.3e}")
assert np.allclose(x, restored, atol=1e-12, rtol=1e-12)

back = np.fft.irfft(hann_X, n=M)
print(np.allclose(back[:N], x * win))
print(np.allclose(back[N:], 0))
print(np.allclose(back[:N], x))


# %% 短时傅里叶变换与时频图


def analyze_piece(samples, fs, start_s, duration_s=0.1, pad=10, ratio=0.1):
    start, stop, piece = select(samples, fs, start_s, duration_s)
    length = len(piece) * pad
    f = np.fft.rfftfreq(length, d=1 / fs)
    a, z = spectrum(piece, hann(len(piece)), length)
    ids = find_peaks(a, ratio)
    return f, a, z, ids


cross_start, cross_stop, cross = select(samples, fs, 0.66, 0.1)
fc, ac, zc, pc = analyze_piece(samples, fs, 0.66)
for k in pc:
    print(f"{fc[k]:7.1f} Hz  {ac[k]:.6f}")

# 把这段声音倒过来试试

forward = np.fft.rfft(cross, n=M)
reverse = np.fft.rfft(cross[::-1], n=M)
print(np.allclose(np.abs(forward), np.abs(reverse)))
print(np.allclose(forward, reverse))

# 每隔一小段时间计算一次频谱


def short_time(context, fs, left=0, upper=None, frame_ms=20, hop_ms=2):
    if len(context) < 2 or frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("请检查片段长度、窗长和帧移")

    # 每帧包含的采样点数量
    W = min(
        len(context),
        max(2, round(frame_ms * fs / 1000))
    )

    # 帧移
    H = max(
        1,
        round(hop_ms * fs / 1000),
        (len(context) + 1999) // 2000
    )

    # 每帧的FFT变换长度
    F = max(
        2048,
        1 << (2 * W - 1).bit_length()
    )

    window = hann(W)

    # 在原序列两端补0
    padded = np.pad(context, (W // 2, W - 1 - W // 2))

    # 每帧的中心位置
    centers = np.arange(0, len(context), H)

    # 时间坐标
    times = (centers + left) / fs

    # 频率坐标
    bins = np.fft.rfftfreq(F, d=1 / fs)
    if upper is not None:
        bins = bins[bins <= upper]

    # 保存每一帧的振幅谱
    tf_amp = np.empty((len(bins), len(centers)), dtype=np.float32)

    for j, i in enumerate(centers):
        frame = padded[i:i + W]
        frame_amp, _ = spectrum(frame, window, F)
        tf_amp[:, j] = frame_amp[:len(bins)]

    return times, bins, tf_amp, W, H, F


FRAME_MS = 20
HOP_MS = 2
times, bins, tf_amp, W, H, F = short_time(
    context, fs, left, upper, FRAME_MS, HOP_MS
)
print(W, H, F, tf_amp.shape)
print(f"实际帧移 {1000 * H / fs:.4f} 毫秒")
print(f"每帧频率间隔 {fs / F:.4f} Hz")

# 把这些频谱拼成一张图


def draw_tf(ax, times, bins, amplitude, fs, H, F, top):
    levels = db(amplitude)
    ceiling = float(levels.max())
    if ceiling <= -220:
        ceiling = 0
    dt = H / fs
    df = fs / F
    im = ax.imshow(levels, origin="lower", aspect="auto",
                   interpolation="nearest", cmap="magma",
                   extent=(times[0] - dt / 2, times[-1] + dt / 2,
                           -df / 2, bins[-1] + df / 2),
                   vmin=ceiling - 65, vmax=ceiling)
    ax.grid(False)
    ax.set(xlabel="文件时间（秒）", ylabel="频率（Hz）",
           ylim=(0, min(top, bins[-1] + df / 2)))
    return im


bounds = (cross_start / fs, cross_stop / fs)
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), layout="constrained",
                         gridspec_kw={"height_ratios": [1.3, 1]})
for ax, top in zip(axes, (upper, 1000)):
    im = draw_tf(ax, times, bins, tf_amp, fs, H, F, top)
    for boundary in bounds:
        ax.axvline(boundary, color="#87e7ef", ls="--", lw=1.3)

# 第一张图显示全部时间
axes[0].set_xlim(left / fs, (left + span) / fs)

# 第二张图放大两个音符交替的位置
axes[1].set_xlim(0.60, 0.82)
fig.colorbar(im, ax=axes, label="振幅（dB，参考值为1）")

# 分别观察选区10%、50%、90%的位置
query = (cross_start + np.array([0.1, 0.5, 0.9]) * len(cross)) / fs
for sec in query:
    j = int(np.argmin(abs(times - sec)))
    band = tf_amp[1:, j]
    if not band.size or not band.max():
        continue
    k = 1 + int(np.argmax(band))
    axes[1].scatter(times[j], bins[k], s=52, facecolors="none",
                    edgecolors="#89ffed", lw=1.6)
    print(f"{times[j]:.4f} 秒  {bins[k]:.2f} Hz  {db(tf_amp[k, j]):.2f} dB")
save_plot(fig, "09_spectrogram.png")

# 窗长和帧移


def compare_frames(values, fs, start_s, stop_s, frame_ms, length=44100):
    W = round(frame_ms * fs / 1000)
    centers = np.arange(round(start_s * fs), round(stop_s * fs), round(0.002 * fs))
    f = np.fft.rfftfreq(length, d=1 / fs)
    keep = f <= 650
    window = hann(W)
    padded = np.pad(values, (W // 2, W - 1 - W // 2))
    columns = [spectrum(padded[i:i + W], window, length)[0][keep] for i in centers]
    return centers / fs, f[keep], np.column_stack(columns)


fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, layout="constrained")
for ax, width in zip(axes, (20, 100)):
    tt, ff, aa = compare_frames(samples, fs, 0.58, 0.84, width)
    dt = tt[1] - tt[0]
    df = ff[1] - ff[0]
    im = ax.imshow(db(aa), origin="lower", aspect="auto", cmap="magma",
                   interpolation="nearest", vmin=-65, vmax=0,
                   extent=(tt[0]-dt/2, tt[-1]+dt/2, -df/2, ff[-1]+df/2))
    ax.grid(False)
    ax.axvline(4 * note_start / fs, ls="--", color="white", lw=1.1)
    ax.set(ylim=(170, 540), ylabel="频率（Hz）")
    ax.text(0.02, 0.84, f"窗长 {width} 毫秒", color="white", transform=ax.transAxes)
axes[-1].set_xlabel("文件时间（秒）")
fig.colorbar(im, ax=axes, label="振幅（dB，参考值为1）")
save_plot(fig, "10_frame_length.png")


# %% 尝试分析其他WAV音频

# 同一个G，为什么听起来不一样？

versions = [
    ("纯正弦波", "symphony_good_beat.wav"),
    ("前四次谐波", "symphony_good_beat_harmonic.wav"),
    ("奇次谐波", "symphony_good_beat_harmonic-1.wav"),
]
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, sharey=True,
                         layout="constrained")
for ax, (name, filename) in zip(axes, versions):
    rate, signal, _, _ = read_wav(audio / filename)
    f, a, _, ids = analyze_piece(signal, rate, 0.20)
    if not ids.size:
        continue
    relative = a / a[ids[0]]
    order = ids[np.argsort(f[ids])]
    print(name, f[order], np.round(relative[order], 3))
    mask = f <= 2200
    ax.plot(f[mask], relative[mask], color=BLUE, lw=1.4)
    ax.scatter(f[order], relative[order], color=ORANGE, s=24, zorder=3)
    ax.set(ylabel="相对振幅", xlim=(0, 2200), ylim=(0, 1.18))
    ax.text(0.98, 0.80, name, ha="right", transform=ax.transAxes)
axes[-1].set_xticks([0, 392, 784, 1176, 1568, 1960])
axes[-1].set_xlabel("频率（Hz）")
save_plot(fig, "11_timbre.png")

# 同样是三个G，中间那个响了多少？

levels_g = []
for start_s in (0.20, 0.38, 0.55):
    f, a, _, ids = analyze_piece(samples, fs, start_s)
    k = ids[0]
    levels_g.append(a[k])
    print(f"{start_s:.2f} 秒  {f[k]:.0f} Hz  {a[k]:.7f}")
print(np.round(np.array(levels_g) / levels_g[0], 4))

# 换一段事先不知道频率的录音

fs_v, voice, ch_v, enc_v = read_wav(audio / "front-left.wav")
print(enc_v, fs_v, ch_v, len(voice))
tv, fv, av, wv, hv, fft_v = short_time(voice, fs_v, upper=8000)
regions = [(0.08, 0.18), (0.36, 0.46), (0.56, 0.66), (0.80, 0.90)]
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.7), sharex=True,
                           layout="constrained", gridspec_kw={"height_ratios": [1, 2]})

# 绘制语音波形
a.plot(np.arange(len(voice)) / fs_v, voice, color=BLUE, lw=0.65)
a.set_ylabel("采样值")

# 绘制语音时频图
im = draw_tf(b, tv, fv, av, fs_v, hv, fft_v, 8000)

# 标记需要观察的四个区域
for label, (lo, hi) in zip("ABCD", regions):
    a.axvspan(lo, hi, color=ORANGE, alpha=0.13)
    a.text((lo + hi) / 2, 0.90, label, transform=a.get_xaxis_transform(),
           color=ORANGE, ha="center", va="center", weight="bold")
    for edge in (lo, hi):
        b.axvline(edge, ls="--", lw=0.9, color="#b2f1f2")
a.set_ylim(-0.54, 0.65)
b.set_xlim(0, len(voice) / fs_v)
fig.colorbar(im, ax=[a, b], label="振幅（dB，参考值为1）")
save_plot(fig, "12_speech.png")

for label, (lo, hi) in zip("ABCD", regions):
    _, _, y = select(voice, fs_v, lo, hi - lo)
    f, a, _, ids = analyze_piece(voice, fs_v, lo, hi - lo)
    print(label, f"{np.max(np.abs(y)):.5f}", len(ids), f[ids[:7]])

for lo in (0.08, 0.12, 0.16, 0.20, 0.24):
    f, a, _, ids = analyze_piece(voice, fs_v, lo)
    if ids.size:
        print(f"[{lo:.2f}, {lo + 0.10:.2f}) 秒  {f[ids[0]]:.0f} Hz")

# 保存分析结果

assert N == stop - start
assert len(freq) == M // 2 + 1

# 检查补零前后的原始频率格点
assert np.allclose(rect_X[::PAD_FACTOR], X, atol=1e-8, rtol=1e-7)

# 检查相位范围
assert np.all((-np.pi <= sin_phase) & (sin_phase < np.pi))

# 检查时频图数据
assert tf_amp.shape == (len(bins), len(times))
assert np.isfinite(amp).all()
assert np.isfinite(tf_amp).all()

# 保存完整的单边频谱
np.savetxt(out / "spectrum.csv",
           np.column_stack((freq, amp, Xw.real, Xw.imag)),
           header="频率（Hz）,振幅,实部,虚部",
           delimiter=",", comments="", encoding="utf-8-sig")

# 保存筛选后的谱峰
np.savetxt(out / "peaks.csv",
           np.column_stack((peaks, freq[peaks], amp[peaks], cos_phase, sin_phase)),
           header="格点编号,频率（Hz）,振幅,余弦相位（弧度）,正弦相位（弧度）",
           fmt=["%d", "%.9f", "%.10g", "%.9f", "%.9f"],
           delimiter=",", comments="", encoding="utf-8-sig")
