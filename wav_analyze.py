"""读取已有的音频文件，分析选区频谱，绘制波形、窗函数对比图、振幅谱和时频图。"""

from pathlib import Path
from time import perf_counter
import wave

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

# 参数设置
WAV_PATH = "./audio/symphony_good_beat_harmonic.wav"
CHANNEL = 0           # 声道编号从 0 开始，双声道的右声道为 1
START_S = 0.2         # 起点（秒）
DURATION_S = 0.10     # 分析时长（秒）
WINDOW = "hann"       # "hann" 为汉宁窗，"rect" 为矩形窗
PAD_FACTOR = 10       # 变换长度是采样点数的几倍，设为 1 时不补零
PEAK_RATIO = 0.10     # 只保留振幅超过最大值 10% 的局部峰
MAX_HZ = None         # 显示频率上限（赫兹），默认到采样率的一半
FRAME_MS = 20         # 窗长（毫秒）
HOP_MS = 2            # 帧移（毫秒）
CONTEXT_S = 8.0       # 选区及其周围的显示时长（秒）
EXPORT_CSV = True     # 是否导出频谱和谱峰数据

# 绘图设置
BLUE, ORANGE, PURPLE = "#2864a5", "#b4491b", "#7653a6"
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC",
                        "Noto Sans CJK SC", "Source Han Sans CN", "Noto Sans CJK JP"],
    "font.size": 11, "axes.unicode_minus": False,
    "figure.figsize": (10, 3.2), "figure.dpi": 105, "savefig.dpi": 130,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.17,
    "axes.titleweight": "bold", "axes.titlepad": 9, "legend.frameon": False,
})


def read_wav(path, channel):
    """读取指定声道，将整数采样值换算为浮点数。"""
    rate, raw = wavfile.read(str(path))
    tracks = raw[:, None] if raw.ndim == 1 else raw
    channels = tracks.shape[1]
    if not isinstance(channel, (int, np.integer)) or not 0 <= channel < channels:
        raise ValueError(f"声道编号应在 0 到 {channels - 1} 之间")
    if rate <= 0 or len(raw) < 2:
        raise ValueError("采样率无效或录音不足两个采样点")

    # 24 位采样会存放在 32 位整数的高位，实际位宽从文件头读取。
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


def hann(length):
    """生成周期型汉宁窗。"""
    return np.hanning(length + 1)[:-1]


def spectrum(values, window, length):
    """返回加窗后的单边振幅谱和复数系数。"""
    coeffs = np.fft.rfft(values * window, n=length)
    amps = np.abs(coeffs) / window.sum()
    # 直流分量和偶数长度时的最高频点不需要翻倍。
    if length % 2 == 0:
        amps[1:-1] *= 2
    else:
        amps[1:] *= 2
    return amps, coeffs


def db(amplitude):
    """以 1 为参考值换算分贝，避免对零取对数。"""
    return 20 * np.log10(np.maximum(amplitude, 1e-12))


def wrap_phase(angle):
    """将相位折回到左闭右开区间 [-π, π)。"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


# 一、读取文件，按时间截取采样点
base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
source = base_dir / Path(WAV_PATH).expanduser()
if not source.is_file():
    raise FileNotFoundError(f"找不到 {source}，请检查文件路径。")
if WINDOW not in ("hann", "rect"):
    raise ValueError("窗函数只能选汉宁窗或矩形窗")
if not isinstance(PAD_FACTOR, (int, np.integer)) or PAD_FACTOR < 1:
    raise ValueError("补零倍数应为正整数")
if not 0 <= PEAK_RATIO < 1:
    raise ValueError("谱峰门限比例应大于等于 0 且小于 1")
durations = [DURATION_S, CONTEXT_S, FRAME_MS, HOP_MS]
if not np.isfinite([START_S, *durations]).all() or START_S < 0 or min(durations) <= 0:
    raise ValueError("起点须非负，分析时长、显示时长、窗长和帧移都须为正的有限数值")

fs, samples, channels, encoding = read_wav(source, CHANNEL)
upper = fs / 2 if MAX_HZ is None else min(float(MAX_HZ), fs / 2)
if not np.isfinite(upper) or upper <= 0:
    raise ValueError("显示频率上限必须为正数")

start = round(fs * START_S)
stop = min(len(samples), start + round(fs * DURATION_S))
x = samples[start:stop]
N = len(x)
if N < 2:
    raise ValueError(f"录音长 {len(samples)/fs:.6f} 秒，选区不足两个采样点，请检查起点和时长。")

print(f"文件 {source.name}，{encoding}采样，采样率 {fs} 赫兹")
print(f"共 {channels} 个声道，选取声道 {CHANNEL}，每声道 {len(samples):,} 点")
print(f"全长 {len(samples)/fs:.6f} 秒，选区 [{start/fs:.6f}, {stop/fs:.6f}) 秒，共 {N:,} 点")
print(f"前 8 个采样值 {np.round(x[:8], 5)}")
if not np.any(x):
    print("选区内全是静音。请参考波形图调整起点。")

out = base_dir / "wav_results" / f"{source.stem}_ch{CHANNEL}_{start}-{stop}_{WINDOW}"
out.mkdir(parents=True, exist_ok=True)

# 二、对照整段波形和选区细节。长录音只显示选区附近的波形。
span = min(len(samples), max(N, round(CONTEXT_S * fs)))
left = max(0, min((start + stop - span) // 2, len(samples) - span))
context = samples[left:left + span]
time_range = (left / fs, (left + span) / fs)

fig, (ax, detail) = plt.subplots(2, 1, num="波形与选区", figsize=(10, 5.2), layout="constrained")
ax.plot((left + np.arange(span)) / fs, context, lw=0.65, color=BLUE)
ax.axvspan(start / fs, stop / fs, color=ORANGE, alpha=0.18)
ax.plot(np.arange(start, stop) / fs, x, lw=0.65, color=ORANGE)
ax.set(title="橙色为选中的分析区间", xlabel="文件时间（秒）", ylabel="采样值", xlim=time_range)
detail.plot(np.arange(N) * 1000 / fs, x, lw=0.85, color=ORANGE)
detail.set(xlabel="选区内时间（毫秒）", ylabel="采样值", xlim=(0, N * 1000 / fs))
fig.savefig(out / "01_waveform.png")

# 三、先不加窗、不补零，用定义式核对一个非直流频点
t0 = perf_counter()
X = np.fft.rfft(x)
elapsed = perf_counter() - t0
f_raw = np.fft.rfftfreq(N, d=1/fs)
k_test = 1 + int(np.argmax(np.abs(X[1:])))
check = np.sum(x * np.exp(-2j * np.pi * k_test * np.arange(N) / N))
err = abs(X[k_test] - check)
print(f"\n快速傅里叶变换共 {len(X)} 个频点，间距 {fs/N:.4f} 赫兹，耗时 {elapsed*1000:.3f} 毫秒")
print(f"格点编号 {k_test}，频率 {f_raw[k_test]:.3f} 赫兹")
print(f"按定义计算 {check:.6f}，快速傅里叶变换 {X[k_test]:.6f}，误差 {err:.3e}")
assert np.isclose(check, X[k_test], rtol=1e-7, atol=1e-10 * max(1, np.abs(x).sum()))

# 四、用相同的频率格点比较矩形窗和汉宁窗
L = N * PAD_FACTOR
freq = np.fft.rfftfreq(L, d=1/fs)
rect_amp, rect_X = spectrum(x, np.ones(N), L)
hann_amp, hann_X = spectrum(x, hann(N), L)
if WINDOW == "hann":
    amp, Xw, window_name = hann_amp, hann_X, "汉宁窗"
else:
    amp, Xw, window_name = rect_amp, rect_X, "矩形窗"

print(f"\n观察 {N/fs:.5f} 秒，实际采样 {N} 点，变换长度 {L} 点")
print(f"格点间距从 {fs/N:.4f} 赫兹变为 {fs/L:.4f} 赫兹")
print(f"选区均值 {np.mean(x):.7f}，后续使用{window_name}")

# 放大最强分量附近的频谱，圆点表示补零前的格点。
visible = freq <= upper
center = freq[np.argmax(amp[visible])]
radius = max(15 * fs / N, upper * 0.01)
lo, hi = max(0, center - radius), min(upper, center + radius)
local = (freq >= lo) & (freq <= hi)
dots = local & (np.arange(len(freq)) % PAD_FACTOR == 0)
fig, ax = plt.subplots(num="窗函数对比", figsize=(10, 3.7), layout="constrained")
for values, color, style, name in [(rect_amp, BLUE, "-", "矩形窗"), (hann_amp, PURPLE, "--", "汉宁窗")]:
    ax.plot(freq[local], db(values[local]), style, color=color, lw=1.7, label=name)
    ax.scatter(freq[dots], db(values[dots]), color=color, s=18, zorder=3)
ceiling = db(max(rect_amp[local].max(), hann_amp[local].max()))
ax.set(title="同一段声音在两种窗函数下的频谱", xlim=(lo, hi), ylim=(ceiling-68, ceiling+9),
       xlabel="频率（赫兹）", ylabel="振幅（分贝，参考值为 1）")
ax.legend(ncol=2, loc="upper right")
fig.savefig(out / "02_windows.png")

# 五、找出超过门限的局部峰，按振幅从大到小排列
threshold = PEAK_RATIO * amp.max()
peaks = np.flatnonzero((amp[1:-1] > amp[:-2]) & (amp[1:-1] >= amp[2:])) + 1
peaks = peaks[amp[peaks] > threshold]
peaks = peaks[np.argsort(-amp[peaks], kind="stable")]
cos_phase = wrap_phase(np.angle(Xw[peaks]))
sin_phase = wrap_phase(cos_phase + np.pi / 2)
print(f"\n共检测到 {len(peaks)} 个候选峰，门限为最大振幅的 {PEAK_RATIO:.0%}。")
if peaks.size:
    print("频率单位为赫兹，相位单位为弧度，相对分贝以最强候选峰为参考。")
    print("序号     格点        频率         振幅  相对分贝    余弦相位    正弦相位")
    for j, k in enumerate(peaks[:10]):
        rel = db(amp[k] / amp[peaks[0]])
        print(f"{j+1:4d} {k:8d} {freq[k]:11.2f} {amp[k]:12.6f} {rel:9.2f} "
              f"{cos_phase[j]:11.4f} {sin_phase[j]:11.4f}")
else:
    print("未找到超过门限的局部峰，请检查静音、直流分量和门限。")

shown = peaks[freq[peaks] <= upper]
fig, ax = plt.subplots(num="单边振幅谱", layout="constrained")
ax.plot(freq[visible], amp[visible], color=BLUE, lw=1.05, label="单边振幅谱")
ax.axhline(threshold, lw=1, ls="--", color="#616f80", label="筛选门限")
if shown.size:
    ax.scatter(freq[shown], amp[shown], s=26, color=ORANGE, edgecolors="white",
               lw=0.4, zorder=3, label="局部峰")
    k = shown[0]
    ax.annotate(f"{freq[k]:.2f} 赫兹", (freq[k], amp[k]), xytext=(0, 9),
                textcoords="offset points", ha="right" if freq[k] > upper/2 else "left",
                color=ORANGE, weight="bold")
ax.set(title="选区的单边振幅谱和候选峰", xlabel="频率（赫兹）", ylabel="振幅",
       xlim=(0, upper), ylim=(0, max(1e-8, 1.28 * amp[visible].max())))
ax.legend(ncol=3, loc="upper right", fontsize=9)
fig.savefig(out / "03_spectrum.png")

# 六、短时傅里叶变换。移动汉宁窗，对每帧重复上面的频谱计算。
W = min(span, max(2, round(FRAME_MS * fs / 1000)))
H = max(1, round(HOP_MS * fs / 1000), (span + 1999) // 2000)  # 最多显示 2000 帧
fft_len = max(2048, 1 << (2 * W - 1).bit_length())
win = hann(W)
padded = np.pad(context, (W // 2, W - 1 - W // 2))
centers = np.arange(0, span, H)
times = (centers + left) / fs
bins = np.fft.rfftfreq(fft_len, d=1/fs)
bins = bins[bins <= upper]
tf_amp = np.empty((len(bins), len(times)), dtype=np.float32)
for j, i in enumerate(centers):
    frame_amp, _ = spectrum(padded[i:i+W], win, fft_len)
    tf_amp[:, j] = frame_amp[:len(bins)]

print(f"\n每帧 {W} 点（{1000*W/fs:.2f} 毫秒），实际帧移 {H} 点（{1000*H/fs:.2f} 毫秒）")
print(f"每帧变换长度 {fft_len}，绘制 {len(bins)} 个频点 × {len(times)} 帧")

levels = db(tf_amp)
ceiling = float(levels.max())
if ceiling <= -220:
    ceiling = 0
dt, df = H / fs, fs / fft_len
fig, ax = plt.subplots(num="时频图", figsize=(10, 4.5), layout="constrained")
im = ax.imshow(levels, origin="lower", aspect="auto", interpolation="nearest",
               extent=(times[0]-dt/2, times[-1]+dt/2, -df/2, bins[-1]+df/2),
               cmap="magma", vmin=ceiling-65, vmax=ceiling)
ax.grid(False)
for boundary in (start / fs, stop / fs):
    ax.axvline(boundary, ls="--", lw=1.3, color="#87e7ef")

# 在选区的 10%、50%、90% 处，标出最强的非直流频点。
query = (start + np.array([0.1, 0.5, 0.9]) * N) / fs
frame_ids = sorted({int(np.argmin(abs(times - sec))) for sec in query})
print("所选帧的最强非直流频点（分贝参考值为 1）")
for j in frame_ids:
    band = tf_amp[1:, j]
    if not band.size or not band.max():
        print(f"{times[j]:.4f} 秒  无可报告的非直流峰")
        continue
    k = 1 + int(np.argmax(band))
    ax.scatter(times[j], bins[k], s=52, facecolors="none", edgecolors="#89ffed", lw=1.6)
    print(f"{times[j]:.4f} 秒  {bins[k]:8.2f} 赫兹  {db(tf_amp[k, j]):7.2f} 分贝")

ax.set(title="颜色越亮，振幅越大。两条虚线标出选区", xlim=time_range, ylim=(0, upper),
       xlabel="文件时间（秒）", ylabel="频率（赫兹）")
fig.colorbar(im, ax=ax, label="振幅（分贝，参考值为 1）")
fig.savefig(out / "04_spectrogram.png")

# 七、核对计算结果，按需导出数据
assert N == stop - start and len(freq) == L // 2 + 1
assert np.allclose(freq[::PAD_FACTOR], f_raw)
assert np.allclose(rect_X[::PAD_FACTOR], X, atol=1e-8, rtol=1e-7)
assert np.all((-np.pi <= cos_phase) & (cos_phase < np.pi))
assert np.all((-np.pi <= sin_phase) & (sin_phase < np.pi))
assert tf_amp.shape == (len(bins), len(times))
assert np.isfinite(amp).all() and np.isfinite(tf_amp).all()

results = dict(sample_rate=fs, channel=CHANNEL, interval_s=(start/fs, stop/fs),
               frequency_hz=freq, amplitude=amp, complex_spectrum=Xw, peak_bins=peaks,
               cosine_phase_rad=cos_phase, sine_phase_rad=sin_phase,
               frame_times_s=times, frame_freq_hz=bins, frame_amplitude=tf_amp)

if EXPORT_CSV:
    np.savetxt(out / "spectrum.csv", np.column_stack((freq, amp, Xw.real, Xw.imag)),
               header="频率（赫兹）,振幅,实部,虚部", delimiter=",", comments="", encoding="utf-8-sig")
    np.savetxt(out / "peaks.csv", np.column_stack((peaks, freq[peaks], amp[peaks], cos_phase, sin_phase)),
               header="格点编号,频率（赫兹）,振幅,余弦相位（弧度）,正弦相位（弧度）",
               delimiter=",", comments="", encoding="utf-8-sig", fmt=["%d", "%.9f", "%.10g", "%.9f", "%.9f"])
    print("已导出频谱表和谱峰表。")

print(f"四张图已保存到 {out}")
if plt.get_backend().lower() != "agg":
    plt.show()
