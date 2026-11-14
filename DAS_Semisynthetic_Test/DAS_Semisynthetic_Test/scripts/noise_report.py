from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
SPLITS = ('train', 'val', 'test')


def _db(x):
    x = np.asarray(x, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(x > 0, 10 * np.log10(x), np.nan)


def _q(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return np.quantile(v, [.05, .25, .5, .75, .95]) if len(v) else np.full(5, np.nan)


def _fmt(x):
    return f'{x:.4g}' if np.isfinite(x) else '未定义'


def _save(fig, directory, name, files):
    path = directory / name
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    files.append('figures/' + name)


def _hist(ax, data, title, logx=False):
    data = np.asarray(data, float)
    data = data[np.isfinite(data)]
    if logx:
        positive = data[data > 0]
        if len(positive) and positive.min() < positive.max():
            ax.hist(positive, bins=np.geomspace(positive.min(), positive.max(), 50))
            ax.set_xscale('log')
            ax.set_xticks(np.geomspace(positive.min(), positive.max(), 3))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.2g'))
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f'{title}（对数轴；非正值 {len(data)-len(positive)}）')
    else:
        ax.hist(data, bins=50)
        ax.set_title(title)
    ax.set_ylabel('数量')


def _split_local_psd(psd, low):
    low = np.asarray(low, dtype=bool)
    if len(psd) != len(low):
        raise ValueError('local PSD 与分组掩码数量不一致')
    return {flag: psd[low == flag] for flag in (True, False)}


def self_check():
    psd = np.array([[1., 2.], [4., 8.], [4., 8.], [4., 8.]])
    groups = _split_local_psd(psd, [True, False, False, False])
    assert len(groups[True]) == 1 and len(groups[False]) == 3
    assert np.array_equal(np.median(groups[True], axis=0), [1., 2.])
    assert np.array_equal(np.median(groups[False], axis=0), [4., 8.])


def render_report(output: Path, source_root: Path) -> dict:
    output, source_root = Path(output), Path(source_root)
    (output / 'metric_guide.md').write_bytes(Path(__file__).with_name('noise_metric_guide.md').read_bytes())
    figdir = output / 'figures'
    figdir.mkdir(exist_ok=True)
    sample = pd.read_csv(output / 'sample_metrics.csv')
    windows = pd.read_csv(output / 'window_metrics.csv')
    channels = pd.read_csv(output / 'channel_metrics.csv')
    spatial = pd.read_csv(output / 'spatial_metrics.csv')
    cases = pd.read_csv(output / 'selected_cases.csv')
    groups = pd.read_csv(output / 'group_summary.csv')
    results = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation.json').read_text(encoding='utf-8'))
    manifest = pd.read_csv(source_root / 'dataset' / 'manifest.csv')
    low = windows['low_truth_power'].astype(str).str.lower().isin(['true', '1', '1.0'])
    windows = windows.assign(_low=low)
    for row in groups.itertuples(index=False):
        subset = windows[windows.window_samples == row.window_samples]
        if row.split != 'all':
            subset = subset[subset.split == row.split]
        if row.truth_group != 'all':
            subset = subset[subset._low == (row.truth_group == 'low_truth')]
        if row.category != 'all':
            subset = subset[subset.category == row.category]
        observed = (len(subset), len(subset[['split', 'local_index']].drop_duplicates()), int((subset.local_snr_db < 0).sum()), int((subset.local_snr_db < -10).sum()))
        expected = (int(row.n_windows), int(row.n_samples), int(row.n_below0), int(row.n_below_minus10))
        if observed != expected:
            raise ValueError(f'group_summary 与窗口表不一致: {row.split} {row.window_samples} {row.truth_group} {row.category}: {observed} != {expected}')
    files = []

    # 全量幅值直方图，共用边界和精确计数。
    with np.load(output / 'histogram.npz') as h:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key, title in zip(axes, ('signed', 'absolute'), ('有符号振幅', '绝对振幅')):
            edges, counts = h[key + '_edges'], h[key + '_counts']
            ax.stairs(counts, edges)
            ax.set_yscale('log'); ax.set_title(title); ax.set_xlabel('数据集归一化幅值'); ax.set_ylabel('元素数（对数轴）')
        fig.tight_layout(); _save(fig, figdir, 'amplitude_histogram.png', files)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    tr = sample[sample.split == 'train']
    tw = windows[(windows.split == 'train') & (windows.window_samples == 256)]
    for row, data in enumerate((tr, tw)):
        for col, field in enumerate(('noise_rms', 'noise_excess_kurtosis', 'noise_abs_p99', 'noise_abs_p99_9')):
            _hist(axes[row, col], data[field], ('样本' if row == 0 else '8×256 窗口') + ' ' + field, field != 'noise_excess_kurtosis')
    fig.tight_layout(); _save(fig, figdir, 'time_distributions.png', files)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    temporal_ratios = {}
    for ax, split in zip(axes, SPLITS):
        curves = []
        temporal_ratios[split] = []
        for idx in sample.loc[sample.split == split, 'local_index']:
            with np.load(output / 'arrays' / f'{split}_{int(idx):03d}.npz') as z:
                f = z['psd_frequencies_hz']; curves.append(z['sample_psd'])
                rms = z['sliding_rms']; median = np.median(rms)
                temporal_ratios[split].append(float(np.max(rms) / median) if median > 0 else np.nan)
        quant = np.quantile(np.asarray(curves), [.05, .25, .5, .75, .95], axis=0)
        ax.fill_between(f, _db(quant[0]), _db(quant[4]), alpha=.15, label='P5至P95')
        ax.fill_between(f, _db(quant[1]), _db(quant[3]), alpha=.3, label='P25至P75')
        ax.plot(f, _db(quant[2]), lw=1, label='中位数'); ax.set_title(split); ax.set_xlabel('频率 (Hz)'); ax.set_ylabel('PSD (dB re 1 unit²/Hz)'); ax.legend(fontsize=8)
    fig.tight_layout(); _save(fig, figdir, 'psd_overview.png', files)

    bands = ('0_1', '1_5', '5_20', '20_40', '40_100', '100_200')
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    axes[0].boxplot([tr[f'band_{b}_fraction'].dropna() for b in bands], tick_labels=bands, showfliers=True)
    axes[0].set_title('训练集频带占比'); axes[0].set_xlabel('频带 (Hz)'); axes[0].set_ylabel('功率占比')
    axes[1].boxplot([tr[x].dropna() for x in ('fk_all_entropy', 'fk_all_top1pct_fraction', 'fk_all_directional_balance')], tick_labels=['谱熵', '前1%功率', '方向平衡'], showfliers=True)
    axes[1].set_title('训练集 FK 指标')
    band_data = [tr[f'band_{b}_power'].dropna() for b in bands]
    axes[2].boxplot(band_data, tick_labels=bands, showfliers=True)
    if all(len(v) and (v > 0).all() for v in band_data): axes[2].set_yscale('log')
    axes[2].set_title('训练集频带功率'); axes[2].set_xlabel('频带 (Hz)'); fig.tight_layout(); _save(fig, figdir, 'spectral_fk_overview.png', files)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, length in enumerate((256, 512)):
        subset = windows[(windows.split == 'train') & (windows.window_samples == length)]
        for col, (field, label) in enumerate((('noise_rms', '噪声 RMS'), ('local_snr_db', '局部 SNR (dB)'))):
            vals = [subset.loc[subset._low == flag, field].replace([np.inf, -np.inf], np.nan).dropna() for flag in (True, False)]
            axes[row, col].boxplot(vals, tick_labels=[f'低真值\nn={len(vals[0])}', f'其余\nn={len(vals[1])}'], showfliers=True)
            axes[row, col].set_title(f'8×{length} {label}')
            if field == 'noise_rms' and all(len(v) and (v > 0).all() for v in vals): axes[row, col].set_yscale('log')
    fig.tight_layout(); _save(fig, figdir, 'truth_group_comparison.png', files)

    # 样本级空间分布来自完整样本，并保留各样本的相关值。
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    _hist(axes[0], tr['spatial_adjacent_abs_corr_median'], '训练集相邻道绝对相关中位数')
    lag = spatial[(spatial.split == 'train') & (spatial.row_type == 'lag_pair')]
    _hist(axes[1], lag['lag_s'], '训练集互相关峰值 lag (s)')
    fig.tight_layout(); _save(fig, figdir, 'spatial_overview.png', files)

    # 局部 PSD 按窗口原有边界分组，先在线性域聚合。
    local_psd_comparison_groups = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, length in zip(axes, (256, 512)):
        grouped = {True: [], False: []}
        for idx in sample.loc[sample.split == 'train', 'local_index']:
            w = windows[(windows.split == 'train') & (windows.local_index == idx) & (windows.window_samples == length)].sort_values(['channel_start', 'time_start_sample'])
            with np.load(output / 'arrays' / f'train_{int(idx):03d}.npz') as z:
                f = z[f'local_frequencies_{length}_hz']; p = z[f'local_psd_{length}'].reshape(-1, len(f))
                if len(p) != len(w): raise ValueError(f'local PSD 与窗口数量不一致: train {idx} {length}')
                mask = w._low.to_numpy(dtype=bool)
                parts = _split_local_psd(p, mask)
                for flag in (True, False): grouped[flag].append(parts[flag])
        local_psd_comparison_groups[str(length)] = {}
        expected = windows[(windows.split == 'train') & (windows.window_samples == length)]
        for flag, label, key in ((True, '低真值', 'low_truth'), (False, '其余', 'other_truth')):
            data = np.concatenate(grouped[flag])
            expected_count = int((expected._low == flag).sum())
            if len(data) != expected_count:
                raise AssertionError(f'局部 PSD 分组数量不一致: {length} {key}: {len(data)} != {expected_count}')
            median = np.median(data, axis=0) if len(data) else None
            local_psd_comparison_groups[str(length)][key] = {
                'n_windows': len(data),
                'median_psd_linear_sum': float(median.sum()) if median is not None else None,
                'median_psd_linear_max': float(median.max()) if median is not None else None,
            }
            if median is not None: ax.plot(f, _db(median), label=f'{label} n={len(data)}')
        ax.set_title(f'8×{length} 局部 PSD 中位数'); ax.set_xlabel('频率 (Hz)'); ax.set_ylabel('PSD (dB re 1 unit²/Hz)')
        if ax.get_legend_handles_labels()[0]: ax.legend()
    fig.tight_layout(); _save(fig, figdir, 'local_psd_comparison.png', files)

    arrays = {s: (np.load(source_root / 'dataset' / f'{s}_x.npy', mmap_mode='r'), np.load(source_root / 'dataset' / f'{s}_y.npy', mmap_mode='r')) for s in SPLITS}
    for case in cases.itertuples(index=False):
        split, idx = case.split, int(case.local_index)
        n = arrays[split][0][idx].astype(np.float64) - arrays[split][1][idx].astype(np.float64)
        w = windows[(windows.split == split) & (windows.local_index == idx) & (windows.window_samples == 256)]
        c = channels[(channels.split == split) & (channels.local_index == idx)].sort_values('channel')
        sr = spatial[(spatial.split == split) & (spatial.local_index == idx) & (spatial.row_type == 'lag_pair')]
        m = manifest[(manifest.split == split) & (manifest.local_index == idx)].iloc[0]
        seams = [int(x)/400 for x in str(m.noise_seam_samples).split(';') if x.strip().isdigit()]
        with np.load(output / 'arrays' / f'{split}_{idx:03d}.npz') as z:
            fig, ax = plt.subplots(2, 3, figsize=(15, 8))
            im = ax[0,0].imshow(n, aspect='auto', origin='lower', extent=(0, 10.24, 0, 128), cmap='seismic', vmin=-np.max(np.abs(n)), vmax=np.max(np.abs(n)))
            fig.colorbar(im, ax=ax[0,0]); ax[0,0].set_title('噪声波场'); ax[0,0].set_xlabel('时间 (s)'); ax[0,0].set_ylabel('通道')
            ax[0,1].plot(np.arange(n.shape[1])/400, n[64], lw=.5); ax[0,1].set_title('通道索引 64'); ax[0,1].set_xlabel('时间 (s)')
            for a in (ax[0,0], ax[0,1]):
                for t in seams: a.axvline(t, color='black', lw=.5, ls='--')
            _hist(ax[0,2], n.ravel(), '样本振幅')
            ax[1,0].plot(c.channel, c.noise_rms); ax[1,0].set_title('逐道 RMS'); ax[1,0].set_xlabel('通道')
            im=ax[1,1].imshow(z['correlation'], origin='lower', cmap='coolwarm', vmin=-1, vmax=1); fig.colorbar(im, ax=ax[1,1]); ax[1,1].set_title('零时延相关')
            _hist(ax[1,2], sr['lag_s'], '互相关峰值 lag (s)')
            fig.suptitle(f'{split}[{idx}]：波场和空间结构，虚线为接缝位置'); fig.tight_layout(); _save(fig, figdir, f'{split}_{idx:03d}_wave_space.png', files)

            fig, ax = plt.subplots(2, 3, figsize=(16, 8))
            sep=z['spatial_separations']; ax[0,0].fill_between(sep,z['correlation_p05'],z['correlation_p95'],alpha=.2,label='P5至P95'); ax[0,0].fill_between(sep,z['correlation_p25'],z['correlation_p75'],alpha=.3,label='P25至P75'); ax[0,0].plot(sep,z['correlation_median'],label='有符号中位数'); ax[0,0].plot(sep,z['abs_correlation_median'],label='绝对值中位数'); ax[0,0].set_xlabel('通道间隔'); ax[0,0].legend(fontsize=7)
            power=z['fk_power'].T; peak=np.max(power); fkdb=_db(power / peak) if peak > 0 else np.full_like(power,np.nan); finite=fkdb[np.isfinite(fkdb)]; floor=float(np.min(finite)) if len(finite) else -1
            im=ax[0,1].pcolormesh(z['fk_wavenumbers_cycles_per_channel'], z['fk_frequencies_hz'], fkdb, shading='nearest', cmap='viridis', vmin=floor, vmax=0); fig.colorbar(im,ax=ax[0,1],label='相对峰值 dB'); ax[0,1].set_title('FK 谱形'); ax[0,1].set_xlabel('cycles/channel'); ax[0,1].set_ylabel('Hz')
            t=z['sliding_center_s']; rms=z['sliding_rms']; im=ax[0,2].pcolormesh(t, np.arange(rms.shape[0]), rms, shading='nearest'); fig.colorbar(im,ax=ax[0,2]); ax[0,2].set_title('逐道滑动 RMS'); ax[0,2].set_xlabel('时间 (s)')
            f=z['time_frequencies_hz']; tp=z['time_psd']; med=z['time_psd_channel_median'];
            for a, p, title in ((ax[1,0],tp[64], '通道索引 64时频 PSD'),(ax[1,1],med,'跨道 PSD 中位数')):
                im=a.pcolormesh(t,f,_db(p).T,shading='auto'); fig.colorbar(im,ax=a,label='dB re 1 unit²/Hz'); a.set_title(title); a.set_xlabel('时间 (s)'); a.set_ylabel('Hz')
            for lo,hi,alpha,label in (('p05','p95',.15,'P5至P95'),('p25','p75',.3,'P25至P75')): ax[1,2].fill_between(t,z['time_power_channel_'+lo],z['time_power_channel_'+hi],alpha=alpha,label=label)
            ax[1,2].set_title('跨道功率区间'); ax[1,2].set_xlabel('时间 (s)'); ax[1,2].set_ylabel('unit²'); ax[1,2].legend()
            fig.suptitle(f'{split}[{idx}]：空间、FK 和时间变化'); fig.tight_layout(); _save(fig, figdir, f'{split}_{idx:03d}_spectra_time.png', files)
        # RMS 突出窗口及其位置、真值功率与 SNR。
        top=w.sort_values('noise_rms',ascending=False).head(5)
        fig, axes=plt.subplots(1, 2, figsize=(14,3)); ax=axes[0]; ax.imshow(n,aspect='auto',origin='lower',extent=(0,10.24,0,128),cmap='seismic',vmin=-np.max(np.abs(n)),vmax=np.max(np.abs(n)))
        grid=w.sort_values(['channel_start', 'time_start_sample']).noise_rms.to_numpy().reshape(16, 16)
        im=axes[1].imshow(grid, origin='lower', aspect='auto', extent=(0,10.24,0,128)); fig.colorbar(im,ax=axes[1]); axes[1].set_title('8×256 非重叠窗口 RMS'); axes[1].set_xlabel('时间 (s)'); axes[1].set_ylabel('通道')
        from matplotlib.patches import Rectangle
        for row in top.itertuples(): ax.add_patch(Rectangle((row.time_start_s,row.channel_start),row.time_stop_s-row.time_start_s,8,fill=False,edgecolor='yellow',lw=1))
        ax.set_title(f'{split}[{idx}] RMS 最高的五个 8×256 窗口'); ax.set_xlabel('时间 (s)'); ax.set_ylabel('通道'); fig.tight_layout(); _save(fig,figdir,f'{split}_{idx:03d}_windows.png',files)

    lines=['# 数据集噪声特征分析','', ('本次为三样本试算，不能代表全量数据。' if results.get('run_mode') == 'pilot' else '本次为全量样本分析。'), '', f'数据集包含 {len(sample)} 个样本：' + '、'.join(f'{s} {sum(sample.split == s)} 个' for s in SPLITS) + '。训练集为主体，验证集和测试集单独列示。噪声定义为存储数组转为 float64 后的 $N=X-Y$，幅值单位为数据集归一化幅值，包含存储量化影响。','', '各指标的含义、公式、单位、统计区域及边界情况见[指标说明与计算方式](metric_guide.md)。', '', '## 时域']
    for split in SPLITS:
        d=sample[sample.split==split]; q=_q(d.noise_rms); k=_q(d.noise_excess_kurtosis)
        lines.append(f'{split}：样本噪声 RMS 中位数 {_fmt(q[2])}，P5至P95 为 {_fmt(q[0])}至{_fmt(q[4])}；超额峰度中位数 {_fmt(k[2])}，P5至P95 为 {_fmt(k[0])}至{_fmt(k[4])}。')
    lines += ['', '![全量振幅直方图](figures/amplitude_histogram.png)', '![时域分布](figures/time_distributions.png)', '', '## 频域', 'Welch 使用 400 Hz、周期 Hann、1024 点窗、512 点重叠，不去趋势；跨样本分位数先在线性 PSD 上计算，再转 dB。零功率不转 dB。unit 表示数据集归一化幅值，PSD 的 dB 参考值为 1 unit²/Hz。']
    for split in SPLITS:
        d=sample[sample.split==split]; q=_q(d.spectral_centroid_hz); band=', '.join(f'{b.replace("_", "至")} Hz {_fmt(_q(d[f"band_{b}_fraction"])[2])}' for b in bands)
        lines.append(f'{split}：非 DC 频谱质心中位数 {_fmt(q[2])} Hz；各频带功率占比中位数：{band}。')
    lines += ['', '![PSD](figures/psd_overview.png)', '![频带及 FK](figures/spectral_fk_overview.png)', '', '## 空间与 FK']
    for split in SPLITS:
        d=sample[sample.split==split]; lines.append(f'{split}：相邻道绝对相关中位数的样本中位数 {_fmt(_q(d.spatial_adjacent_abs_corr_median)[2])}；FK 全频谱熵中位数 {_fmt(_q(d.fk_all_entropy)[2])}，前 1% 谱点功率占比中位数 {_fmt(_q(d.fk_all_top1pct_fraction)[2])}，方向平衡中位数 {_fmt(_q(d.fk_all_directional_balance)[2])}。')
    lines += ['', '![空间分布](figures/spatial_overview.png)', '相关系数先逐道去时间均值；lag 在 ±128 点搜索。FK 使用周期 Hann 二维窗，谱图为相对各样本峰值的 dB，不能比较不同样本的幅值。通道序号仅表示数组顺序。', '', '## 低真值区域与时间变化', '低真值指窗口真值平均功率低于所属完整样本的真值平均功率；SNR 分类与此分组分别计算。窗口相互相关，下表为描述统计。', '', '| split | 窗口 | 分组 | 窗口数 | 样本数 | 噪声 RMS 中位数 | 5 至 20 Hz 占比中位数 | 20 至 40 Hz 占比中位数 | SNR<0 dB | SNR<-10 dB |', '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in SPLITS:
        for length in (256,512):
            for flag,label in ((True,'低真值'),(False,'其余')):
                d=windows[(windows.split==split)&(windows.window_samples==length)&(windows._low==flag)]; count=len(d); snr=d.local_snr_db
                lines.append(f'| {split} | 8×{length} | {label} | {count} | {d.local_index.nunique()} | {_fmt(_q(d.noise_rms)[2])} | {_fmt(_q(d.band_5_20_fraction)[2])} | {_fmt(_q(d.band_20_40_fraction)[2])} | {int((snr<0).sum())}/{count} | {int((snr < -10).sum())}/{count} |')
    lines += ['', '![区域对照](figures/truth_group_comparison.png)', '![局部频谱对照](figures/local_psd_comparison.png)', '局部谱按不重叠窗口计算。', '', '## 时间变化', '滑动 RMS 使用 256 点窗、128 点步长、无补齐。各样本先计算全部通道和时间窗口的 RMS 最大值与中位数之比，再按 split 汇总：']
    for split in SPLITS:
        q = _q(temporal_ratios[split])
        lines.append(f'{split}：该比值的样本中位数为 {_fmt(q[2])}，P5 至 P95 为 {_fmt(q[0])} 至 {_fmt(q[4])}。')
    lines += ['短窗频谱不用于精确定位窄带峰。', '', '## 代表样本', '通道及时间采样点索引从 0 起，窗口范围采用左闭右开的 [开始,结束) 约定。']
    for case in cases.itertuples(index=False):
        split,idx=case.split,int(case.local_index); lines += ['',f'### {split}[{idx}]',f'选择依据：{case.reasons}。',f'![波场及空间](figures/{split}_{idx:03d}_wave_space.png)',f'![频谱及时变](figures/{split}_{idx:03d}_spectra_time.png)',f'![突出窗口](figures/{split}_{idx:03d}_windows.png)','', '| 通道范围 | 时间范围 (s) | 噪声 RMS | 真值功率 | 局部 SNR (dB) |','|---|---|---:|---:|---:|']
        d=windows[(windows.split==split)&(windows.local_index==idx)&(windows.window_samples==256)].sort_values('noise_rms',ascending=False).head(5)
        for row in d.itertuples(): lines.append(f'| {row.channel_start}至{row.channel_stop} | {row.time_start_s:.2f}至{row.time_stop_s:.2f} | {_fmt(row.noise_rms)} | {_fmt(row.signal_power)} | {_fmt(row.local_snr_db)} |')
    lines += ['', '## 参数与核验', f'完整参数和输入哈希见 [results.json](results.json)，核验状态与误差见 [validation.json](validation.json)。报告生成时状态为 {validation.get("status", "未记录")}，已处理 {validation.get("samples_processed", "未记录")} 个样本、{validation.get("unique_windows", "未记录")} 个窗口。', '', '样本幅值受共同归一化因子影响，不能据此比较现场物理噪声强弱。接缝仅标记位置；本分析不推断接缝成因、物理速度或模型恢复效果。', '', '在数据包根目录执行；以下输出目录必须不存在：', '', '```powershell', 'python -B -W error scripts/analyze_noise_characteristics.py --output-dir outputs/noise_characteristics_recheck', 'python -B -W error scripts/verify_noise_characteristics.py --results-dir outputs/noise_characteristics_recheck --output-json outputs/noise_characteristics_recheck/independent_acceptance.json', '```', '']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    update_validation_section(output)
    return {'figure_files':files, 'report_file':'report.md', 'metric_guide_file':'metric_guide.md', 'local_psd_comparison_groups':local_psd_comparison_groups}



def update_validation_section(output: Path) -> None:
    """Refresh the verification paragraph without regenerating figures."""
    output = Path(output)
    validation = json.loads((output / 'validation.json').read_text(encoding='utf-8'))
    path = output / 'report.md'
    report = path.read_text(encoding='utf-8')
    start = report.index('## 参数与核验\n') + len('## 参数与核验\n')
    end = report.index('\n样本幅值受共同归一化因子影响', start)
    checks = validation.get('per_sample_check_maxima', {})
    names = (('baseline_power_max_relative_error', '既有窗口功率最大相对误差'),
             ('baseline_snr_max_abs_error_db', '既有窗口 SNR 最大绝对误差 (dB)'),
             ('fk_parseval_relative_error', 'FK Parseval 最大相对误差'))
    details = '；'.join(f'{label} {_fmt(float(checks[key]))}' for key, label in names if checks.get(key) is not None)
    paragraph = (f'\n完整参数和输入哈希见 [results.json](results.json)，核验详情见 [validation.json](validation.json)。'
                 f'当前状态为 {validation.get("status", "未记录")}；已处理 {validation.get("samples_processed", "未记录")} 个样本、'
                 f'{validation.get("unique_windows", "未记录")} 个窗口。' + (details + '。' if details else ''))
    for key, label in (('independent_acceptance', '独立数值验收'), ('spatial_fk_independent_acceptance', '空间及 FK 独立验收'), ('plot_acceptance', '局部 PSD 分组图验收')):
        if key in validation:
            record = validation[key]
            paragraph += f'\n\n[{label}]({record["file"]})：{record["status"]}。'
    path.write_text(report[:start] + paragraph + '\n' + report[end:], encoding='utf-8')
