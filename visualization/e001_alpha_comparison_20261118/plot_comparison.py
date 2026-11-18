"""Compare all 14 measured alpha levels without rerunning inference."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

sys.path.insert(0, str(Path.home() / '.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/experiments/E001/20261118_run01/analysis'
REGIONS = ['full', 'tail', 'last']
LABELS = ['全场  0–10.24 s', '后段  6–10.24 s', '末段  8.96–10.24 s']
COLORS = ['#377EAA', '#CA883D', '#916491']
OLD = {0, .125, .25, .5, .75, 1}
FIELDS = ['zero_lag_cc_mean_trace', 'projection_gain', 'relative_l2', 'input_snr_db']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name, axes):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, axes=axes, json_out=OUT / f'{name}.alignment.json',
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
    )
    fig.savefig(OUT / f'{name}.png', dpi=300, facecolor='white')
    fig.savefig(OUT / f'{name}.pdf', facecolor='white')
    fig.savefig(OUT / f'{name}.svg', facecolor='white')
    plt.close(fig)


def main():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
        'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .7, 'legend.frameon': False,
    })
    inputs = [SOURCE / name for name in ['analysis.json', 'per_sample.csv', 'summary.csv']]
    before = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    meta = json.loads(inputs[0].read_text(encoding='utf-8'))
    assert meta['status'] == 'completed' and meta['conclusions_valid'] is True
    check = json.loads((ROOT / 'docs/experiments/E001/result_verification_20261118_run01/verification.json').read_text(encoding='utf-8'))
    assert all(digest(p) == check['analysis_artifact_sha256'][p.name] for p in inputs)
    raw = read_csv(SOURCE / 'per_sample.csv')
    summary = read_csv(SOURCE / 'summary.csv')
    alphas = sorted({float(r['alpha']) for r in raw})
    assert len(raw) == 1512 and len(summary) == 42 and len(alphas) == 14
    keys = {(float(r['alpha']), r['region'], int(r['sample_index'])) for r in raw}
    assert keys == {(a, region, i) for a in alphas for region in REGIONS for i in range(36)}
    assert len(keys) == len(raw)
    source_data = []
    grouped = {}
    mapping = dict(zip(FIELDS, ['median_cc', 'median_gain', 'median_relative_l2', 'median_input_snr_db']))
    for region in REGIONS:
        for a in alphas:
            group = [r for r in raw if r['region'] == region and float(r['alpha']) == a]
            saved = next(r for r in summary if r['region'] == region and float(r['alpha']) == a)
            data = dict(saved, source_group='旧六档' if a in OLD else '新增八档')
            for field in FIELDS:
                vals = np.array([float(r[field]) for r in group if r[field] != ''])
                assert len(vals) == 36
                if np.isinf(vals).all():
                    q = ['+inf'] * 3
                else:
                    assert np.isfinite(vals).all()
                    q = np.quantile(vals, [.25, .5, .75]).tolist()
                    assert np.isclose(q[1], float(saved[mapping[field]]), rtol=1e-12)
                for suffix, value in zip(['q25', 'median', 'q75'], q):
                    data[field + '_' + suffix] = value
            grouped[(region, a)] = data
            source_data.append(data)
    write_csv(OUT / 'source_data_42_groups.csv', source_data)

    # Core claim: the same model loses late-window recovery before full-field recovery.
    # All 36 paired samples enter every plotted median and descriptive IQR.
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 9.2), sharex=True)
    fig.subplots_adjust(left=.085, right=.97, bottom=.145, top=.77, wspace=.22, hspace=.32)
    titles = ['a  波形一致性：CC', 'b  幅值恢复：投影增益',
              'c  相对误差：L2', 'd  同一窗口的输入 SNR']
    for ax, field, title in zip(axs.flat, FIELDS, titles):
        for region, label, color in zip(REGIONS, LABELS, COLORS):
            data = [grouped[(region, a)] for a in alphas]
            finite = np.array([np.isfinite(float(r[field + '_median'])) for r in data])
            xx = np.array(alphas)[finite]
            yy = np.array([float(r[field + '_median']) for r in data])[finite]
            low = np.array([float(r[field + '_q25']) for r in data])[finite]
            high = np.array([float(r[field + '_q75']) for r in data])[finite]
            ax.fill_between(xx, low, high, color=color, alpha=.09, linewidth=0)
            ax.plot(xx, yy, color=color, linewidth=1.8, label=label)
            old = np.array([a in OLD for a in xx])
            ax.scatter(xx[old], yy[old], s=34, marker='o', facecolors='white', edgecolors=color, linewidth=1.3, zorder=4)
            ax.scatter(xx[~old], yy[~old], s=30, marker='D', color=color, linewidth=.5, zorder=4)
        ax.set_title(title, loc='left', pad=12, fontweight='bold')
        ax.set_xscale('symlog', linthresh=1, linscale=.7, base=2)
        ax.set_xlim(-.04, 8.8)
        ax.xaxis.set_major_locator(FixedLocator([0, .25, .5, 1, 2, 4, 8]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.grid(axis='y', color='#D8DDE2', linewidth=.65, alpha=.75)
        ax.set_axisbelow(True)
    axs[0, 0].set_ylim(-.07, 1.08)
    axs[0, 0].set_yticks([0, .25, .5, .75, 1])
    axs[0, 1].axhline(1, color='#777777', linestyle='--', linewidth=.8)
    axs[0, 1].set_ylim(-.08, 1.23)
    assert all(float(r['relative_l2_q25']) > 0 for r in source_data)
    axs[1, 0].set_yscale('log')
    axs[1, 0].set_yticks([.05, .1, .25, .5, 1, 2, 4, 8, 16])
    axs[1, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    l2_lower = min(float(r['relative_l2_q25']) for r in source_data)
    l2_upper = max(float(r['relative_l2_q75']) for r in source_data)
    axs[1, 0].set_ylim(l2_lower / 1.4, l2_upper * 1.4)
    axs[1, 0].axhline(1, color='#777777', linestyle='--', linewidth=.9)
    axs[1, 0].set_ylabel('相对 L2（对数刻度）')
    axs[1, 1].set_ylabel('输入 SNR / dB')
    for ax, field in zip(axs.flat, FIELDS):
        low_lim, high_lim = ax.get_ylim()
        values = [float(r[field + suffix]) for r in source_data for suffix in ['_q25', '_q75']]
        finite_values = [v for v in values if np.isfinite(v)]
        assert min(finite_values) >= low_lim and max(finite_values) <= high_lim, field
    for ax in axs[1]:
        ax.set_xlabel('噪声幅值倍数 α')
    fig.text(.085, .955, '旧六档 + 新八档：恢复随噪声幅值的变化', fontsize=19, fontweight='bold')
    fig.text(.085, .915, '同一批 36 个固定配对 · 同一 checkpoint / seed · 点线：中位数 · 浅色带：25%–75% 分位范围', fontsize=11, color='#515B66')
    legend = [Line2D([], [], color=c, lw=2, label=l) for c, l in zip(COLORS, LABELS)]
    legend += [Line2D([], [], marker='o', color='#67737E', mfc='white', linestyle='none', label='旧六档'),
               Line2D([], [], marker='D', color='#67737E', linestyle='none', label='新增八档')]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.075, .88), ncol=5, handlelength=1.6, columnspacing=1.4)
    fig.text(.085, .075, 'α 轴：0–1 为线性刻度，1 以上为 log2 刻度；只连接已测点。α=0 的输入 SNR=+∞，未画有限值点。', fontsize=10)
    fig.text(.085, .038, '虚线：投影增益=1；相对 L2=1 仅为数学参照。末段 α=0 已有 2/36 基线失真。分位范围表示样本差异，非置信区间。', fontsize=10)
    save(fig, 'recovery_comparison_14alphas', list(axs.flat))

    fig, ax = plt.subplots(figsize=(14.2, 5.5))
    fig.subplots_adjust(left=.16, right=.97, top=.67, bottom=.29)
    counts = np.array([[int(grouped[(region, a)]['crossing_count']) for a in alphas] for region in REGIONS])
    # Every displayed number is independently checked against the 36 raw rows.
    for ri, region in enumerate(REGIONS):
        for ci, a in enumerate(alphas):
            group = [r for r in raw if r['region'] == region and float(r['alpha']) == a]
            assert counts[ri, ci] == sum(float(r['relative_l2']) >= 1 for r in group)
    ax.imshow(counts, cmap='Blues', vmin=0, vmax=36, aspect='auto', interpolation='nearest')
    for ri in range(3):
        for ci in range(14):
            ax.text(ci, ri, str(counts[ri, ci]), ha='center', va='center', fontsize=12,
                    color='white' if counts[ri, ci] >= 20 else '#24364A', fontweight='bold')
    ax.set_yticks(range(3), LABELS)
    ax.set_xticks(range(14), [f'{a:g}' for a in alphas])
    ax.set_xlabel('噪声幅值倍数 α（按档位排列，列间距不代表数值差距）', labelpad=12)
    ax.tick_params(axis='both', length=0, pad=10)
    ax.set_xticks(np.arange(-.5, 14, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', bottom=False, left=False)
    for ci, a in enumerate(alphas):
        ax.text(ci, -.76, '旧' if a in OLD else '新', ha='center', va='center', fontsize=10,
                color='#657381' if a in OLD else '#AB641C', fontweight='bold')
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.05, .925, '各档有多少样本达到相对 L2≥1？', fontsize=19, fontweight='bold')
    fig.text(.05, .85, '每格分母均为 36；颜色越深，达到数学参照的样本越多。新 = 本次新增八档，旧 = 原六档。', fontsize=12, color='#515B66')
    fig.text(.05, .10, '末段 α=0 的 2 个样本已存在基线失真；末段每格的加噪新增越界数 = 格内数字 − 2。', fontsize=11)
    fig.text(.05, .04, '相对 L2≥1 表示重建误差能量不小于全零输出的误差能量，不等同于已约定的应用失败判据。', fontsize=11)
    save(fig, 'reference_crossing_counts_14alphas', [ax])

    assert before == {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    manifest = {'status': 'completed', 'n_samples': 36, 'n_alphas': 14,
                'old_alphas': sorted(OLD), 'new_alphas': [a for a in alphas if a not in OLD],
                'source_sha256': before, 'aggregation': 'median and sample 25th/75th percentiles; no CI',
                'script_sha256': digest(Path(__file__)), 'excluded_observations': 0,
                'snr_baseline': 'alpha=0 has infinite input SNR; omitted only from finite SNR plot',
                'checked_cells': 42, 'scope': 'all 1512 sample-window-alpha rows'}
    (OUT / 'figure_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved two PNG/PDF figures and 42-group source data; all 1512 rows retained and aggregates checked.')


if __name__ == '__main__':
    main()
