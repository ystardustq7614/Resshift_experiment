"""Build a fresh full36 report from completed inference, without modifying old reports."""
import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from scripts.analysis.analyze_noise_amplitude_sweep import measure, snr_improvement, write_csv, plt
from scripts.inference.evaluate_das import calculate_ssim, make_gaussian_window
from scripts.preparation.prepare_control_inputs import digest
from visualization.scripts.result_paths import saved_path, saved_source_path

ROOT = Path(__file__).resolve().parents[2]
ALPHAS = [0, .125, .25, .5, .75, 1]
REGIONS = {'full': (0, 4096), 'tail': (2400, 4096)}
LABELS = {'full': '全场', 'tail': '尾段6至10.24 s'}
METRICS = {'zero_lag_cc_mean_trace': 'CC', 'projection_gain': '投影增益',
           'relative_l2': '相对L₂', 'mean_peak_amplitude_error_percent': '峰值误差/%',
           'rms_ratio': 'RMS比', 'rmse': 'RMSE', 'ssim': 'SSIM',
           'input_snr_db': '输入SNR/dB', 'reconstruction_snr_db': '输出SNR/dB',
           'snr_improvement_db': 'SNR改善/dB'}


def aggregate(rows):
    result = {}
    for key in METRICS:
        finite = [r[key] for r in rows if isinstance(r[key], (int, float)) and np.isfinite(r[key])]
        mean = float(np.mean(finite)) if finite else '+inf' if all(r[key] == '+inf' for r in rows) else None
        result[key] = {'mean': mean, 'sd': float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
                       'finite_count': len(finite), 'total_count': len(rows)}
    return result


def fmt(value, digits=4):
    return '空' if value is None else value if isinstance(value, str) else f'{value:.{digits}f}'


def table(summaries, region, keys):
    lines = ['| α | ' + ' | '.join(METRICS[k] for k in keys) + ' |', '|' + '---|' * (len(keys) + 1)]
    for alpha in ALPHAS:
        row = next(r for r in summaries if r['alpha'] == alpha and r['region'] == region and r['stage'] == 'output')
        values = []
        for key in keys:
            stat = row['statistics'][key]
            value = fmt(stat['mean'], 6 if key == 'rmse' else 4)
            if stat['sd'] is not None:
                value += ' ± ' + fmt(stat['sd'], 6 if key == 'rmse' else 4)
            values.append(value)
        lines.append(f'| {alpha:g} | ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def plots(output, rows, summary, waves):
    names = []
    axis_labels = {'zero_lag_cc_mean_trace':'Waveform CC', 'projection_gain':'Projection gain',
                   'relative_l2':'Relative L2 error', 'mean_peak_amplitude_error_percent':'Peak amplitude error (%)',
                   'rms_ratio':'RMS ratio', 'rmse':'RMSE', 'ssim':'SSIM'}
    for name, metrics in [('core_trends.png', ['zero_lag_cc_mean_trace', 'projection_gain', 'relative_l2']),
                          ('auxiliary_trends.png', ['mean_peak_amplitude_error_percent', 'rms_ratio', 'rmse', 'ssim'])]:
        fig, axes = plt.subplots(len(metrics), 2, figsize=(12, 3 * len(metrics)), layout='constrained')
        for col, region in enumerate(REGIONS):
            for i, key in enumerate(metrics):
                ax = axes[i, col]
                for sample in range(36):
                    seq = [next(r[key] for r in rows if r['sample_index'] == sample and r['alpha'] == a and r['region'] == region and r['stage'] == 'output') for a in ALPHAS]
                    ax.plot(ALPHAS, seq, color='tab:blue', alpha=.12, linewidth=.7)
                stats = [next(r['statistics'][key] for r in summary if r['alpha'] == a and r['region'] == region and r['stage'] == 'output') for a in ALPHAS]
                mean, sd = (np.array([s[k] for s in stats]) for k in ('mean', 'sd'))
                ax.fill_between(ALPHAS, mean - sd, mean + sd, color='tab:blue', alpha=.15, label='Sample SD')
                ax.plot(ALPHAS, mean, '-o', color='tab:blue', label='36-sample mean')
                if key == 'relative_l2':
                    ax.axhline(1, color='tab:red', linestyle=':', linewidth=.8)
                ax.set(title='Full record' if region=='full' else 'Tail (6-10.24 s)', xlabel='Noise multiplier alpha', ylabel=axis_labels[key])
                ax.grid(alpha=.2)
                if i == 0:
                    ax.legend(fontsize=8)
        fig.savefig(output / name, dpi=180)
        plt.close(fig)
        names.append(name)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    for col, region in enumerate(REGIONS):
        for stage, label in [('input', 'Input'), ('output', 'Output')]:
            selected = [r for r in summary if r['region'] == region and r['stage'] == stage and r['alpha'] > 0]
            axes[0, col].errorbar([r['alpha'] for r in selected], [r['statistics']['reconstruction_snr_db']['mean'] for r in selected], yerr=[r['statistics']['reconstruction_snr_db']['sd'] for r in selected], fmt='-o', capsize=3, label=label)
        selected = [r for r in summary if r['region'] == region and r['stage'] == 'output']
        axes[1, col].plot(ALPHAS, [r['better_than_input_count'] for r in selected], '-o')
        axes[0, col].set(title=region, ylabel='Reconstruction SNR (dB)')
        axes[0, col].legend()
        axes[1, col].set(xlabel='Noise multiplier alpha', ylabel='Samples with lower error than input', ylim=(-1, 37))
        for i in range(2):
            axes[i, col].grid(alpha=.2)
    fig.savefig(output / 'input_output_comparison.png', dpi=180)
    plt.close(fig)
    names.append('input_output_comparison.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 10), layout='constrained')
    common_limit = max(1.1, max(r['relative_l2'] for r in rows if r['stage']=='output'))
    for col, region in enumerate(REGIONS):
        values = np.array([[next(r['relative_l2'] for r in rows if r['alpha'] == a and r['region'] == region and r['stage'] == 'output' and r['sample_index'] == s) for a in ALPHAS] for s in range(36)])
        im = axes[col].imshow(values, aspect='auto', cmap='viridis', vmin=0, vmax=common_limit)
        axes[col].set(xticks=range(6), xticklabels=ALPHAS, yticks=range(36), xlabel='Noise multiplier alpha', ylabel='Original sample index', title=region)
        for s, a in zip(*np.where(values >= 1)):
            axes[col].text(a, s, '>=1', color='white', ha='center', va='center', fontsize=7)
        fig.colorbar(im, ax=axes[col], label='Relative L2 error')
    fig.savefig(output / 'sample_error_heatmap.png', dpi=180)
    plt.close(fig)
    names.append('sample_error_heatmap.png')
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, sharey=True, layout='constrained')
    limit = max(float(np.max(np.abs(a))) for pair in waves for a in pair) * 1.08
    for ax, alpha, (truth, pred) in zip(axes.flat, ALPHAS, waves):
        t = np.arange(3200, 3600) / 400
        ax.plot(t, truth, color='black', label='Truth')
        ax.plot(t, pred, color='tab:orange', linewidth=.9, label='Prediction')
        ax.set(title=f'Sample 0, channel 64, alpha={alpha:g}', xlabel='Time (s)', ylabel='Original amplitude', ylim=(-limit, limit))
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(output / 'sample0_waveforms.png', dpi=180)
    plt.close(fig)
    names.append('sample0_waveforms.png')
    return names


def report(rows, summaries, trends, figures, methods):
    text = ['# 模型在什么噪声程度上恢复不了真实信号？——36样本幅值扫描', '', '数据日期：2026-11-13。评估覆盖原测试集36个样本、6档噪声倍数，共216个样本档位。通道及样本均按从0开始的数组索引编号。', '',
            '本报告以相对L₂≥1作为数学诊断参照，表示误差能量不小于全零输出；实际可用性的波形、幅值、到时和群体达标率阈值尚待用户确定。ΔSNR仅说明相对于输入的误差收益，其增长不能定义恢复极限。', '',
            '## 主要发现', '',
            '全场六档均为0/36越过数学参照；6至10.24 s尾段仅sample 6在α=0.75和1越界，α=0.5时未越界。因此(0.5,0.75)是该样本、该窗口的待补点区间，全场在α≤1内未测出这一参照的越界档位。更细时间窗的探索定位见主集成工作区docs/report_materials_20261114；本报告的大窗口结果不能替代局部弱信号恢复判断。', '',
            '从α=0到α=1，全场平均CC由0.9983降至0.9614，平均相对L₂由0.0671升至0.2326；尾段平均CC由0.9713降至0.7145，相对L₂由0.2072升至0.6560。36个样本在全场和尾段均呈现逐档CC下降、相对L₂上升，噪声增强带来的恢复退化贯穿全部样本。', '',
            '尾段的平均投影增益由0.9594降至0.6964，CC的样本标准差由0.0202增至0.2051。噪声增大后，尾段与真值一致的振幅分量减少，样本间恢复差异扩大。全场投影增益逐档下降的样本有33个，尾段有21个；其余样本存在局部波动。', '',
            'α=0时，全场平均相对L₂为0.0671，尾段为0.2072，给出了模型处理干净信号时的失真基线。恢复边界须区分这部分基线失真与加噪后的新增退化；相对于输入的误差收益仅作辅助统计。', '',
            '全场216个样本档位的相对L₂均低于1。尾段中，sample 6在α=0.75和1时相对L₂超过1，其余35个样本在全部六档保持低于1。按误差能量等于真值能量这一参照，sample 6尾段的跨越区间位于α=0.5至0.75。', '',
            '## 实验与汇总方式', '',
            '对每个样本固定干净信号S与噪声N=float32(X)−float32(Y)，构造Xα=S+float32(α)N。六档α为0、0.125、0.25、0.5、0.75、1，目标均为S=float32(Y)。保持原始归一化尺度、128×4096输入尺寸和400 Hz采样率。', '',
            '模型为epoch107/step1620 checkpoint；BF16、完整15步、clip_denoised=False、seed=20261027。各档按sample 0至35的相同顺序使用同一顺序随机数流。α=0和1复用已有完整测试结果，中间四档各运行36个样本，sample 0与原单样本输出逐元素一致。', '',
            '所有指标先按样本及区域计算，再对36个样本等权汇总。表中“均值 ± 标准差”描述样本间差异。全场与尾段分别统计；输入和输出使用相同真值与窗口。', '',
            r'$$' + '\n' + r'\bar z=\frac{1}{36}\sum_{i=0}^{35}z_i,\qquad s_z=\sqrt{\frac{1}{35}\sum_{i=0}^{35}(z_i-\bar z)^2}.' + '\n$$', '',
            'SNR在每个样本内部由能量比计算，再汇总dB数值。指标恒等式在各样本内部核验。α=0的输入SNR为正无穷，SNR改善量记为空。', '']
    for region in REGIONS:
        text += [f'## {LABELS[region]}的六档结果', '',
                 table(summaries, region, ['zero_lag_cc_mean_trace', 'projection_gain', 'relative_l2']), '',
                 table(summaries, region, ['mean_peak_amplitude_error_percent', 'rms_ratio', 'rmse', 'ssim']), '',
                 table(summaries, region, ['input_snr_db', 'reconstruction_snr_db', 'snr_improvement_db']), '']
    text += ['## 各样本趋势与误差收益', '', '| 区域 | CC逐档下降 | 相对L₂逐档上升 | 增益逐档下降 | α=1增益低于α=0 |', '|---|---|---|---|---|']
    for region in REGIONS:
        t = trends[region]
        text.append(f'| {LABELS[region]} | {t["zero_lag_cc_mean_trace"]["monotonic_count"]}/36 | {t["relative_l2"]["monotonic_count"]}/36 | {t["projection_gain"]["monotonic_count"]}/36 | {t["projection_gain"]["endpoint_count"]}/36 |')
    text += ['', '| α | 全场误差降低 | 全场误差增加 | 尾段误差降低 | 尾段误差增加 | 尾段相对L₂≥1样本 |', '|---|---|---|---|---|---|']
    for alpha in ALPHAS:
        full, tail = [next(r for r in summaries if r['alpha'] == alpha and r['region'] == region and r['stage'] == 'output') for region in REGIONS]
        text.append(f'| {alpha:g} | {full["better_than_input_count"]}/36 | {full["worse_than_input_count"]}/36 | {tail["better_than_input_count"]}/36 | {tail["worse_than_input_count"]}/36 | {", ".join(map(str,tail["relative_l2_ge1_samples"])) or "无"} |')
    text += ['', 'α=0的输入等于真值，误差增加的数量反映模型处理干净信号时引入的失真。其余档位直接比较同一样本处理前后的平方误差能量。', '', '## 样本分布与曲线', '',
             '细线为各样本，深色线为36样本均值，阴影为均值上下一个样本标准差。相对L₂图中点线标出1。热图逐行对应原测试样本，全场与尾段共用同一色标，颜色表示相对L₂。', '']
    for image in figures[:-1]:
        text += [f'![{image}]({image})', '']
    text += ['## sample 0的局部波形案例', '',
             '在通道64的8至9 s窗口中，α=0.5时峰值误差为0.5542%，CC为0.3549，投影增益为0.1935。该档输出峰值接近真值，整段波形出现失配，与真值一致的振幅分量衰减。此窗口用于观察局部退化过程，整体统计使用前述36个样本的全场和尾段。', '',
             '![sample0_waveforms.png](sample0_waveforms.png)', '', '## 逐样本六档结果', '',
             '每个样本可展开查看全场与尾段的完整输出指标。输入对应值、精确数值和有效道数保存在per_sample.csv。', '']
    for sample in range(36):
        text += [f'<details><summary>sample {sample}：展开六档结果</summary>', '']
        for region in REGIONS:
            text.append(f'<h4>{LABELS[region]}</h4><div class="table-scroll"><table><tr><th>α</th>' + ''.join(f'<th>{html.escape(v)}</th>' for v in METRICS.values()) + '</tr>')
            for row in (r for r in rows if r['sample_index'] == sample and r['region'] == region and r['stage'] == 'output'):
                text.append(f'<tr><td>{row["alpha"]:g}</td>' + ''.join(f'<td>{fmt(row[k],6 if k=="rmse" else 4)}</td>' for k in METRICS) + '</tr>')
            text += ['</table></div>', '']
        text += ['</details>', '']
    text += ['## 指标公式与计算步骤', '', '以下公式应用于每个样本。全场和尾段各有36份结果；通道64的8至9 s单道窗口用于sample 0局部案例。', '', methods,
             '## 实验范围与后续补点', '',
             '本次评估包含固定测试集的36个信号与噪声配对，各档采用同一采样seed。样本级分布用于描述该测试集内的差异。针对sample 6尾段，可在α=0.5至0.75内补点定位相对L₂跨越1的位置；针对sample 0局部波形，可在α=0.125至0.25内细化早期退化过程。', '',
             'summary.csv保存各档区域汇总，per_sample.csv保存逐样本输入与输出指标，analysis.json保存趋势样本清单和校验记录。', '']
    return '\n'.join(text)


def analyze(results, output):
    results, output = Path(results).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    run_path = results / 'run.json'
    run = json.loads(run_path.read_text(encoding='utf-8'))
    assert run['status'] == 'completed' and run['inference_integrity_checks'] == 'passed'
    assert run['original_sample_indices'] == list(range(36))
    cases = sorted(run['cases'], key=lambda c: c['alpha'])
    assert [c['alpha'] for c in cases] == ALPHAS and all(c['status'] == 'completed' for c in cases)
    for path, checksum in run['source_sha256'].items():
        assert digest(saved_source_path(path, checksum)) == checksum
    assert digest(saved_path(run['checkpoint'])) == run['checkpoint_sha256']
    paths = [run_path, Path(__file__), ROOT / 'scripts/analysis/analyze_noise_amplitude_sweep.py',
             ROOT / 'scripts/analysis/analyze_control_results.py']
    review_path = results / 'review_20261113.json'
    review = json.loads(review_path.read_text(encoding='utf-8'))
    assert review['inference_run_sha256'] == digest(run_path)
    paths.append(review_path)
    torch.set_num_threads(1)
    window = make_gaussian_window('cpu')
    rows, summaries, waves = [], [], []
    old = ROOT / 'outputs/noise_amplitude_sweep_20261113/analysis_20261113'
    methods_path = old / 'report.md'
    paths.append(methods_path)
    for case in cases:
        path = saved_path(case['result'])
        meta = json.loads(path.read_text(encoding='utf-8'))
        assert meta['num_samples'] == 36 and meta['seed'] == 20261027 and meta['precision'] == 'bf16'
        assert meta['diffusion_steps'] == 15 and meta['clip_denoised'] is False
        arrays = {}
        paths.append(path)
        for name in ('inputs', 'targets', 'predictions', 'absolute_errors'):
            p = path.parent / meta[name + '_path']
            a = np.load(p, mmap_mode='r', allow_pickle=False)
            assert a.shape == (36, 128, 4096) and np.isfinite(a).all()
            if not case['reused']:
                assert digest(p) == case['output_sha256'][name]
            arrays[name] = a
            paths.append(p)
        waves.append((arrays['targets'][0,64,3200:3600].copy(), arrays['predictions'][0,64,3200:3600].copy()))
        for sample in range(36):
            np.testing.assert_array_equal(arrays['absolute_errors'][sample], np.abs(arrays['predictions'][sample] - arrays['targets'][sample].astype(np.float32)))
            for region, (t0,t1) in REGIONS.items():
                truth = arrays['targets'][sample:sample+1,:,t0:t1].astype(np.float64)
                inp = measure(arrays['inputs'][sample:sample+1,:,t0:t1], truth)
                for stage, name in [('input','inputs'),('output','predictions')]:
                    pred = arrays[name][sample:sample+1,:,t0:t1].astype(np.float64)
                    values = measure(pred, truth)
                    if region == 'full':
                        previous = meta['per_sample' if stage == 'output' else 'baseline_per_sample'][sample]
                        np.testing.assert_allclose([values['rmse'],values['relative_l2']], [previous['rmse'],previous['relative_l2']], rtol=1e-12)
                        ssim = previous['ssim']
                    else:
                        ssim = calculate_ssim(torch.from_numpy(pred).unsqueeze(1), torch.from_numpy(truth).unsqueeze(1), meta['ssim_data_range'], window)
                    np.testing.assert_allclose(values['relative_l2']**2, 1 + values['rms_ratio']**2 - 2 * values['projection_gain'], atol=1e-12)
                    rows.append({'alpha':case['alpha'], 'region':region, 'stage':stage, 'sample_index':sample,
                                 **values, 'ssim':ssim, 'input_snr_db':inp['reconstruction_snr_db'],
                                 'input_error_energy':inp['error_energy'],
                                 'snr_improvement_db':snr_improvement(inp['error_energy'],values['error_energy']) if stage=='output' else None})
        print(f'Calculated full/tail metrics including tail SSIM: alpha={case["alpha"]}, 36 samples', flush=True)
    for alpha in ALPHAS:
        for region in REGIONS:
            for stage in ('input','output'):
                selected = [r for r in rows if r['alpha']==alpha and r['region']==region and r['stage']==stage]
                assert len(selected)==36
                stats = aggregate(selected)
                if stage=='output':
                    prior = next(r for r in review['rows'] if r['alpha']==alpha and r['region']==region)
                    for k,v in prior['mean'].items():
                        np.testing.assert_allclose(stats[k]['mean'],v,rtol=1e-12)
                summaries.append({'alpha':alpha,'region':region,'stage':stage,'statistics':stats,
                                  'better_than_input_count':sum(r['error_energy']<r['input_error_energy'] for r in selected),
                                  'worse_than_input_count':sum(r['error_energy']>r['input_error_energy'] for r in selected),
                                  'relative_l2_ge1_samples':[r['sample_index'] for r in selected if r['relative_l2']>=1]})
    trends = {}
    for region in REGIONS:
        trends[region] = {}
        for key,direction in [('zero_lag_cc_mean_trace',-1),('projection_gain',-1),('relative_l2',1)]:
            seq = np.array([[next(r[key] for r in rows if r['region']==region and r['stage']=='output' and r['sample_index']==i and r['alpha']==a) for i in range(36)] for a in ALPHAS])
            monotonic = np.all(np.diff(seq,axis=0)*direction>=-1e-12,axis=0)
            endpoint = (seq[-1]-seq[0])*direction>0
            trends[region][key] = {'monotonic_count':int(monotonic.sum()),'endpoint_count':int(endpoint.sum()),
                                   'nonmonotonic_samples':np.flatnonzero(~monotonic).tolist()}
    hashes = {str(p.resolve()):digest(p) for p in dict.fromkeys(paths)}
    output.mkdir(parents=True)
    write_csv(output / 'per_sample.csv',rows)
    summary_csv = []
    for r in summaries:
        row = {k:r[k] for k in ('alpha','region','stage')}
        for key,value in r['statistics'].items():
            row.update({f'{key}_{name}':v for name,v in value.items()})
        row.update(better_than_input_count=r['better_than_input_count'],worse_than_input_count=r['worse_than_input_count'])
        summary_csv.append(row)
    write_csv(output / 'summary.csv',summary_csv)
    figures = plots(output,rows,summaries,waves)
    methods = methods_path.read_text(encoding='utf-8').split('## 指标与统计口径\n',1)[1].split('## 六档输出结果',1)[0]
    methods = methods.replace('`per_trace.csv`把同一套波形、振幅和误差公式分别应用于每一道，保留各道值与有效性计数。', '`per_sample.csv`保存各样本的区域指标及有效道数。')
    text = report(rows,summaries,trends,figures,methods)
    (output / 'report.md').write_text(text,encoding='utf-8')
    shutil.copytree(old / '_math',output / '_math')
    renderer = (old / 'render_report.mjs').read_text(encoding='utf-8').replace('displayCount !== 12','displayCount !== 13').replace('per_trace.csv','per_sample.csv').replace('逐道 CSV','逐样本 CSV')
    (output / 'render_report.mjs').write_text(renderer,encoding='utf-8')
    subprocess.run(['node',str(output / 'render_report.mjs')],check=True)
    assert hashes == {p:digest(Path(p)) for p in hashes}
    result = {'status':'completed','conclusions_valid':True,'original_sample_indices':list(range(36)),
              'sample_condition_count':216,'per_sample_rows':len(rows),'summary_rows':len(summaries),
              'aggregation':'per-sample metrics; equally weighted sample mean; sample SD ddof=1',
              'tail_ssim':'recomputed per sample, per stage; fixed original truth data range',
              'source_and_code_sha256':hashes,'summaries':summaries,'trends':trends,
              'per_sample':rows,'figures':figures,'checks':'source hashes, output hashes, finite arrays, exact errors, prior full metrics, prior review means, and per-sample energy identities passed'}
    result['artifact_sha256'] = {str(p.relative_to(output)).replace('\\','/'):digest(p) for p in output.rglob('*') if p.is_file()}
    (output / 'analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(f'PASS: full36 report, {len(rows)} sample rows, {len(summaries)} summaries: {output / "report.html"}',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'outputs/noise_amplitude_sweep_all36_20261113')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/noise_amplitude_sweep_all36_20261113/analysis_20261113')
    args=parser.parse_args()
    analyze(args.results,args.output_dir)
