"""Plot native test SNRs at three signal arrivals using local FP32 predictions."""

import argparse
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.inference import run_e004_test_arrival as job
from scripts.inference.predict_das import _close_mmap
from visualization.e004_controls_20261206 import plot_main_arrival_controls as template

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "figures"


def load_specs(run):
    run = Path(run).resolve()
    cfg, manifest = job.verify_data(run)
    sources = {str(run / "config.json"): job.sha256_file(run / "config.json"), **cfg["sources"], **cfg["code_sha256"]}
    for rel, digest in cfg["files"].items():
        sources[str(run / rel)] = digest
    for module in (template, template.base, template.existing, template.common):
        sources[str(Path(module.__file__).resolve())] = job.sha256_file(module.__file__)
    sources[str(Path(__file__).resolve())] = job.sha256_file(__file__)
    arrays, specs = {}, []
    try:
        for snr, delay, _, _ in job.batches():
            bid = job.batch_id(snr, delay)
            pred, _ = job.verify_batch(run, cfg, bid)
            sources[str(pred)] = job.sha256_file(pred)
            sources[str(pred.parent / "inference_metadata.json")] = job.sha256_file(pred.parent / "inference_metadata.json")
            arrays[snr, delay] = (np.load(run / f"targets/{bid}_targets.npy", mmap_mode="r", allow_pickle=False),
                                  np.load(pred, mmap_mode="r", allow_pickle=False))
        for i, fid in enumerate(job.FAMILIES):
            with np.load(Path(cfg["package_dir"]) / f"families/{fid}.npz", allow_pickle=False) as z:
                masks = np.array(z["main"], dtype=bool, copy=True)
            for packet, mask in enumerate(masks):
                start, stop = template.base.body_crop(mask)
                for snr in job.SNRS:
                    columns, panels = [], []
                    source = next(r for r in manifest if r["family_id"] == fid and int(r["reference_snr_db"]) == snr and int(r["shift_samples"]) == 0)
                    for delay, shift, seconds in job.DELAY_SPECS:
                        target, pred = arrays[snr, delay]
                        moved = job.shift_right(mask, shift)
                        a, b = template.base.body_crop(moved)
                        if (a,b) != (start+shift,stop+shift) or moved.sum() != mask.sum():
                            raise ValueError("main裁剪未完整跟随平移")
                        values = template.base.panel_arrays(target[i,:,a:b], pred[i,:,a:b], f"snr{snr}")
                        bid = job.batch_id(snr,delay)
                        columns.append({"delay_id":delay,"shift_samples":shift,"shift_seconds":seconds,
                            "crop":{"start_sample":a,"stop_sample":b,"channel_start":0,"channel_stop":cfg["shape"][0]},
                            "extent":[-.5,cfg["shape"][0]-.5,(b-.5)/400,(a-.5)/400],
                            "main_mask_f64_sha256":template.base._fingerprint(moved),
                            "target_path":f"targets/{bid}_targets.npy","target_index":i,
                            "prediction_path":str((run/"predictions"/bid/job.prediction_filename(Path(f"{bid}_inputs.npy"))).relative_to(run)),
                            "prediction_index":i,"panel_f64_sha256":[template.base._fingerprint(v) for v in values]})
                        panels.append(values)
                    if any(not np.array_equal(panels[0][0],p[0]) for p in panels[1:]):
                        raise ValueError("三到时main不是相同干净波形")
                    amplitude = template.common.symmetric_limit(panels[0][0])
                    residual = template.common.symmetric_limit(*(p[2] for p in panels))
                    for col, values in zip(columns,panels):
                        col["saturation_fraction"]=[template.existing._sat_fraction(v,limit) for v,limit in zip(values,(amplitude,amplitude,residual))]
                    meta={"family_id":fid,"packet_index":packet,"condition_id":f"snr{snr}","condition_label":f"{snr} dB",
                        "reference_snr_db":snr,"normalization":float(source["normalization"]),"source_pair_id":source["source_pair_id"],
                        "columns":columns,"amplitude_limit":amplitude,"residual_limit":residual,
                        "diff_definition":"float64(clean) - float64(prediction)","main_boundary_visible":False,
                        "window_rule":"follow_shifted_main","time_axis":"original_record_seconds","target_kind":"total_clean",
                        "scale_group":"one main and one native SNR, three arrivals"}
                    specs.append({"metadata":meta,"arrays":panels,"fs":400})
    finally:
        for pair in arrays.values():
            for a in pair:
                _close_mmap(a)
    if len(specs) != 36:
        raise ValueError("应有36张main到时对比图")
    return sources,specs


def check_output(run,output):
    run,output=Path(run).resolve(),Path(output).resolve()
    package=Path(job.read_json(run/"config.json")["package_dir"])
    old=ROOT/"visualization/e004_controls_20261206"
    if any(output.is_relative_to(p) for p in (run,package,old)):
        raise ValueError("图库不得写入数据、预测或旧交付目录")


def write_gallery(output,items):
    intro=("三列为Delay 0.0/0.8/1.2 s，三行为Clean、Prediction、Clean−Prediction。"
        "数据直接来自测试集四家族六档SNR；背景使用float64(X)−float64(Y)，只平移信号。"
        "main最小时间外接矩形随波包平移，保留128道和实际记录时间；双波包使用总干净目标。"
        "每张图三个到时共享振幅色阶，差值使用独立色阶，均取绝对振幅q99.5。"
        "不同SNR沿用各自存储归一化尺度，不同图的颜色不可直接比较幅值；显示限幅不修改数组。"
        "背景位置固定，平移会改变局部背景及实测SNR。四家族结果不代表全测试集。")
    lines=["# 已有测试样本的到时调整与本机FP32推理","",intro,""]
    cards=[]
    for item in items:
        title=f"{item['family_id']} / packet{item['packet_index']} / {item['condition_label']}"
        windows="；".join(f"{c['shift_seconds']:.1f}s: [{c['crop']['start_sample']},{c['crop']['stop_sample']})点" for c in item["columns"])
        lines += [f"## {title}","",windows+"。",
            f"振幅限幅±{item['amplitude_limit']:.8g}，差值限幅±{item['residual_limit']:.8g}；原始normalization={item['normalization']:.10g}。",
            f"各列Clean/Prediction/Difference显示饱和比例：{[c['saturation_fraction'] for c in item['columns']]}。",
            f"[PNG]({item['png_relpath']}) · [对齐QA]({item['alignment_report']}) · [遮挡QA]({item['collision_report']})",""]
        cards.append(f'<h2>{html.escape(title)}</h2><a href="{item["png_relpath"]}"><img loading="lazy" src="{item["png_relpath"]}" alt="{html.escape(title)}"></a>')
    (output/"captions.md").write_text("\n".join(lines),encoding="utf-8")
    (output/"index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E004测试集到时对比</title>'
        '<style>body{max-width:1400px;margin:24px auto;font-family:Arial}img{width:100%;height:auto}</style>'
        '<h1>已有测试样本到时对比</h1><p>'+html.escape(intro)+' <a href="captions.md">完整图注</a> · <a href="manifest.json">条件清单</a></p>'
        +"".join(cards)+'</html>',encoding="utf-8")


def verify_figures(run,output=DEFAULT_OUTPUT):
    output=Path(output).resolve()
    check_output(run,output)
    sources,specs=load_specs(run)
    manifest=job.read_json(output/"manifest.json")
    if (manifest["sources"]!=sources or manifest["row_titles"]!=list(template.TITLES)
        or manifest["column_titles"]!=template.COLUMN_TITLES or manifest["layout"]!="quantity_rows_delay_columns"):
        raise ValueError("图表来源或布局发生变化")
    expected={template.figure_path(s["metadata"]):s for s in specs}
    items=manifest["items"]
    if len(items)!=36 or {i["png_relpath"] for i in items}!=set(expected):
        raise ValueError("图表条件覆盖不完整")
    for item in items:
        spec=expected[item["png_relpath"]]
        if any(item.get(k)!=v for k,v in spec["metadata"].items()) or item["display_panels"]!=template.display_panels(spec["metadata"]):
            raise ValueError("面板数据、选区、尺度或到时不符")
        for key in ("png_relpath","qa_pdf","alignment_report","collision_report"):
            if not (output/item[key]).resolve().is_relative_to(output):
                raise ValueError("图表路径越界")
        png,pdf=output/item["png_relpath"],output/item["qa_pdf"]
        if (job.sha256_file(png)!=item["png_sha256"] or job.sha256_file(pdf)!=item["pdf_sha256"]
            or template.existing._verify_png_readable(png)!=(3240,2160) or item["png_size_px"]!=[3240,2160]):
            raise ValueError("PNG/PDF身份或像素尺寸错误")
        with Image.open(png) as im:
            if any(abs(d-300)>.1 for d in im.info.get("dpi",(0,0))):
                raise ValueError("PNG不是300dpi")
        for key in ("alignment_report","collision_report"):
            qa=job.read_json(output/item[key])
            if qa["verdict"]!="PASS" or qa["summary"]["fail"] or qa["summary"]["warn"]:
                raise ValueError("严格图面QA未通过")
            if any(qa[k]!=item[k] for k in ("png_sha256","png_size_px","pdf_sha256")):
                raise ValueError("QA未绑定图片身份")
            if key=="alignment_report" and not qa["text_clearance"]["passed"]:
                raise ValueError("文字边界检查未通过")
    parser=template.existing._HtmlLinkParser()
    parser.feed((output/"index.html").read_text(encoding="utf-8"))
    for link in parser.targets+template.existing._extract_markdown_links((output/"captions.md").read_text(encoding="utf-8")):
        path=(output/link).resolve()
        if not path.is_relative_to(output) or not path.is_file():
            raise ValueError("图库链接缺失或越界")
    if set(output.rglob("*.png"))!={output/p for p in expected}:
        raise ValueError("图像文件覆盖错误")
    result={"passed":True,"num_figures":36,"panel_count":324,"failures":[]}
    job._write_json_atomic(output/"acceptance.json",result)
    return result


def generate_figures(run,output=DEFAULT_OUTPUT):
    output=Path(output).resolve()
    check_output(run,output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("拒绝覆盖已有图库")
    sources,specs=load_specs(run)
    output.mkdir(parents=True,exist_ok=True)
    items=[]
    for spec in specs:
        items.append(template.render(spec,output))
        print(f"[{len(items)}/36] {items[-1]['png_relpath']}",flush=True)
    job._write_json_atomic(output/"manifest.json",{"layout":"quantity_rows_delay_columns","row_titles":list(template.TITLES),
        "column_titles":template.COLUMN_TITLES,"sources":sources,"items":items})
    write_gallery(output,items)
    result=verify_figures(run,output)
    job.update_status(Path(run),figures="completed",figures_count=36,figure_panels=324,figure_index=str(output/"index.html"))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=job.DEFAULT_RUN)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    print(verify_figures(args.run_dir,args.output_dir) if args.verify_only else generate_figures(args.run_dir,args.output_dir))


if __name__=="__main__":
    main()
