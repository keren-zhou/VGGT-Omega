#!/usr/bin/env python3
"""
微调前后对比可视化脚本

功能：
1. 并排对比 baseline（预训练）和 finetuned（微调后）的深度图
2. 对比相机轨迹（GT vs Baseline vs Finetuned）
3. 生成指标对比表格并输出为 HTML 报告
4. 保存对比可视化图片

用法：
    python scripts/visualize_comparison.py \\
        --baseline_results outputs/baseline/metrics_results.json \\
        --finetuned_results outputs/finetuned/metrics_results.json \\
        --output_dir outputs/comparison
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="微调前后对比可视化")
    parser.add_argument("--baseline_results", type=str, required=True,
                        help="baseline 推理的 metrics_results.json 路径")
    parser.add_argument("--finetuned_results", type=str, required=True,
                        help="微调后推理的 metrics_results.json 路径")
    parser.add_argument("--output_dir", type=str, default="outputs/comparison")
    return parser.parse_args()


def load_results(json_path: str) -> dict:
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def plot_metrics_comparison(baseline: dict, finetuned: dict, output_path: str):
    """绘制指标对比柱状图。"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    metrics_to_plot = {
        "相机位姿（↓越小越好）": ["Rot_Error_Mean", "Trans_Error_Mean"],
        "位姿 AUC（↑越大越好）": ["AUC@5", "AUC@15", "AUC@45"],
        "深度估计（↓越小越好）": ["AbsRel", "SqRel", "RMSE"],
        "深度准确率（↑越大越好）": ["d1", "d2", "d3"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("VGGT-Omega 微调前后指标对比 (nuScenes mini)", fontsize=16, fontweight="bold")

    colors = {"baseline": "#4C72B0", "finetuned": "#DD8452"}

    axes_flat = axes.flatten()

    for ax_idx, (group_name, keys) in enumerate(metrics_to_plot.items()):
        ax = axes_flat[ax_idx]

        base_vals = [baseline.get(k, float("nan")) for k in keys]
        fine_vals = [finetuned.get(k, float("nan")) for k in keys]

        x = np.arange(len(keys))
        width = 0.35

        bars1 = ax.bar(x - width/2, base_vals, width,
                       label="Baseline（预训练）", color=colors["baseline"], alpha=0.85)
        bars2 = ax.bar(x + width/2, fine_vals, width,
                       label="Finetuned（微调后）", color=colors["finetuned"], alpha=0.85)

        # 在柱上标注数值
        for bar in bars1:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2., h,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2., h,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=9)
        ax.set_title(group_name, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"指标对比图已保存: {output_path}")


def generate_html_report(
    baseline_data: dict,
    finetuned_data: dict,
    output_path: str,
):
    """生成 HTML 格式的完整对比报告。"""

    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v:.4f}"

    def delta_html(base, fine, lower_better=True):
        """生成变化量的 HTML（绿色=改善，红色=退化）。"""
        if base is None or fine is None:
            return ""
        try:
            d = fine - base
            pct = (d / abs(base)) * 100 if base != 0 else 0
            improved = (d < 0) if lower_better else (d > 0)
            color = "#27ae60" if improved else "#e74c3c"
            sign = "+" if d >= 0 else ""
            return f'<span style="color:{color}; font-weight:bold;">{sign}{d:.4f} ({sign}{pct:.1f}%)</span>'
        except Exception:
            return ""

    b_avg = baseline_data.get("avg_metrics", {})
    f_avg = finetuned_data.get("avg_metrics", {})

    metric_groups = [
        ("📷 相机位姿", [
            ("旋转误差均值 (°)", "Rot_Error_Mean", True),
            ("旋转误差中位数 (°)", "Rot_Error_Median", True),
            ("平移误差均值 (m)", "Trans_Error_Mean", True),
            ("平移误差中位数 (m)", "Trans_Error_Median", True),
            ("AUC@5 (%)", "AUC@5", False),
            ("AUC@15 (%)", "AUC@15", False),
            ("AUC@45 (%)", "AUC@45", False),
        ]),
        ("🗺️ 深度估计", [
            ("AbsRel", "AbsRel", True),
            ("SqRel", "SqRel", True),
            ("RMSE (m)", "RMSE", True),
            ("RMSE_log", "RMSE_log", True),
            ("δ<1.25 (%)", "d1", False),
            ("δ<1.25² (%)", "d2", False),
            ("δ<1.25³ (%)", "d3", False),
        ]),
    ]

    rows_html = ""
    for group_name, metrics in metric_groups:
        rows_html += f'''
        <tr><td colspan="4" style="background:#2c3e50;color:white;font-weight:bold;padding:10px 15px;font-size:14px;">{group_name}</td></tr>
        '''
        for display_name, key, lower_better in metrics:
            b_val = b_avg.get(key)
            f_val = f_avg.get(key)
            rows_html += f"""
            <tr>
                <td style="padding:8px 15px;border-bottom:1px solid #ecf0f1;">{display_name}</td>
                <td style="padding:8px 15px;border-bottom:1px solid #ecf0f1;text-align:center;font-family:monospace;">{fmt(b_val)}</td>
                <td style="padding:8px 15px;border-bottom:1px solid #ecf0f1;text-align:center;font-family:monospace;">{fmt(f_val)}</td>
                <td style="padding:8px 15px;border-bottom:1px solid #ecf0f1;text-align:center;">{delta_html(b_val, f_val, lower_better)}</td>
            </tr>
            """

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VGGT-Omega nuScenes 微调对比报告</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; padding: 20px;
          background: #f5f6fa; color: #2c3e50; }}
  .container {{ max-width: 1000px; margin: 0 auto; }}
  h1 {{ text-align: center; color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 15px; }}
  .summary-cards {{ display: flex; gap: 20px; margin: 20px 0; flex-wrap: wrap; }}
  .card {{ background: white; border-radius: 10px; padding: 20px; flex: 1; min-width: 200px;
           box-shadow: 0 2px 10px rgba(0,0,0,0.08); text-align: center; }}
  .card .value {{ font-size: 28px; font-weight: bold; color: #3498db; }}
  .card .label {{ color: #7f8c8d; font-size: 13px; margin-top: 5px; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 10px; overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }}
  th {{ background: #3498db; color: white; padding: 12px 15px; text-align: center; font-size: 14px; }}
  td:first-child {{ font-weight: 500; }}
  tr:hover {{ background: #f8f9fa; }}
  img {{ width: 100%; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-top: 20px; }}
  .section {{ margin: 30px 0; }}
  .section h2 {{ color: #34495e; border-left: 4px solid #3498db; padding-left: 12px; }}
  .config {{ background: white; border-radius: 10px; padding: 15px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }}
  pre {{ background: #f8f9fa; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <h1>🔬 VGGT-Omega nuScenes 微调对比报告</h1>

  <div class="summary-cards">
    <div class="card">
      <div class="value">{b_avg.get('AbsRel', float('nan')):.4f}</div>
      <div class="label">Baseline AbsRel</div>
    </div>
    <div class="card">
      <div class="value" style="color:#27ae60">{f_avg.get('AbsRel', float('nan')):.4f}</div>
      <div class="label">Finetuned AbsRel</div>
    </div>
    <div class="card">
      <div class="value">{b_avg.get('Rot_Error_Mean', float('nan')):.2f}°</div>
      <div class="label">Baseline 旋转误差</div>
    </div>
    <div class="card">
      <div class="value" style="color:#27ae60">{f_avg.get('Rot_Error_Mean', float('nan')):.2f}°</div>
      <div class="label">Finetuned 旋转误差</div>
    </div>
  </div>

  <div class="section">
    <h2>📊 定量指标对比</h2>
    <table>
      <thead>
        <tr>
          <th style="text-align:left;">指标</th>
          <th>Baseline（预训练）</th>
          <th>Finetuned（微调后）</th>
          <th>变化量</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>

  <div class="section">
    <h2>📈 指标对比图</h2>
    <img src="metrics_comparison.png" alt="指标对比图">
  </div>

  <div class="section">
    <h2>⚙️ 训练配置</h2>
    <div class="config">
      <pre>{json.dumps(finetuned_data.get('config', {}), indent=2, ensure_ascii=False)}</pre>
    </div>
  </div>
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML 报告已保存: {output_path}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(">> 加载评估结果...")
    baseline_data = load_results(args.baseline_results)
    finetuned_data = load_results(args.finetuned_results)

    b_avg = baseline_data.get("avg_metrics", {})
    f_avg = finetuned_data.get("avg_metrics", {})

    # 指标对比图
    print("\n>> 生成指标对比图...")
    plot_metrics_comparison(
        b_avg, f_avg,
        os.path.join(args.output_dir, "metrics_comparison.png"),
    )

    # HTML 报告
    print("\n>> 生成 HTML 报告...")
    generate_html_report(
        baseline_data, finetuned_data,
        os.path.join(args.output_dir, "comparison_report.html"),
    )

    # 打印关键指标对比
    print("\n" + "="*60)
    print("关键指标对比汇总")
    print("="*60)
    key_metrics = [
        ("AbsRel", "深度 AbsRel", True),
        ("d1", "深度 δ<1.25 (%)", False),
        ("Rot_Error_Mean", "旋转误差均值 (°)", True),
        ("AUC@15", "AUC@15 (%)", False),
    ]

    for key, name, lower_better in key_metrics:
        b = b_avg.get(key, float("nan"))
        f = f_avg.get(key, float("nan"))
        if not (np.isnan(b) or np.isnan(f)):
            delta = f - b
            pct = delta / abs(b) * 100 if b != 0 else 0
            improved = (delta < 0) if lower_better else (delta > 0)
            status = "✓ 改善" if improved else "✗ 退化"
            sign = "+" if delta >= 0 else ""
            print(f"  {name:20s}: {b:.4f} → {f:.4f}  ({sign}{pct:.1f}%)  {status}")

    print(f"\n✓ 对比报告已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()
