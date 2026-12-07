# Benchmark 演示口径

Python Provider三类：recognition_2d（60个合成分类预测，Top-1/Macro-F1/失败清单）、pose_grasp（合成定位误差与Mock抓取结果）、assembly（合成规划完成结果）。固定 seed=42的Python分类示例Top-1约0.8333、Macro-F1约0.83326；只能用于检查程序通路。

每次输出六类产物：metrics.json、predictions.json、failures.json、run_manifest.json、CSV、HTML。manifest冻结规则、generator、算法、数据集、预算、seed、execution_mode和执行环境字段。

浏览器版本使用独立演示评测器与随机发生器，不能与Python结果混合比较。比较页面要求任务、数据集、评测器、预算和模式一致。检测mAP、真实ADD/ADD-S、真实抓取/物理稳定/未知几何泛化未实现，不应展示为空值通过或凭空给分。

合成感知样例RGB、depth、PLY仅用于文件读取演示；没有真实camera->world标定，不能用其计算真实位姿性能。
