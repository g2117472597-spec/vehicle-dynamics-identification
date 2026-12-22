# 车辆动力学模型辨识

间歇转向激励下的前后轴侧偏刚度递推辨识。课程报告共 23 页，包含 16 页正文、23 条参考文献和 3 页 MATLAB 附录。全部结果来自数值仿真。

## 提交与编辑

- [课程报告 PDF](提交文件/车辆动力学模型辨识-课程提交版.pdf) 用于阅读或打印。封面的专业、学号和姓名留空，日期沿用模板。
- [LaTeX 主文件](report/main.tex) 中的 `studentmajor`、`studentnumber`、`studentname` 和 `submissiondate` 控制封面信息。
- `report/references.tex` 收录参考文献，`report/figures/` 存放图 2、3、5。图 1 和图 4 在主文件中用 TikZ 绘制。
- `matlab/` 包含主程序、车辆模型、递推算法、两批配对噪声及四张参考结果表。
- `analysis/` 保存生成论文插图的辅助 Python 脚本。编译报告或运行 MATLAB 时无需安装 Python。

## 从源码生成提交文件

在项目根目录执行 `make`。需要 XeLaTeX、ctex、Fandol 字体、TikZ、listings、make 和 zip。编译中间文件写入 `build/`。命令成功后，`提交文件/` 中有课程报告和 MATLAB 复现包。

- `make pdf` 连续编译两次并更新 PDF。
- `make package` 仅生成 MATLAB 复现包。Git 中保留完整的 MATLAB 源码和数据，生成的复现包不重复纳入版本控制。

若使用 LaTeX 编辑器，请在 `report/` 中用 XeLaTeX 连续编译 `main.tex` 两次。附录从相邻的 `matlab/` 目录读取代码，需要保持目录结构。

## 复现实验

在 MATLAB 中将当前目录切换到 `matlab/` 或复现包解压目录，运行以下命令。已在 MATLAB R2025a 下验证。

```matlab
run_vehicle_identification
```

保留 `vehicle_noise.mat` 可复用报告中的两批噪声，每批 128 次。结果生成在 `matlab_results/`。用 `reference_results/` 中的四张 CSV 复核基准工况、独立批次、配对次数及置信区间。工况 C 中 FF-RLS 和 G-DF 分别有 2 次和 80 次持续达标，独立批次分别为 12 次和 78 次。

如需重绘论文插图，在项目根目录依次运行 `python3 analysis/experiment.py` 和 `python3 analysis/extended_experiments.py`。脚本使用 NumPy、Matplotlib 和中文字体，在 `analysis/` 下生成 CSV 和图片。核对后可将所需图片复制到 `report/figures/`。图 4 以主文件内的 TikZ 版本为准。
