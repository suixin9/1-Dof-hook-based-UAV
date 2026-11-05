"""Human documentation, dependency record and ZIP packaging (no network actions)."""
import pathlib,shutil,hashlib,zipfile

def package(out,p,r):
    source=pathlib.Path(__file__).resolve().parent
    for name in ['build.py','deliver.py','render.py','package_files.py','requirements.txt']:
        shutil.copy2(source/name,out/name)
    a=r['mass'];pa=r['parts'];size=r['print_combined_size_mm']
    text=f'''# 独立无人机载荷：payload-ring-v1

本设计是独立载荷，不是电池底座或长杆挂钩。全部单位为 **mm**。
最终采用用户修订并确认的 **Ø10圆截面环带及Ø10直杆**；保留环外径96、环心Z80、总高128，内径改为76。
本目录只新增本次设计，不替换仓库已有版本。

## 文件与预览

- [完整ZIP](payload-ring-v1.zip)
- [正视图](front.png)、[侧视图](side.png)、[等轴测](isometric.png)、[装配剖视](assembly_section.png)
- [带尺寸正视图](dimension_front.png)、[打印摆放图](print_layout.png)、[PDF尺寸核对图](dimension_check.pdf)
- `hook_ring_stem.step/.stl`：A件，钩环＋直杆＋插头，一体。
- `payload_block.step/.stl`：B件，底块、盲插孔和横孔。
- `assembly.step`：装配坐标下两个独立实体；未包含金属紧固件。
- `payload_parts.3mf`：真正的模型3MF，mm，两独立可选取对象，已转换至打印坐标且互不重叠。
- `hook_ring_stem.3mf`、`payload_block.3mf`：单件模型3MF。
- `validation.json`：实体、STEP回读、网格、3MF、间隙、开口、体积等检查数据。
- `SHA256SUMS.txt`：包内文件校验值；不包含校验表自身和ZIP，避免循环依赖。

## 最终尺寸与坐标

| 项目 | 最终值 |
| --- | --- |
| 底块 | X60 × Y40 × Z12，底面Z0，中心X0 Y0，外角保留直角 |
| 环 | X-Z平面，中心(0,0,80)，外径96，内径76，圆截面Ø10（沿Y包络10） |
| 环中心线 | 半径43，从−15°逆时针到285°，主体包角300° |
| 开口 | 缺口扇区−75°至−15°，中心线−45°朝右下；两端球面R5平滑封头 |
| 实测模型开口净距 | {r['opening_gap_mm']:.5f}，对两端实际BRep曲面作最短距离计算 |
| 直杆 | Ø10，名义外露Z12至Z32，长度20；上端球面过渡并与环融合，根部R2 |
| 插头 | 圆角矩形8×6、R1，Z4至12，中心X0 Y0 |
| 插孔 | 圆角矩形8.3×6.3、R1.15，深8.2，孔底Z3.8，开口Z12 |
| 插接间隙 | 每侧0.15（打印试配起点），底部0.20 |
| 螺栓孔 | 两件Ø3.4通孔，轴线沿Y，X0、Z8 |
| 装配包络 | 96×40×128（根部圆角未扩大核心外形） |

**连接尺寸的必要调整：**原建议10×8插头的R1圆角外轮廓半径最大6mm，会超出修订后半径5mm直杆。
因此插头改为8×6，匹配插孔改为8.3×6.3，其余插入深度、孔径、孔位不变。
新插头R1圆角外轮廓最大半径约4.606mm，可被Ø10杆肩覆盖。
计算肩部承托面积约 {r['stem_shoulder_seating_area_mm2']:.2f} mm²。
插头螺栓孔两侧、上下最小名义余肉均为2.3mm；插孔底板3.8mm；这些是几何尺寸，不是强度认证。
圆截面采用大半径43、小半径5的环面主体，球面封头；不采用旧版8×8圆角矩形环带。

## 装配与紧固件

1. 清理孔内和插头支撑、毛刺。先试配，必要时根据实打印件修正间隙；勿硬压。
2. 保持开口朝右下，将插头从上方沿−Z插入；杆肩坐在Z12底块顶面，底端留0.2间隙。
3. 对齐X0、Z8的Ø3.4孔，沿Y穿入 **M3×50金属螺栓**，两侧加M3平垫片，配M3防松螺母。
4. 适度紧固，避免压溃塑料；检查螺母完全啮合、接头无明显间隙。定位由非圆插头实现，固定由金属螺栓实现。

夹持长度为底块Y向厚40mm。按两片约0.5mm垫片、防松螺母约4mm、额外至少1mm露牙估算，约需46mm有效杆长，故推荐M3×50。
采购时核对螺栓头型、螺纹长度、螺母高度和实际露牙；紧固件未建入装配STEP。
无打印内螺纹、无螺母沉槽，不依赖胶水或摩擦插紧。
插头仅能防止连续转动，矩形截面仍允许180°反装；必须人工确认开口方向。未增加未经要求的防呆凸键。

## 体积与重量估计

| 零件 | CAD实体体积cm³ | PLA 1.24g/cm³ | PETG 1.27g/cm³ |
| --- | ---: | ---: | ---: |
| A 环＋杆＋插头 | {pa['hook_ring_stem']['volume_mm3']/1000:.5f} | {pa['hook_ring_stem']['volume_mm3']*.00124:.2f}g | {pa['hook_ring_stem']['volume_mm3']*.00127:.2f}g |
| B 底块 | {pa['payload_block']['volume_mm3']/1000:.5f} | {pa['payload_block']['volume_mm3']*.00124:.2f}g | {pa['payload_block']['volume_mm3']*.00127:.2f}g |
| 打印件合计 | {a['total_parts_cm3']:.5f} | {a['PLA_parts_g']:.2f}g | {a['PETG_parts_g']:.2f}g |
| 加8g金属紧固件预算后 | — | **{a['PLA_total_g']:.2f}g** | **{a['PETG_total_g']:.2f}g** |

以上为实际CAD净实体体积乘密度的**实心估计**，不是切片结果、实测重量或承重数据。
具体耗材密度、吸湿、孔洞偏差、切片壁厚与填充、粘附结构均会影响结果。
8g是紧固件余量，不是已采购紧固件的称重。可移除支撑、裙边与筏层不属于装配重量，但会额外耗料。
本方案估计在80g以内，接近70g目标，无需在底块内开减重腔。

## 打印摆放、支撑和3DP-201限制

| 项目 | 占地X×Y | 高度 |
| --- | --- | --- |
| A：环面平行平台，装配坐标绕X旋转90° | 96×124 | 10 |
| B：底面朝平台、插孔朝上 | 60×40 | 12 |
| 两件同盘，X方向间隔10 | 166×124 | 12 |

以上为模型占地，另留支撑、裙边、摆放边距和机器禁区。**3DP-201具体成型范围尚未核实**，可分别使用单件3MF打印。
STL/STEP保留装配坐标，直接导入STL时需按上述旋转和移至平台；3MF已放至打印位置，无需按装配姿态打印。

环与杆均为Ø10，所以本次修订后不再有旧版“8mm环带比Ø12杆底面高2mm”的整体悬空。
但圆截面只有狭窄线状首层接触，环与直杆的下侧圆弧在初始约1.46mm高度内存在大于45°的悬垂，需在切片中设置合适支撑、接触间隙与平台粘附。
插头沿Y仅厚6mm，平放后其下表面位于打印Z约2mm，插头与肩部的台阶需要可移除支撑；不要堵塞定位面。
根部过渡下侧也应检查支撑覆盖。环面平放有利于环内受力方向的层内连续性，但不能据此保证承载能力。
平放A件后其螺栓孔轴线转为竖直；B件横孔仍水平，Ø3.4顶部需检查小跨度桥接/下垂，通常优先试打确认，必要时设置可清理的局部支撑。
盲插孔朝上，不建议把难清除的支撑塞入孔内。装配前确认盲孔底无残留。

已对最终打印网格执行向下法线超过45°的几何筛查，详见 `geometric_overhang_screen`；它是保守候选区域检查，不能替代具体机器切片与首层检查。
3MF只含网格模型和摆放，**不含机器、耗材、温度、打印速度或G-code预设**。最终切片前核实机器、材料和支撑设置。

## 已做检查与范围

- A、B各一个有效BRep实体，体积为正；根部R2和球面封头随实体通过有效性检查。
- STEP分别回读为单实体，装配回读仍为两个独立实体；回读体积相对差小于0.001%。
- STL从导出的二进制文件重新读取：闭合、每边两面、绕向一致、一个连通分量、正体积；网格体积与CAD差小于0.2%。
- 球面极点与曲面接缝在0.00001mm网格精度下合并，去除折叠退化三角形，再验证封闭性；不会通过改后缀伪造3MF。
- 3MF重新打开ZIP、检查OPC结构、mm单位、对象/摆放数量、三角索引与封闭性；两个对象有10mm间距，无重叠且不低于平台。
- 装配实体交叠体积为0；杆肩接触为预期接触。插头沿Z插入扫掠与底块无实体干涉。
- 插头最小间隙实算0.15mm；螺栓轴线检查使用同轴Ø3.4圆柱，两个零件中均无堵孔实体。
- 实际封头曲面最短距离为33mm，不使用未经检验的“约36mm”。
- 环中心线半径43大于管半径5，主体无环面自交；实体有效性和网格流形检查通过。未另做全三角对的数值自交枚举。

**尚未验证：**实际打印公差、机器成型尺寸、支撑拆除效果、实物重量、紧固扭矩、静态/动态承重、疲劳、冲击、飞行安全和挂接成功率。
应先做接头试配和地面逐级载荷试验；目前文件不是已验证可飞行/承载的认证设计。

## 参数化重建与依赖

在Python 3.12环境测试。使用CadQuery/OpenCascade实体建模，Matplotlib按真实CAD网格输出预览，ReportLab生成PDF，标准库写OPC/3MF及ZIP。

```bash
python -m pip install -r requirements.txt
python build.py --out /path/to/new-output-directory
```

输出目录必须尚不存在，以防覆盖文件。修改 `build.py` 顶部 `P` 字典调整参数；孔位、接头和图纸还需同步核对，不建议未经复查任意更改拓扑。
`build.py`负责建模，`deliver.py`负责导出/回读验证与图纸，`package_files.py`负责说明/校验和打包。脚本不执行git操作或上传。
第三方构建版本见requirements；网格公差0.015mm、角度公差0.06rad，最终焊接网格坐标精度0.00001mm。
图纸是尺寸核对图，不是带完整GD&T和制造验收公差的生产工程图。
'''
    (out/'README.md').write_text(text,encoding='utf-8')
    files=sorted(f for f in out.iterdir() if f.is_file() and f.name not in ['SHA256SUMS.txt','payload-ring-v1.zip'])
    sums=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files)
    (out/'SHA256SUMS.txt').write_text(sums,encoding='utf-8')
    with zipfile.ZipFile(out/'payload-ring-v1.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file() and f.suffix!='.zip':z.write(f,'payload-ring-v1/'+f.name)
