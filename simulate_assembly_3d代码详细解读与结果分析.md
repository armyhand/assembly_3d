# 三维装配触觉探索：无穿透首次接触、代码解读与实验分析

## 1. 任务和本次版本

唯一运行入口为`simulate_assembly_3d.py`。已知8类互补模板，凹凸对象位姿固定且未知；获得接触点时没有对象身份或同对象分组。环境为连续平板上的突起或挖出的孔。球、圆柱、圆锥及组合体以封闭凸多面体CSG表示，探针母头是外圆柱减去配合几何形成的真实壳体。

本版使用无穿透首次接触，不对点/线/面分类。每次从板上安全起点沿固定姿态直线下降，首次碰到任意环境实体即停止，返回双方真实共同边界点。仅使用现有8种探针，不增加细触针，也不改变环境几何或定位容差。纯板面接触不进入对象匹配；探针已经进入板下后的真实孔口接触予以保留。

## 2. 几何离散、连续碰撞和接触点

`primitive_poly()`将圆柱/圆锥离散为16边棱柱/棱锥，球体为42顶点80面的二十面体细分。组合体使用凸基元并集；孔和平板用逐半空间裁剪做凸分解，母头也采用真实外壳减去全部配合基元。分解的内部面不作为额外观测边界。碰撞和拟合使用同一多面体模型；对理想连续曲面的逼近误差仍存在，不能把多面体精度宣称为精确CAD球面。

`sat_sweep()`使用双方全部面法向以及全部边方向叉积构成完整分离轴集合。对每个凸体对，沿固定朝向平移的投影区间求出重叠时间区间；全环境最早进入时间决定停止位姿。这是连续检测，不会因终点穿过细小障碍或步长过大而漏检。路径中不改变姿态，接触前没有物理穿透。

停止后`common_boundary()`将双方顶点与边按对方全部半空间裁剪，求共同边界。只在几何共边/共面时才可能出现多个交集点，不利用宽距离门限把邻近或穿越曲面判作重合。接触容差2e-7 mm用于浮点运算；点再经工具与环境的CSG特征边界核对。普通首次接触通常一个点；严格重合时最多返回3个分散的真实交集代表点。此采样上限不等于声称重合接触集合只含3个数学点。

本版接触坐标不加噪声。机器人实际停止位姿和blocked状态属于公开执行反馈。query_scene不返回真实对象ID或同对象分组；owners只留在独立审计通道，用于离线评价。工具是否已进入板下由实测停止位姿与已知工具顶点计算，不能把所有z=0点删除：孔口边缘也是几何真实边界。纯板面阻挡仍停止运动，工具不会被瞬移到板下。

## 3. 形状、探针和动图表现

![独立探针形状与母头壳体/内腔](results/probe_geometry.png)

各比例子目录分别保存环境几何图。实际运行的每种策略各有一个四视窗动图：A为环境真实轮廓及实际探针中心；B为实际夹持物体与本步新增精确接触点；C为累计接触点云；D为估计形状与匹配点云。C/D不画真实几何背景，B单独放大工具，新增点用红色星标。只为实际运行的方法生成回放和结果分析。

## 4. 动态聚类与位姿匹配

Belief.update先以0.25 mm体素去重接触点，最多2000点。contact_groups按板面投影连接邻近点，并用模板投影尺度约束合并/拆分。正高度突起接触和非正高度孔接触分别处理；同一孔的z=0孔口与深处孔底不因高度差而被拆成两个对象。此过程每步重新执行，不读取真实标签。至少5点开始拟合，少点簇继续参与动作选择，不被丢弃。

free_samples用已知工具的真实凸片顶点、面重心和片内部点，在实测停止位姿构建空闲空间证据。探针材料不可能与环境材料重叠：对凸体，板上探针样本必须位于模板外；对凹孔，板下探针样本必须位于孔模板内。每步将这些样本以0.6 mm体素加入内存，最多18000点；每簇只取其附近对应半空间的最多120个样本参与拟合。纯板面动作虽然没有对象接触点，也可能通过空闲空间约束排除错误候选。

fit_candidate对每簇和每个模板最小化表面零集残差与空闲空间不等式违约。设接触为p，工具空闲样本为q，模板隐式场为f：凸体违约为min(f(q),0)，凹孔违约为max(f(q),0)。空闲残差按样本数归一化后乘2，与接触等式一起优化六维位姿。先用平滑基元场、多深度和多偏航初始值搜索盆地，保留不同姿态的较优启动，再用与碰撞相同的多面体场优化；圆锥额外覆盖不同倾斜符号。平滑场只用于初始化。

热启动最多85次函数评估；候选残差未收敛且本簇新增至少8点时，重新进行多起点搜索。按簇新增点触发重启，避免全局步数与局部更新错位导致永不重启。Hungarian一对一库存指派及拒绝列生成候选地图，六个扰动指派表示有限模板歧义；高残差簇允许拒绝。此实现仍是有限多假设局部优化，不保证全局最优。

每个MAP估计额外报告confirmed：至少12点、满足模板的可观测秩、禁止当前指派后的替代代价间隙>1、表面均方残差<0.015、局部协方差给出的3倍最大平移标准差<1 mm且3倍可观测角度标准差<5度。球体忽略旋转，圆柱和圆锥只计可观测轴方向。confirmed是基于局部线性化及工程尺度的接受判据，不是经过统计校准的概率保证。MAP正确、被接受且正确、被接受但错误分别评价，证据不足时保留未确认状态。

成功要求所有8类及凹凸角色正确，中心误差<1 mm，对称等价姿态误差<5°。球体旋转不可观测而视为等价，圆柱绕轴旋转和轴向正负等价，圆锥绕轴旋转等价；组合体按完整三维旋转评价。

## 5. 四策略与IG动作生成

### 5.1. 策略入口、状态和一次动作的含义

当前IG对应`Policy.next()`的信息增益分支，单个候选动作由`command_at()`生成，并由`Policy.information()`评分。一次动作是：选定探针、目标平面位置和固定朝向，从板上安全位置竖直下降，首次接触环境材料后停止。一次动作不包含接触后的横向滑动、绕障或插入装配。下面按当前实现逐步说明，不把文献中的理想IG直接当成本程序的实现。

策略只读取`Belief`保存的接触点、动态空间簇、模板拟合结果、局部位姿协方差和候选地图，以及公开探索范围与历史动作；不读取真实对象ID、真实中心或场景生成时的分区。`run_one()`中的真值评价和几何审计在策略外执行。

四种方法共享碰撞后端、几何和预算。`random`均匀产生候选平面位置；`raster`按`(step*137)%len(grid)`遍历公开栅格。其输入中的z最终都被`command_at()`改成-12 mm，因此随机z不构成高度搜索，raster也没有独立扫描不同终点高度。`frontier`与IG共享发现调度、局部选簇和候选位置，主要区别在局部候选的评分及倾角分配。

### 5.2. 第一步：建立当前有限候选地图

每次实际执行后，`Belief.update()`重新聚类；对至少5点的簇逐一拟合8个库存模板。每个候选记录模板编号、六维位姿、拟合代价和协方差。候选代价`score=cost/0.01`，其中`cost`来自接触表面残差与空闲空间违约残差。

把“空间簇—模板”代价组成矩阵，每个真实模板最多指派一次，并给每簇增加代价为5的拒绝列。第一张地图是未加扰动代价的Hungarian最优指派；另外5张来自幅度0.6的Gumbel扰动指派。地图记录其对象估计列表以及未加扰动的总成本$C_m$，并用$w_m=\exp(-C_m)/\sum_j\exp(-C_j)$归一化。

这里的“候选地图”是一种对当前已观测簇的模板指派及位姿解释，不是环境真值地图，也不是栅格占据图。各地图共享当前的分簇结果；它们没有独立采样不同的聚类划分，也没有给尚未发现的对象生成完整位姿假设。扰动可能产生重复地图，代码没有去重，重复项仍占据权重。

### 5.3. 第二步：决定全域发现还是局部补采样

`public_grid()`在120×80 mm范围内生成间距4 mm的600个公开位置。记栅格点到历史目标平面位置的最近距离为$d(x)$；没有历史时统一取50。若栅格点距某个已有接触簇的均值小于11 mm，就把该处覆盖分数乘0.05；多个簇影响可以叠乘。选覆盖分数最大的栅格点作为全域动作位置。

以下情况直接执行全域覆盖：尚无空间簇；已有簇不足8个且`step%3==0`；或者簇不足8个且每个簇11 mm邻域内的历史动作均不少于40次。后一个条件用于避免只在已知对象附近重复采样而遗漏小孔。“8个簇”不保证“8个真实对象”，因为这里仍使用在线聚类结果。

全域分支不调用信息增益预测，直接使用`direction=0`的竖直锥尖，并把本步诊断的`mi`、`pose`和`distinct`记为0，`coverage=True`。因此IG图中的零信息分数可能来自主动覆盖动作，不必然表示预测器认为该位置没有信息。

### 5.4. 第三步：按证据不足程度选择一个局部簇

若进入局部分支，先对每个簇计算启发式优先级。设簇内点数为$n_g$、11 mm邻域历史访问次数为$v_g$，基础优先级为：

$$
P_g=\frac{40}{n_g+2}+\frac{2}{\sqrt{v_g+1}}+2.
$$

若找到中心距离小于8 mm的拟合轨迹，且该轨迹有当前MAP估计，则令$V_g=\operatorname{tr}(\Sigma_{tt})+20\,\operatorname{orientation\_variance}(e)$，并补充$\min(2,V_g)-2+\min(2,20\,\mathrm{cost})$。平移协方差、可观测角度方差和拟合残差较大时，会提高继续采样的优先级；若估计已`confirmed`且簇内至少18点，最后将优先级乘0.04。

选择优先级最高的一个簇；并未对所有对象的所有候选动作共同最大化全地图IG。少于5点、尚不能拟合的簇仍能凭点数与访问次数获得补采样机会。

### 5.5. 第四步：围绕所选簇生成18个位置

平面采样中心$c_{xy}$采用接触点投影包围盒的中点，避免把偏在一侧的点云均值直接当成几何中心。令最大投影跨度为$L_g$，尺度为$e_g=\operatorname{clip}(L_g/2+1,2.5,7)$ mm；再以这个中心重新统计11 mm邻域访问次数$v$。

对$j=0,\ldots,17$，令$\theta_j=(v+j)\times2.399963$，$r_j=e_g\,[0,0.25,0.5,0.75,1,1.25]_{(v+j)\bmod6}$，生成$c_{xy}+r_j(\cos\theta_j,\sin\theta_j)$。位置限制在$x\in[1,119]$、$y\in[1,79]$ mm。黄金角与6档半径使候选包含中心、小半径和外围位置；最大采样半径为8.75 mm。

位置新颖性为$N_j=\operatorname{clip}(d_j/2,0,1)$，$d_j$是候选尖端目标到任一历史目标的最近平面距离；没有历史时取1。它鼓励换位置，不直接计算接触点新颖性，也不意味着新位置一定能产生新接触。

### 5.6. 第五步：将位置和倾角转换为完整动作

第0步使用命令行指定的`start_kind`，以后固定使用已有的1号圆锥公头；`female=False`。最近280次实验的初始工具本身也是1号圆锥。因此当前IG并未在线选择8种模板中的最佳探针，也未探索公母头切换。

IG第$j$个位置只绑定一个`direction=(v+j)%5`，不是对18个位置各穷举5种朝向。取$\tau=[0,0.18,-0.18,0.32,-0.32]_{\mathrm{direction}\bmod5}$，旋转向量为$(\pi+\tau,\ 0.12\sin(2.399963\,\mathrm{direction}),\ 0)$，单位rad；这是Rodrigues旋转向量，不是直接的欧拉角。`frontier`则先选位置新颖性最大者，再用`v%5`分配倾角。

候选平面坐标表示希望锥尖经过的位置。`command_at()`减去旋转后局部锥尖$(0,0,8.5)$ mm相对探针中心的平面偏移，得到探针中心终点；终点中心z固定为-12 mm。真实执行从该终点上方70 mm开始，即中心z=58 mm，保持朝向不变向下运动。最终停止高度由碰撞决定，不能把-12 mm误认为每次都实际达到的深度。

### 5.7. 第六步：准备探针表面与有限位姿假设

`probe_samples()`从实际凸分解收集顶点、每条边的1/4、1/2、3/4插值点以及三角面重心；用探针CSG边界筛掉内部分片面，以0.3 mm体素去重后最多保留2000点，再均匀按索引取最多80点。缓存按`(kind,female)`复用，随后变换到候选终点位姿。

`Policy.information()`只用`belief.maps[:3]`，这是生成列表的前3张，并未按权重重新排序。每张地图仅保留中心平面距离探针中心终点小于23 mm的对象。每张地图产生两份预测：第一份使用原估计位姿；第二份按六维协方差的对角标准差独立加入正态扰动，平移标准差每轴上限1.5 mm、旋转向量每轴上限0.2 rad。这里没有使用协方差的相关项，也没有把球体的对称旋转专门从采样中消去。

每次候选评分使用固定`RandomState(117)`，减小候选间随机抽样波动；它并不替代实验布局种子，也不是真实物理噪声。最多得到6份“地图指派＋位姿样本”联合假设，每份初始权重为对应地图权重的1/2。没有地图时预测函数直接返回三个0。

### 5.8. 第七步：预测首次阻挡和有限观测

对每份联合假设，`material_at()`用隐式CSG场表示材料。初始$F(q)=-q_z$，板下为材料；对凸体更新$F\leftarrow\min(F,\max(f_e(q),-q_z))$，加入板上的突起；对凹孔更新$F\leftarrow\max(F,-f_e(q))$，挖去空腔。$F\le0$视为材料或边界。这里只使用当前候选地图中的局部对象，未知对象和被截去的远处对象不参与预测。

把探针表面样本从终点向上平移$h\in\operatorname{linspace}(42,0,29)$ mm，按从高到低寻找第一次有表面样本进入材料的高度区间，再二分7次，采用尚未占据一侧的`high`作为停止偏移。其区间内细化分辨率约为$1.5/128=0.0117$ mm，但80点表面采样和粗高度搜索仍可能漏掉局部材料，不能据此宣称预测碰撞精度为0.0117 mm。

预测从中心z=30 mm开始，真实执行从z=58 mm开始；预测区间更短。如果预测最高处已占据，代码会停留在首个高度而不向上扩展。该近似与真实连续SAT碰撞要分开理解。

在预测停止位置，取绝对材料场残差最小的最多3个探针样本；它们是预测近接触点，不是实际执行返回的严格共同边界点。若它们与某个候选模板表面的场绝对值小于0.25 mm，就将`feature=True`。这里没有完全复用`query_scene()`对孔口、板面和凹凸半空间的过滤，因此可能把纯板面附近的预测判成特征接触。

有限观测编码为$Y=(\operatorname{round}(h/0.25),\,\mathbf{1}_{\mathrm{feature}})$。其中$h$是相对终点的停止偏移；终点中心z固定为-12 mm，所以它与停止中心高度只差常量。编码不包含完整接触坐标或对象身份。若所有29档都没有预测阻挡，编码取`(-999,0)`。即使实际只碰到板面，停止位姿本身仍是可测执行反馈。

### 5.9. 第八步：计算离散观测互信息

将最多6份联合假设的权重在所选子集中重新归一化，记为$\widetilde w_i$。设不同观测编码共有$K$种；第$i$个假设预测编码为$y_i$，通道按下式平滑：

$$
P(Y=k\mid H=i)=0.92\,\mathbf{1}_{k=y_i}+\frac{0.08}{K}.
$$

先计算$P(Y)=\sum_i\widetilde w_iP(Y\mid H=i)$，然后计算：

$$
I_{\mathrm{discrete}}=\max\left(0,\ H(Y)-\sum_i\widetilde w_i H(Y\mid H=i)\right).
$$

`entropy()`使用自然对数，信息单位为nat；代码中的`distinct`就是$K$。当所有假设预测相同编码时，离散互信息为0；不同假设预测不同停止高度或特征接触有无时，通常能得到正值。0.08是防止有限通道过于确定的工程平滑量，不表示真实接触坐标加入了噪声。

严格说，这里随机变量$H$包含“地图编号＋两次位姿取样编号”。程序没有先把同一地图的两次预测合并成$P(Y\mid M=m)$再计算纯地图$I(M;Y)$，因此此项也会奖励同一地图内部的位姿差异。图中沿用的“map MI”标签应按这个联合假设含义解读，不能视为严格的纯模板身份互信息。

### 5.10. 第九步：计算局部位姿的log-det信息项

仅对每张地图的原估计位姿，即`draw==0`，使用上述0.25 mm范围内的预测可达点。对模板场关于六维位姿做中心差分，平移扰动0.005 mm、旋转向量扰动0.001 rad，得到$J\in\mathbb{R}^{r\times6}$，其中$r\le3$。利用当前拟合协方差$\Sigma_e$构造：

$$
A_e=I_r+\frac{J\Sigma_eJ^\mathsf{T}}{0.15^2},\qquad
G_{\mathrm{pose}}=\sum_{m,e\;\mathrm{reachable}}\frac{w_m}{2}\log\det A_e.
$$

这正对应代码的`pose_gain.append(m['weight']*.5*slogdet(matrix)[1])`；可把它理解为局部高斯线性化下的位姿信息奖励。权重使用原来6张地图归一化后的$w_m$，没有再除以被选前3张地图的权重和；第二份扰动位姿也不累计此项。因此不能把它写成与离散项相同权重体系下的完整期望信息增益。

0.15 mm是设计位姿信息尺度，不是实际观测噪声。拟合协方差还来自0.08 mm的残差尺度和正则先验；它是局部近似，可能受局部极小值与可观测性影响。实现对完整六维协方差计算此奖励，没有像风险函数那样显式剔除所有对称方向。离散项已包含部分位姿采样影响，再加log-det可能重复奖励位姿差异，当前权重属于经验设置。

### 5.11. 第十步：合成效用并选择局部动作

对18个“位置＋指定倾角”候选分别计算：

$$
U(a_j)=I_{\mathrm{discrete}}(a_j)+0.10\,G_{\mathrm{pose}}(a_j)+0.5\,N_j.
$$

`np.argmax()`选得分最大的动作，平分时取候选列表中的首项。离散项倾向于区分当前有限假设；位姿项倾向于约束协方差较大的方向；新颖性项抑制位置重复。没有模板地图时，两个信息项为0，局部选择退化为位置新颖性选择。

代码只优化已经选中簇的这18个候选，不是全动作空间优化。它也没有对每个候选真正调用一次`Belief.update()`后再评价整体风险下降；全域发现与局部簇优先级是评分外的调度规则。`decisions`记录执行动作的`mi`、`pose`、`novelty`、`score`、`distinct`和`coverage`，用于IG诊断图。

### 5.12. 第十一步：真实执行、更新与下一步闭环

`run_one()`将选中动作交给`query_scene()`，用完整凸分解和连续SAT求真实首次接触。每动作最多返回3个无对象标签的共同边界点，并返回实测停止位姿。预测近接触点不会被直接加入真实接触点云；真实隐藏几何只在执行模拟器与离线审计中使用。

随后`Belief.update()`加入接触点和已知探针材料占据的空闲证据，重新聚类、拟合、库存指派并评估每个点对所有现有轮廓及未解释类的匹配。即使本步没有特征接触，也更新空闲证据并重新评估不确定性。空闲证据通过拟合与地图间接影响之后的IG；当前观测编码没有单独表示完整负观测点集。

每步综合风险为$R=0.20A+0.20P+0.25M+0.20E+0.15D$，分别为点轮廓关联熵、可观测位姿风险、缺失模板比例、未解释比例以及候选地图标签分歧。这里$D$是在同一组空间簇上比较不同模板指派，不是独立聚类后验。IG的$U$与这个$R$不是同一个目标函数，因此预测信息较高不保证本步$R$下降，也不保证真实定位更准确。

完整循环可按以下伪代码对应源程序：

```text
读取当前接触点、历史动作和Belief候选地图
若达到全域覆盖条件：选公开栅格覆盖分数最大点，生成竖直动作
否则：按点数、访问、协方差和残差选择一个簇
      在簇附近生成18个黄金角位置，每位置绑定一个倾角
      对每个动作：取前3张地图×2份位姿，预测停止偏移与特征接触
                  计算联合假设互信息、局部位姿log-det和位置新颖性
      执行综合效用最大的候选
用连续碰撞模拟实际停止，只采集真实共同边界点
更新空闲证据、动态聚类、模板匹配、候选地图及逐步风险
记录离线定位结果，进入下一步
```

### 5.13. 当前方法的适用边界与本批实验的对应关系

当前方法是带有限假设信息预测的分层主动探索；信息增益真实参与局部动作排序，但并非对完整场景后验、动态聚类和所有未知对象求精确期望熵下降。主要近似包括共享单一聚类、只取前3张地图、每地图两份位姿、最多80个工具表面样本、有限停止观测编码、预测与真实碰撞过滤差异，以及经验位姿权重和覆盖调度。

这些限制与最近280次实验的结果一致：IG末步完整定位60/70，frontier为57/70；IG首次完整定位截断均值527.243步，frontier为552.614步。但风险AUC分别为0.1342与0.1286，第160步正确对象数为2.957与3.543。当前IG具有小幅最终定位优势，却没有使综合不确定性比frontier下降更快；仅能依据第6—8节的最新实验如实评价，不能因采用IG公式而宣称全面更优。仅使用现有8种探针时，部分孔内表面仍可能无法通过这些直线动作观测。

## 6. 实验配置与总体结果

种子[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]；凸体数[1, 2, 3, 4, 5, 6, 7]；初始工具[1]；方法['random', 'raster', 'frontier', 'information_gain']；每次800步；共280次、224000次动作。墙钟时间10339.2s。源码SHA256=d9acaae8cc528b276b3f39b1bd558f3f688c2e82d448329c52c3e270a13cad37。正式实验满足至少10种子、至少160步。

本节SHA256记录实际完成280次实验时的源码。此后仅补充逐行中文注释、IG实现解读及报告文本生成，不修改几何、策略数值计算或实验配置；保留图表和数值仍来自上述批次。

本文结果与分析仅来自上述最新批次，不混入任何历史版本或早期验证数据。同一种子在四方法间共享几何布局、角色配置与初始工具，七种凹凸比例也共享该布局；独立布局数量是种子数，各比例不能额外充当独立布局。所有方法使用相同800步默认预算、后端与几何精度，本批实际步数以上述配置为准。

| 策略 | 运行数 | 末步八对象成功 | 平均正确对象/8 | 首次完整定位截断步数 | 风险AUC | 平均秒/步 |
| --- | --- | --- | --- | --- | --- | --- |
| random | 70 | 1 | 4.214 | 800.900 | 0.3413 | 0.355 |
| raster | 70 | 0 | 3.529 | 801.000 | 0.3872 | 0.264 |
| frontier | 70 | 57 | 7.757 | 552.614 | 0.1286 | 0.681 |
| information_gain | 70 | 60 | 7.800 | 527.243 | 0.1342 | 0.783 |

本批末步完整定位118次；预算内曾达到完整定位118次。首次完整定位只对成功运行存在；汇总表将未达标运行按预算加1计入，不表示预算外成功。第160步平均正确对象数为1.832，末步平均为5.825；扩大预算带来的收益不能全部归因于算法修改。

| 策略 | 平均被接受数量 | 被接受且正确 | 被接受但错误 |
| --- | --- | --- | --- |
| random | 2.543 | 2.457 | 0.086 |
| raster | 1.743 | 1.743 | 0.000 |
| frontier | 5.700 | 5.700 | 0.000 |
| information_gain | 5.571 | 5.571 | 0.000 |

| 策略 | 第160步正确/8 | 预算内曾完整定位 | 成功运行首次达标均值 | 全过程最大误确认数 |
| --- | --- | --- | --- | --- |
| random | 0.600 | 1 | 794.000 | 1 |
| raster | 0.229 | 0 | 未达标 | 1 |
| frontier | 3.543 | 57 | 495.965 | 2 |
| information_gain | 2.957 | 60 | 481.617 | 3 |

成功运行首次达标均值只统计预算内实际达标的运行，需与成功数量一起阅读。误确认数以离线真值评价；末步误确认数为0不代表探索全过程均无误确认。

| 策略 | 末步成功率 | 正确对象均值±运行标准差 | 成功运行首次定位中位数 | 末步全定位连续保持步数均值 |
| --- | --- | --- | --- | --- |
| random | 1.4% | 4.214 ± 1.851 | 794.0 | 0.1 |
| raster | 0.0% | 3.529 ± 1.528 | 未达标 | 0.0 |
| frontier | 81.4% | 7.757 ± 0.572 | 442.0 | 228.6 |
| information_gain | 85.7% | 7.800 ± 0.576 | 438.0 | 242.4 |

本批四种方法均在7种比例下各运行10次，每种方法合计70次。IG末步完整定位60次，成功率85.7%，frontier为57次、81.4%；random仅1次、1.4%，raster没有完整定位成功。IG和frontier平均正确定位7.800和7.757个对象，均明显高于random的4.214和raster的3.529，但两种主动策略之间仅相差0.043个对象。不能把这项小幅描述性差异解读为IG在所有场景均更可靠。

包含失败惩罚的首次完整定位均值，IG为527.243步、frontier为552.614步，IG低25.371步，约4.6%；只对实际成功运行计算时，均值分别为481.617和495.965步，中位数分别为438和442步。两者成功样本集合不同，因此成功样本均值不能代替所有配对条件下的比较。random唯一完整定位在第794步；raster的801仅为800步预算加1的失败标记，绝不是在第801步成功。

早期效率与最终完整定位需要分开判断：第160步frontier平均正确3.543个对象，高于IG的2.957个；风险AUC也是frontier的0.1286低于IG的0.1342。IG在本批中略有较好的最终成功率与截断定位步数，却没有实现比frontier更快的整体内部风险下降。IG约0.783秒/步，比frontier的0.681秒/步高约15.0%；这是12进程并发条件下的实测时间，不能直接等同于单进程实时控制延迟。当前信息预测与局部目标调度仍有近似误差和额外计算代价。

末步接受判据同样需要独立解读。frontier有399/560个对象实例被接受且实际正确，IG为390/560，尽管IG的MAP正确对象总数更高，其通过保守接受判据的数量反而略少。random末步有6个对象实例被错误接受；其他三种方法末步未见误接受，但探索过程中四种方法均出现过短暂误确认，单次运行最大误确认数量分别为1、1、2、3。接受标志不构成正确性的保证，特别是在局部形状相似、观测方向单一时，应继续获得新的接触证据。

运行标准差描述条件间波动，不是独立布局置信区间；最终连续保持步数统计末步之前连续满足八对象条件的动作数，末步失败计0。首次达标、末步达标和稳定保持反映不同方面，不能互相替代。

![总体对照](results/overall_comparison.png)

![逐步不确定性](results/uncertainty_components.png)

![MAP正确定位与接受判据对照](results/localization_reliability.png)

![七档凹凸数量对照](results/ratio_comparison.png)

![IG实际预测信息](results/information_gain_diagnostics.png)

![各形状定位与每步交点数](results/shape_and_contact_diagnostics.png)

## 7. 逐比例结果与回放入口

### 孔:凸 = 7:1

![环境独立形状](results/holes_7_solids_1/environment_geometry.png)

![最终点云与估计对照](results/holes_7_solids_1/scene_comparison.png)

[random动图](results/holes_7_solids_1/exploration_random.gif) · [raster动图](results/holes_7_solids_1/exploration_raster.gif) · [frontier动图](results/holes_7_solids_1/exploration_frontier.gif) · [information_gain动图](results/holes_7_solids_1/exploration_information_gain.gif)

### 孔:凸 = 6:2

![环境独立形状](results/holes_6_solids_2/environment_geometry.png)

![最终点云与估计对照](results/holes_6_solids_2/scene_comparison.png)

[random动图](results/holes_6_solids_2/exploration_random.gif) · [raster动图](results/holes_6_solids_2/exploration_raster.gif) · [frontier动图](results/holes_6_solids_2/exploration_frontier.gif) · [information_gain动图](results/holes_6_solids_2/exploration_information_gain.gif)

### 孔:凸 = 5:3

![环境独立形状](results/holes_5_solids_3/environment_geometry.png)

![最终点云与估计对照](results/holes_5_solids_3/scene_comparison.png)

[random动图](results/holes_5_solids_3/exploration_random.gif) · [raster动图](results/holes_5_solids_3/exploration_raster.gif) · [frontier动图](results/holes_5_solids_3/exploration_frontier.gif) · [information_gain动图](results/holes_5_solids_3/exploration_information_gain.gif)

### 孔:凸 = 4:4

![环境独立形状](results/holes_4_solids_4/environment_geometry.png)

![最终点云与估计对照](results/holes_4_solids_4/scene_comparison.png)

[random动图](results/holes_4_solids_4/exploration_random.gif) · [raster动图](results/holes_4_solids_4/exploration_raster.gif) · [frontier动图](results/holes_4_solids_4/exploration_frontier.gif) · [information_gain动图](results/holes_4_solids_4/exploration_information_gain.gif)

### 孔:凸 = 3:5

![环境独立形状](results/holes_3_solids_5/environment_geometry.png)

![最终点云与估计对照](results/holes_3_solids_5/scene_comparison.png)

[random动图](results/holes_3_solids_5/exploration_random.gif) · [raster动图](results/holes_3_solids_5/exploration_raster.gif) · [frontier动图](results/holes_3_solids_5/exploration_frontier.gif) · [information_gain动图](results/holes_3_solids_5/exploration_information_gain.gif)

### 孔:凸 = 2:6

![环境独立形状](results/holes_2_solids_6/environment_geometry.png)

![最终点云与估计对照](results/holes_2_solids_6/scene_comparison.png)

[random动图](results/holes_2_solids_6/exploration_random.gif) · [raster动图](results/holes_2_solids_6/exploration_raster.gif) · [frontier动图](results/holes_2_solids_6/exploration_frontier.gif) · [information_gain动图](results/holes_2_solids_6/exploration_information_gain.gif)

### 孔:凸 = 1:7

![环境独立形状](results/holes_1_solids_7/environment_geometry.png)

![最终点云与估计对照](results/holes_1_solids_7/scene_comparison.png)

[random动图](results/holes_1_solids_7/exploration_random.gif) · [raster动图](results/holes_1_solids_7/exploration_raster.gif) · [frontier动图](results/holes_1_solids_7/exploration_frontier.gif) · [information_gain动图](results/holes_1_solids_7/exploration_information_gain.gif)

| 孔:凸 | 方法 | 运行数 | 全定位成功 | 正确对象均值 | 首次完整定位截断均值 | 风险AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 7:1 | random | 10 | 0 | 1.600 | 801.0 | 0.4637 |
| 7:1 | raster | 10 | 0 | 1.900 | 801.0 | 0.4973 |
| 7:1 | frontier | 10 | 6 | 7.300 | 703.4 | 0.1689 |
| 7:1 | information_gain | 10 | 6 | 7.200 | 684.7 | 0.1715 |
| 6:2 | random | 10 | 0 | 2.800 | 801.0 | 0.3939 |
| 6:2 | raster | 10 | 0 | 2.100 | 801.0 | 0.4412 |
| 6:2 | frontier | 10 | 7 | 7.600 | 580.0 | 0.1566 |
| 6:2 | information_gain | 10 | 9 | 7.900 | 586.1 | 0.1588 |
| 5:3 | random | 10 | 0 | 3.500 | 801.0 | 0.3654 |
| 5:3 | raster | 10 | 0 | 2.900 | 801.0 | 0.4023 |
| 5:3 | frontier | 10 | 7 | 7.700 | 625.0 | 0.1373 |
| 5:3 | information_gain | 10 | 8 | 7.800 | 618.5 | 0.1394 |
| 4:4 | random | 10 | 0 | 4.200 | 801.0 | 0.3341 |
| 4:4 | raster | 10 | 0 | 3.600 | 801.0 | 0.3776 |
| 4:4 | frontier | 10 | 8 | 7.800 | 619.7 | 0.1247 |
| 4:4 | information_gain | 10 | 9 | 7.900 | 512.7 | 0.1261 |
| 3:5 | random | 10 | 0 | 5.000 | 801.0 | 0.2991 |
| 3:5 | raster | 10 | 0 | 3.900 | 801.0 | 0.3533 |
| 3:5 | frontier | 10 | 9 | 7.900 | 571.8 | 0.1162 |
| 3:5 | information_gain | 10 | 9 | 7.900 | 484.7 | 0.1217 |
| 2:6 | random | 10 | 0 | 5.800 | 801.0 | 0.2742 |
| 2:6 | raster | 10 | 0 | 4.800 | 801.0 | 0.3317 |
| 2:6 | frontier | 10 | 10 | 8.000 | 473.7 | 0.1049 |
| 2:6 | information_gain | 10 | 10 | 8.000 | 442.7 | 0.1164 |
| 1:7 | random | 10 | 1 | 6.600 | 800.3 | 0.2588 |
| 1:7 | raster | 10 | 0 | 5.500 | 801.0 | 0.3071 |
| 1:7 | frontier | 10 | 10 | 8.000 | 294.7 | 0.0917 |
| 1:7 | information_gain | 10 | 9 | 7.900 | 361.3 | 0.1054 |

逐比例看，孔最多的7:1场景中，IG和frontier均为6/10完整定位，平均正确对象数分别为7.2和7.3；这是主动策略共同较难的条件。6:2场景IG为9/10、frontier为7/10，但IG截断定位均值586.1步略高于frontier的580.0步，说明成功率与速度并不总是同步改善。4:4和3:5场景，IG截断定位均值分别比frontier低107.0和87.1步。2:6两者均10/10成功；到1:7时，frontier为10/10、294.7步，IG为9/10、361.3步，frontier反而更好。凹凸比例的影响还与被分配为孔的模板类型、布局姿态及可达表面相关，不能只用孔数量解释全部差异。

逐次配对末步正确对象数，IG相对frontier在6个条件较高、61个相同、3个较低。具体反例包括seed=12的7:1和1:7，以及seed=16的7:1；其中后者IG仅5/8，而frontier为8/8。此表和逐次记录保留全部成功与失败，不用seed=10的动图替代总体统计。各动图只是本批seed=10的代表回放，曲线和汇总表使用全部10个种子。

| 种子 | 孔:凸 | 方法 | 初始工具 | 首次八对象达标步数 | 末步正确/8 | 末步接受且正确/8 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 7:1 | random | cone | 未达标 | 0 | 0 |
| 10 | 7:1 | raster | cone | 未达标 | 1 | 0 |
| 10 | 7:1 | frontier | cone | 760 | 8 | 2 |
| 10 | 7:1 | information_gain | cone | 742 | 8 | 2 |
| 10 | 6:2 | random | cone | 未达标 | 1 | 1 |
| 10 | 6:2 | raster | cone | 未达标 | 1 | 0 |
| 10 | 6:2 | frontier | cone | 未达标 | 6 | 4 |
| 10 | 6:2 | information_gain | cone | 787 | 8 | 3 |
| 10 | 5:3 | random | cone | 未达标 | 2 | 0 |
| 10 | 5:3 | raster | cone | 未达标 | 2 | 0 |
| 10 | 5:3 | frontier | cone | 672 | 8 | 4 |
| 10 | 5:3 | information_gain | cone | 798 | 8 | 6 |
| 10 | 4:4 | random | cone | 未达标 | 3 | 1 |
| 10 | 4:4 | raster | cone | 未达标 | 2 | 0 |
| 10 | 4:4 | frontier | cone | 453 | 8 | 5 |
| 10 | 4:4 | information_gain | cone | 459 | 8 | 6 |
| 10 | 3:5 | random | cone | 未达标 | 4 | 1 |
| 10 | 3:5 | raster | cone | 未达标 | 3 | 1 |
| 10 | 3:5 | frontier | cone | 447 | 8 | 7 |
| 10 | 3:5 | information_gain | cone | 453 | 8 | 6 |
| 10 | 2:6 | random | cone | 未达标 | 5 | 1 |
| 10 | 2:6 | raster | cone | 未达标 | 4 | 2 |
| 10 | 2:6 | frontier | cone | 632 | 8 | 7 |
| 10 | 2:6 | information_gain | cone | 544 | 8 | 7 |
| 10 | 1:7 | random | cone | 未达标 | 7 | 5 |
| 10 | 1:7 | raster | cone | 未达标 | 5 | 3 |
| 10 | 1:7 | frontier | cone | 358 | 8 | 7 |
| 10 | 1:7 | information_gain | cone | 343 | 8 | 7 |
| 11 | 7:1 | random | cone | 未达标 | 2 | 2 |
| 11 | 7:1 | raster | cone | 未达标 | 2 | 0 |
| 11 | 7:1 | frontier | cone | 未达标 | 6 | 4 |
| 11 | 7:1 | information_gain | cone | 796 | 8 | 5 |
| 11 | 6:2 | random | cone | 未达标 | 3 | 2 |
| 11 | 6:2 | raster | cone | 未达标 | 2 | 1 |
| 11 | 6:2 | frontier | cone | 358 | 8 | 5 |
| 11 | 6:2 | information_gain | cone | 422 | 8 | 6 |
| 11 | 5:3 | random | cone | 未达标 | 3 | 2 |
| 11 | 5:3 | raster | cone | 未达标 | 2 | 1 |
| 11 | 5:3 | frontier | cone | 370 | 8 | 7 |
| 11 | 5:3 | information_gain | cone | 409 | 8 | 6 |
| 11 | 4:4 | random | cone | 未达标 | 5 | 3 |
| 11 | 4:4 | raster | cone | 未达标 | 3 | 2 |
| 11 | 4:4 | frontier | cone | 360 | 8 | 7 |
| 11 | 4:4 | information_gain | cone | 372 | 8 | 7 |
| 11 | 3:5 | random | cone | 未达标 | 6 | 4 |
| 11 | 3:5 | raster | cone | 未达标 | 4 | 3 |
| 11 | 3:5 | frontier | cone | 360 | 8 | 7 |
| 11 | 3:5 | information_gain | cone | 366 | 8 | 7 |
| 11 | 2:6 | random | cone | 未达标 | 7 | 4 |
| 11 | 2:6 | raster | cone | 未达标 | 6 | 4 |
| 11 | 2:6 | frontier | cone | 342 | 8 | 7 |
| 11 | 2:6 | information_gain | cone | 366 | 8 | 4 |
| 11 | 1:7 | random | cone | 794 | 8 | 5 |
| 11 | 1:7 | raster | cone | 未达标 | 7 | 4 |
| 11 | 1:7 | frontier | cone | 334 | 8 | 8 |
| 11 | 1:7 | information_gain | cone | 334 | 8 | 8 |
| 12 | 7:1 | random | cone | 未达标 | 2 | 1 |
| 12 | 7:1 | raster | cone | 未达标 | 3 | 0 |
| 12 | 7:1 | frontier | cone | 689 | 8 | 5 |
| 12 | 7:1 | information_gain | cone | 未达标 | 5 | 2 |
| 12 | 6:2 | random | cone | 未达标 | 5 | 1 |
| 12 | 6:2 | raster | cone | 未达标 | 3 | 0 |
| 12 | 6:2 | frontier | cone | 455 | 8 | 5 |
| 12 | 6:2 | information_gain | cone | 362 | 8 | 4 |
| 12 | 5:3 | random | cone | 未达标 | 5 | 2 |
| 12 | 5:3 | raster | cone | 未达标 | 4 | 1 |
| 12 | 5:3 | frontier | cone | 未达标 | 7 | 4 |
| 12 | 5:3 | information_gain | cone | 未达标 | 7 | 4 |
| 12 | 4:4 | random | cone | 未达标 | 6 | 2 |
| 12 | 4:4 | raster | cone | 未达标 | 5 | 2 |
| 12 | 4:4 | frontier | cone | 未达标 | 7 | 6 |
| 12 | 4:4 | information_gain | cone | 未达标 | 7 | 6 |
| 12 | 3:5 | random | cone | 未达标 | 6 | 3 |
| 12 | 3:5 | raster | cone | 未达标 | 5 | 3 |
| 12 | 3:5 | frontier | cone | 739 | 8 | 5 |
| 12 | 3:5 | information_gain | cone | 746 | 8 | 6 |
| 12 | 2:6 | random | cone | 未达标 | 7 | 3 |
| 12 | 2:6 | raster | cone | 未达标 | 5 | 3 |
| 12 | 2:6 | frontier | cone | 720 | 8 | 8 |
| 12 | 2:6 | information_gain | cone | 738 | 8 | 8 |
| 12 | 1:7 | random | cone | 未达标 | 7 | 4 |
| 12 | 1:7 | raster | cone | 未达标 | 5 | 2 |
| 12 | 1:7 | frontier | cone | 289 | 8 | 8 |
| 12 | 1:7 | information_gain | cone | 未达标 | 7 | 7 |
| 13 | 7:1 | random | cone | 未达标 | 3 | 0 |
| 13 | 7:1 | raster | cone | 未达标 | 1 | 0 |
| 13 | 7:1 | frontier | cone | 442 | 8 | 1 |
| 13 | 7:1 | information_gain | cone | 545 | 8 | 2 |
| 13 | 6:2 | random | cone | 未达标 | 4 | 1 |
| 13 | 6:2 | raster | cone | 未达标 | 3 | 1 |
| 13 | 6:2 | frontier | cone | 609 | 8 | 3 |
| 13 | 6:2 | information_gain | cone | 532 | 8 | 3 |
| 13 | 5:3 | random | cone | 未达标 | 5 | 2 |
| 13 | 5:3 | raster | cone | 未达标 | 4 | 2 |
| 13 | 5:3 | frontier | cone | 670 | 8 | 3 |
| 13 | 5:3 | information_gain | cone | 547 | 8 | 4 |
| 13 | 4:4 | random | cone | 未达标 | 5 | 4 |
| 13 | 4:4 | raster | cone | 未达标 | 4 | 3 |
| 13 | 4:4 | frontier | cone | 501 | 8 | 3 |
| 13 | 4:4 | information_gain | cone | 448 | 8 | 3 |
| 13 | 3:5 | random | cone | 未达标 | 6 | 4 |
| 13 | 3:5 | raster | cone | 未达标 | 4 | 3 |
| 13 | 3:5 | frontier | cone | 430 | 8 | 6 |
| 13 | 3:5 | information_gain | cone | 291 | 8 | 7 |
| 13 | 2:6 | random | cone | 未达标 | 6 | 4 |
| 13 | 2:6 | raster | cone | 未达标 | 5 | 4 |
| 13 | 2:6 | frontier | cone | 389 | 8 | 6 |
| 13 | 2:6 | information_gain | cone | 299 | 8 | 7 |
| 13 | 1:7 | random | cone | 未达标 | 7 | 5 |
| 13 | 1:7 | raster | cone | 未达标 | 5 | 5 |
| 13 | 1:7 | frontier | cone | 265 | 8 | 8 |
| 13 | 1:7 | information_gain | cone | 280 | 8 | 8 |
| 14 | 7:1 | random | cone | 未达标 | 2 | 1 |
| 14 | 7:1 | raster | cone | 未达标 | 2 | 1 |
| 14 | 7:1 | frontier | cone | 未达标 | 7 | 5 |
| 14 | 7:1 | information_gain | cone | 未达标 | 7 | 3 |
| 14 | 6:2 | random | cone | 未达标 | 3 | 2 |
| 14 | 6:2 | raster | cone | 未达标 | 3 | 1 |
| 14 | 6:2 | frontier | cone | 未达标 | 7 | 5 |
| 14 | 6:2 | information_gain | cone | 未达标 | 7 | 5 |
| 14 | 5:3 | random | cone | 未达标 | 4 | 3 |
| 14 | 5:3 | raster | cone | 未达标 | 4 | 2 |
| 14 | 5:3 | frontier | cone | 未达标 | 7 | 5 |
| 14 | 5:3 | information_gain | cone | 未达标 | 7 | 2 |
| 14 | 4:4 | random | cone | 未达标 | 5 | 3 |
| 14 | 4:4 | raster | cone | 未达标 | 5 | 3 |
| 14 | 4:4 | frontier | cone | 441 | 8 | 6 |
| 14 | 4:4 | information_gain | cone | 429 | 8 | 5 |
| 14 | 3:5 | random | cone | 未达标 | 5 | 3 |
| 14 | 3:5 | raster | cone | 未达标 | 4 | 2 |
| 14 | 3:5 | frontier | cone | 424 | 8 | 6 |
| 14 | 3:5 | information_gain | cone | 429 | 8 | 4 |
| 14 | 2:6 | random | cone | 未达标 | 6 | 5 |
| 14 | 2:6 | raster | cone | 未达标 | 5 | 3 |
| 14 | 2:6 | frontier | cone | 264 | 8 | 7 |
| 14 | 2:6 | information_gain | cone | 291 | 8 | 6 |
| 14 | 1:7 | random | cone | 未达标 | 6 | 5 |
| 14 | 1:7 | raster | cone | 未达标 | 7 | 4 |
| 14 | 1:7 | frontier | cone | 247 | 8 | 8 |
| 14 | 1:7 | information_gain | cone | 269 | 8 | 5 |
| 15 | 7:1 | random | cone | 未达标 | 2 | 0 |
| 15 | 7:1 | raster | cone | 未达标 | 3 | 1 |
| 15 | 7:1 | frontier | cone | 未达标 | 5 | 0 |
| 15 | 7:1 | information_gain | cone | 503 | 8 | 2 |
| 15 | 6:2 | random | cone | 未达标 | 3 | 0 |
| 15 | 6:2 | raster | cone | 未达标 | 3 | 0 |
| 15 | 6:2 | frontier | cone | 386 | 8 | 5 |
| 15 | 6:2 | information_gain | cone | 416 | 8 | 4 |
| 15 | 5:3 | random | cone | 未达标 | 4 | 3 |
| 15 | 5:3 | raster | cone | 未达标 | 4 | 1 |
| 15 | 5:3 | frontier | cone | 362 | 8 | 6 |
| 15 | 5:3 | information_gain | cone | 402 | 8 | 7 |
| 15 | 4:4 | random | cone | 未达标 | 4 | 3 |
| 15 | 4:4 | raster | cone | 未达标 | 4 | 2 |
| 15 | 4:4 | frontier | cone | 未达标 | 7 | 5 |
| 15 | 4:4 | information_gain | cone | 433 | 8 | 6 |
| 15 | 3:5 | random | cone | 未达标 | 5 | 4 |
| 15 | 3:5 | raster | cone | 未达标 | 5 | 2 |
| 15 | 3:5 | frontier | cone | 未达标 | 7 | 5 |
| 15 | 3:5 | information_gain | cone | 未达标 | 7 | 6 |
| 15 | 2:6 | random | cone | 未达标 | 5 | 4 |
| 15 | 2:6 | raster | cone | 未达标 | 6 | 3 |
| 15 | 2:6 | frontier | cone | 262 | 8 | 8 |
| 15 | 2:6 | information_gain | cone | 334 | 8 | 8 |
| 15 | 1:7 | random | cone | 未达标 | 5 | 4 |
| 15 | 1:7 | raster | cone | 未达标 | 6 | 3 |
| 15 | 1:7 | frontier | cone | 198 | 8 | 8 |
| 15 | 1:7 | information_gain | cone | 210 | 8 | 8 |
| 16 | 7:1 | random | cone | 未达标 | 1 | 1 |
| 16 | 7:1 | raster | cone | 未达标 | 3 | 1 |
| 16 | 7:1 | frontier | cone | 772 | 8 | 5 |
| 16 | 7:1 | information_gain | cone | 未达标 | 5 | 1 |
| 16 | 6:2 | random | cone | 未达标 | 3 | 3 |
| 16 | 6:2 | raster | cone | 未达标 | 2 | 1 |
| 16 | 6:2 | frontier | cone | 438 | 8 | 8 |
| 16 | 6:2 | information_gain | cone | 629 | 8 | 6 |
| 16 | 5:3 | random | cone | 未达标 | 3 | 2 |
| 16 | 5:3 | raster | cone | 未达标 | 2 | 2 |
| 16 | 5:3 | frontier | cone | 734 | 8 | 7 |
| 16 | 5:3 | information_gain | cone | 739 | 8 | 5 |
| 16 | 4:4 | random | cone | 未达标 | 4 | 3 |
| 16 | 4:4 | raster | cone | 未达标 | 4 | 3 |
| 16 | 4:4 | frontier | cone | 737 | 8 | 8 |
| 16 | 4:4 | information_gain | cone | 773 | 8 | 7 |
| 16 | 3:5 | random | cone | 未达标 | 5 | 5 |
| 16 | 3:5 | raster | cone | 未达标 | 4 | 2 |
| 16 | 3:5 | frontier | cone | 688 | 8 | 8 |
| 16 | 3:5 | information_gain | cone | 380 | 8 | 8 |
| 16 | 2:6 | random | cone | 未达标 | 6 | 5 |
| 16 | 2:6 | raster | cone | 未达标 | 4 | 2 |
| 16 | 2:6 | frontier | cone | 611 | 8 | 8 |
| 16 | 2:6 | information_gain | cone | 383 | 8 | 8 |
| 16 | 1:7 | random | cone | 未达标 | 7 | 6 |
| 16 | 1:7 | raster | cone | 未达标 | 5 | 3 |
| 16 | 1:7 | frontier | cone | 348 | 8 | 8 |
| 16 | 1:7 | information_gain | cone | 448 | 8 | 8 |
| 17 | 7:1 | random | cone | 未达标 | 1 | 0 |
| 17 | 7:1 | raster | cone | 未达标 | 1 | 0 |
| 17 | 7:1 | frontier | cone | 422 | 8 | 2 |
| 17 | 7:1 | information_gain | cone | 556 | 8 | 4 |
| 17 | 6:2 | random | cone | 未达标 | 1 | 0 |
| 17 | 6:2 | raster | cone | 未达标 | 0 | 0 |
| 17 | 6:2 | frontier | cone | 406 | 8 | 3 |
| 17 | 6:2 | information_gain | cone | 647 | 8 | 4 |
| 17 | 5:3 | random | cone | 未达标 | 2 | 0 |
| 17 | 5:3 | raster | cone | 未达标 | 2 | 0 |
| 17 | 5:3 | frontier | cone | 366 | 8 | 4 |
| 17 | 5:3 | information_gain | cone | 552 | 8 | 6 |
| 17 | 4:4 | random | cone | 未达标 | 3 | 2 |
| 17 | 4:4 | raster | cone | 未达标 | 3 | 0 |
| 17 | 4:4 | frontier | cone | 763 | 8 | 8 |
| 17 | 4:4 | information_gain | cone | 429 | 8 | 8 |
| 17 | 3:5 | random | cone | 未达标 | 4 | 1 |
| 17 | 3:5 | raster | cone | 未达标 | 2 | 0 |
| 17 | 3:5 | frontier | cone | 696 | 8 | 8 |
| 17 | 3:5 | information_gain | cone | 443 | 8 | 8 |
| 17 | 2:6 | random | cone | 未达标 | 5 | 2 |
| 17 | 2:6 | raster | cone | 未达标 | 3 | 1 |
| 17 | 2:6 | frontier | cone | 278 | 8 | 8 |
| 17 | 2:6 | information_gain | cone | 369 | 8 | 8 |
| 17 | 1:7 | random | cone | 未达标 | 6 | 4 |
| 17 | 1:7 | raster | cone | 未达标 | 4 | 2 |
| 17 | 1:7 | frontier | cone | 340 | 8 | 8 |
| 17 | 1:7 | information_gain | cone | 374 | 8 | 8 |
| 18 | 7:1 | random | cone | 未达标 | 1 | 1 |
| 18 | 7:1 | raster | cone | 未达标 | 1 | 1 |
| 18 | 7:1 | frontier | cone | 未达标 | 7 | 2 |
| 18 | 7:1 | information_gain | cone | 未达标 | 7 | 2 |
| 18 | 6:2 | random | cone | 未达标 | 3 | 1 |
| 18 | 6:2 | raster | cone | 未达标 | 2 | 0 |
| 18 | 6:2 | frontier | cone | 未达标 | 7 | 2 |
| 18 | 6:2 | information_gain | cone | 775 | 8 | 3 |
| 18 | 5:3 | random | cone | 未达标 | 3 | 2 |
| 18 | 5:3 | raster | cone | 未达标 | 3 | 1 |
| 18 | 5:3 | frontier | cone | 未达标 | 7 | 4 |
| 18 | 5:3 | information_gain | cone | 785 | 8 | 3 |
| 18 | 4:4 | random | cone | 未达标 | 3 | 2 |
| 18 | 4:4 | raster | cone | 未达标 | 3 | 1 |
| 18 | 4:4 | frontier | cone | 702 | 8 | 5 |
| 18 | 4:4 | information_gain | cone | 632 | 8 | 5 |
| 18 | 3:5 | random | cone | 未达标 | 4 | 3 |
| 18 | 3:5 | raster | cone | 未达标 | 4 | 2 |
| 18 | 3:5 | frontier | cone | 522 | 8 | 6 |
| 18 | 3:5 | information_gain | cone | 584 | 8 | 6 |
| 18 | 2:6 | random | cone | 未达标 | 5 | 4 |
| 18 | 2:6 | raster | cone | 未达标 | 5 | 2 |
| 18 | 2:6 | frontier | cone | 650 | 8 | 5 |
| 18 | 2:6 | information_gain | cone | 536 | 8 | 6 |
| 18 | 1:7 | random | cone | 未达标 | 6 | 4 |
| 18 | 1:7 | raster | cone | 未达标 | 6 | 4 |
| 18 | 1:7 | frontier | cone | 413 | 8 | 6 |
| 18 | 1:7 | information_gain | cone | 391 | 8 | 7 |
| 19 | 7:1 | random | cone | 未达标 | 2 | 0 |
| 19 | 7:1 | raster | cone | 未达标 | 2 | 1 |
| 19 | 7:1 | frontier | cone | 745 | 8 | 3 |
| 19 | 7:1 | information_gain | cone | 501 | 8 | 5 |
| 19 | 6:2 | random | cone | 未达标 | 2 | 1 |
| 19 | 6:2 | raster | cone | 未达标 | 2 | 1 |
| 19 | 6:2 | frontier | cone | 745 | 8 | 6 |
| 19 | 6:2 | information_gain | cone | 490 | 8 | 6 |
| 19 | 5:3 | random | cone | 未达标 | 4 | 1 |
| 19 | 5:3 | raster | cone | 未达标 | 2 | 1 |
| 19 | 5:3 | frontier | cone | 673 | 8 | 7 |
| 19 | 5:3 | information_gain | cone | 351 | 8 | 7 |
| 19 | 4:4 | random | cone | 未达标 | 4 | 2 |
| 19 | 4:4 | raster | cone | 未达标 | 3 | 2 |
| 19 | 4:4 | frontier | cone | 638 | 8 | 7 |
| 19 | 4:4 | information_gain | cone | 351 | 8 | 7 |
| 19 | 3:5 | random | cone | 未达标 | 5 | 3 |
| 19 | 3:5 | raster | cone | 未达标 | 4 | 3 |
| 19 | 3:5 | frontier | cone | 611 | 8 | 7 |
| 19 | 3:5 | information_gain | cone | 354 | 8 | 7 |
| 19 | 2:6 | random | cone | 未达标 | 6 | 4 |
| 19 | 2:6 | raster | cone | 未达标 | 5 | 4 |
| 19 | 2:6 | frontier | cone | 589 | 8 | 7 |
| 19 | 2:6 | information_gain | cone | 567 | 8 | 7 |
| 19 | 1:7 | random | cone | 未达标 | 7 | 3 |
| 19 | 1:7 | raster | cone | 未达标 | 5 | 4 |
| 19 | 1:7 | frontier | cone | 155 | 8 | 8 |
| 19 | 1:7 | information_gain | cone | 163 | 8 | 8 |

## 8. 无穿透核对、失败与计算代价

全批最大浮点穿透深度3.093e-14 mm，最大全特征共同边界残差7.775e-07 mm；每步点数最大3，总特征点77575；背景阻挡而无特征点的动作数147578。

每次运行还独立比较凸分解实体与原CSG逻辑的503个空间归属点，全批共140840次材料归属核对；重复角色配置不当作独立随机布局。裁剪产生的近重复顶点按1e-7 mm键去重但保留原坐标；非退化几何的Qhull失败会明确报错，不再静默丢弃有体积的凸片。

| 方法 | 失败对象实例 | 不足5接触点 | 有接触但中心/模板失败 | 中心达标但姿态失败 |
| --- | --- | --- | --- | --- |
| random | 265 | 43 | 204 | 18 |
| raster | 313 | 69 | 221 | 23 |
| frontier | 17 | 10 | 3 | 4 |
| information_gain | 14 | 7 | 5 | 2 |

本批每种方法共评价560个对象实例。random和raster分别有265、313个末步失败，其中虽有至少5个接触、仍在中心或模板匹配上失败的实例分别为204、221个；这说明单纯全域采样即使得到若干接触，也常缺少同一对象的多方向约束。frontier和IG分别剩17、14个失败实例，其中不足5点的有10、7个，仍需改善未发现对象的覆盖和已知局部的补采样。其余失败包括中心/模板与姿态问题，不能以低内部风险替代真值定位判定。

本批失败诊断以末步未达标对象为单位：不足5个去重接触点通常意味着覆盖或采样不足；接触较多但中心/模板错误还可能涉及形状相似、局部优化、错误关联与不充分的观测方向；中心达标但姿态失败则需检查方向可观测性和拟合精度。该划分描述现象，不单凭接触数量断言唯一原因。有限点数不保证约束独立，孔口近椭圆、单个顶盖和仅一个组合基元上的接触都可能留下歧义。

仅使用现有8种探针时，部分孔底或隐藏侧壁可能不可达；对证据不足的估计继续保留未确认状态，不能因低表面残差直接宣布定位成功。MAP正确率、接受判据、内部风险与空闲空间一致性需要结合阅读。真实对象标签只用于上述离线诊断，不参与聚类、动作或匹配。

| 策略 | 特征点/动作 | 零特征接触动作比例 | 板面阻挡且无特征点比例 | 末步平均保留点数 |
| --- | --- | --- | --- | --- |
| random | 0.177 | 82.5% | 82.5% | 126.3 |
| raster | 0.133 | 87.0% | 87.0% | 90.7 |
| frontier | 0.538 | 47.1% | 47.1% | 327.9 |
| information_gain | 0.538 | 46.9% | 46.9% | 311.5 |

两种主动策略的平均特征点产出均约0.538点/动作，明显高于随机的0.177和栅格的0.133；板面阻挡而无对象特征的动作比例也从82.5%/87.0%降至约47%。因此本批主动策略优势首先体现在更集中地获得有效对象接触。IG与frontier的接触产出接近，剩余性能差异更可能与接触位置、姿态方向和目标调度有关；当前统计没有单独进行消融，不能将差异唯一归因于互信息项。

| IG对照 | 配对条件 | 独立种子 | 正确对象数差 | 截断步数差 | 风险AUC差 | 成功数差 | 种子符号翻转p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | 70 | 10 | +3.586 | -273.657 | -0.2071 | 59 | 0.0020 |
| raster | 70 | 10 | +4.271 | -273.757 | -0.2530 | 60 | 0.0020 |
| frontier | 70 | 10 | +0.043 | -25.371 | +0.0056 | 3 | 0.7812 |

配对检验以布局种子均值为单位；预算内失败按B+1计入截断均值。

表中差值为IG减对照，符号翻转检验只针对末步正确对象数的种子均值差：相对random和raster均p=0.0020，相对frontier为p=0.7812。后者没有提供IG末步正确对象数稳定领先的证据；该p值不能移用于首次定位步数、成功率或风险AUC，也没有进行多指标、多重比较校正。本批支持两种主动方法优于均匀或栅格探索的定位表现，但IG相对frontier的优势有限且依赖条件。后续改进应重点检查候选地图遗漏、预计接触与实际碰撞的偏差、以及孔多时的补采样分配，不能以单一风险曲线或少数成功回放宣称问题已全部解决。

![实测计算代价](results/runtime_and_memory.png)

![表示查询基准](results/representation_benchmark.png)

| 表示 | 查询ms | 构建ms | 载荷KiB | 相对隐式场MAE |
| --- | --- | --- | --- | --- |
| Halfspace CSG | 1.688 | 0.000 | 11.25 | 0.00000 |
| Surface cloud + KD | 6.028 | 0.691 | 100.36 | 0.29886 |
| 64 cubed SDF | 0.251 | 495.571 | 1024.00 | 0.00490 |

表示基准对同一多面体组合模板执行3500次查询。CSG载荷包括保存的全部模板数组，点云不含KD索引，体素只计64³个float32值；CSG构建0表示复用已有模板。MAE以半空间隐式场绝对值为参照，该场不是处处精确欧氏距离。时间是本机基准，不能视为跨机器结论。

当前场景和动作空间仍有明确限制：仅模拟固定姿态直线接近和接触停止，没有摩擦、变形或动力学控制；背景平板阻挡被保留。探索策略没有完整路径规划，也未保证每种孔形均能用当前工具和直线动作获取足够信息。多面体接触是离散实体上的严格几何接触，不等于对理想曲面无限精度运算。

## 9. 运行、存储与复核

```powershell
python simulate_assembly_3d.py --self-test
python -B simulate_assembly_3d.py --seeds 10 --seed-start 10 --budget 800 --workers 12 --solid-counts 1 2 3 4 5 6 7 --start-tools 1 --methods random raster frontier information_gain
```

默认10种子、800步、7档比例、2种初始工具和四策略，共560次运行；可用--methods仅选所需方法。--single-seed要求--seeds 1且预算不少于160步，用于用户指定布局的完整实验；多种子正式模式要求至少10种子和160步，--smoke-test仅供流程检查。当前文档只代表第6节实际批次；单种子不冒充多种子统计，图表不与旧版本混合。

results只保存PNG/GIF，Markdown位于结果目录外；完整逐步点云、候选地图、CSV/JSON、检查点和详细过程文件不落盘。所有过程记录在内存使用并随进程释放；python -B可避免生成Python字节码缓存。保留的GIF为抽帧展示，全部动作仍参加指标统计。

本批保存图表146个（PNG 114张、GIF 32个），合计约116.51 MiB。

自检覆盖连续碰撞时间、终点越过障碍仍不能穿透、严格共面边界、错开障碍的无接触情况、母头内腔为空而环形实体存在、背景过滤、对称姿态评价和最大3点限制。运行中每次接触均检查首次碰撞时间、停止后实体重叠量以及特征边界残差。报告不承诺所有场景均能达到完整定位，须依据表格如实判断。
