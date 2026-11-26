# 手写数字线性分类器 · 训练台

Flask + NumPy 实现的手写数字（10 类）softmax 线性分类器训练页面，支持
docker compose 一键启动，带批次级原子检查点、崩溃续训和权重下载。

## 功能

- 网页选择**带标签的像素 CSV**（首列为 0–9 标签，其余列为 0–255 像素），
  填写随机种子和训练轮数后启动训练。
- 每个 epoch 打乱样本顺序，使用**动量 SGD**（mini-batch）更新权重。
- 页面实时显示**已保存的批次数**、当前轮次、轮内批次、数据指纹等。
- 每个批次更新后做一次**原子检查点**（临时文件 + fsync + rename）。
  进程即使在写盘途中退出，重启后仍从上一个完整检查点继续。
- 续训需重新选择 CSV：内容哈希不一致时**拒绝续训并保留原进度**；
  种子或轮数变化同样拒绝。
- **确定性保证**：同一 CSV、种子、轮数下，续训与不中断训练得到的最终权重
  逐项一致（float64，字节级相同）。
- 训练结束后可从网页下载 `weights.npz`（含 `weights`、`bias`、`seed`、
  `epochs`、`csv_hash`）。
- **批量推理**：上传无标签的像素 CSV，用当前**已完成训练**的模型逐行识别
  数字（像素沿用训练的 /255 归一化）。结果按原行序显示预测或错误，并给出
  本批实际发起推理的图片数；同一图片在批内与并发批次中只计算一次，成功结果
  最多缓存最近 256 个（像素数值与权重、偏置都相同才复用）。

## 批量推理

在训练页的「批量推理」卡片中选择**无标签像素 CSV**（每列都是 0–255 像素，
没有标签列），列数必须与训练特征数一致。

- 只有状态为「已完成」的模型可用于推理；训练中、暂停或无检查点时接口返回
  409。
- 归一化规则与训练一致：像素校验在 0–255 后除以 255。
- 页面按上传时的行序逐行显示预测数字或错误信息，并显示本批**实际发起
  推理的图片数**（`inference_count`）。
- **去重**：缓存未命中时，同一模型下像素相同的图片只计算一次——同一批里的
  重复行、以及多个同时处理的批次里的同一图片都会共享同一次计算。各批次
  先算自己独有的图片，再等待与别的批次共享的图片。
- **缓存**：成功结果放入容量 256 的 LRU 缓存，键由**像素数值**与**模型
  权重 + 偏置**共同决定；任一不同即视为未命中。失败不进缓存。
- **共享失败**：某张图片的计算失败时，所有等待它的行（包括其它批次里的行）
  都显示该错误；该图片不会留在共享表中，下次上传会重新计算。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:5000
```

检查点与上传文件保存在命名卷 `trainer_data`（容器内 `/data`）中，
容器重启后进度保留。停止并清空进度：

```bash
docker compose down            # 停止，保留数据卷
docker compose down -v         # 停止并删除数据卷（清空所有进度）
```

## 本地运行（无 Docker）

```bash
pip install -r requirements.txt
TRAINER_DATA_DIR=./data python3 app/web.py
# http://localhost:5000
```

生成一份可用于试验的合成 CSV：

```bash
# 带标签的训练 CSV（首列为标签）
python3 scripts/make_sample_csv.py samples/mnist_tiny.csv --n 200 --seed 1

# 无标签的推理 CSV（全部为像素列；--duplicate 3 额外重复第一行 3 次）
python3 scripts/make_sample_csv.py /tmp/infer.csv --n 20 --pixels 64 \
    --no-labels --duplicate 3
```

## CSV 格式

- **训练 CSV**：纯数字、逗号分隔，无表头；每行一个样本。
  - 第 1 列：整数标签，范围 0–9。
  - 其余列：像素值，范围 0–255，所有行列数一致。
  - 内部会将像素归一化到 `[0,1]`（除以 255）。
- **推理 CSV**：纯数字、逗号分隔，无表头；**没有标签列**，每一列都是
  0–255 的像素，列数必须与训练特征数一致；同样除以 255 归一化。

## 模型与训练

| 项目 | 取值 |
| --- | --- |
| 模型 | softmax 线性分类器（权重 + 偏置，偏置为增广矩阵最后一行） |
| 损失 | 平均 softmax 交叉熵 |
| 优化器 | 动量 SGD，`lr=0.1`，`momentum=0.9` |
| 批大小 | 32 |
| 精度 | 全程 float64 |
| 随机源 | 单个 `numpy.random.default_rng(seed)`（PCG64） |

权重初始化与每个 epoch 的 shuffle 都从同一个 RNG 流取数，因此整个训练
过程是 `(CSV, seed, epochs)` 的纯函数。

## 崩溃恢复与确定性是如何保证的

检查点 `checkpoint.npz` 在**每个批次**更新后原子写入，包含：

- 当前权重、动量缓冲；
- RNG bit-generator 的完整状态；
- **当前 epoch 的样本打乱顺序 `current_perm`**；
- 已完成 epoch 数、当前 epoch 已完成批次数、累计已保存批次数；
- CSV 内容指纹、种子、轮数、样本/特征维度、完成标志。

关键点：

1. **原子写**：先写同目录临时文件并 `fsync`，再 `os.replace` 原子改名并
   fsync 目录。写到一半进程死亡只会留下临时文件，上一个完整检查点不受影响。
2. **不重放、不多抽随机数**：epoch 内恢复时直接复用检查点里的
   `current_perm`，跳过已完成批次，不重新调用 `permutation`，因此 RNG 流
   与不中断运行完全对齐，后续所有 epoch 的 shuffle 也保持一致。
3. **epoch 边界**：完成一个 epoch 后先清空 `current_perm` 再落盘，恢复时
   才抽取下一个 epoch 的顺序。
4. **CSV 指纹**：对解析后的规范数组（标签 + 归一化像素）取 SHA-256，
   换行符差异不影响指纹，任何数值/样本/列变化都会改变指纹并拒绝续训。

测试通过子进程真实调用 `os._exit()` 模拟硬崩溃（含写盘途中崩溃），
比对续训与不中断两条路径的最终权重，断言 `ndarray` 逐项相等且字节相同。

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 训练页面 |
| GET | `/health` | 健康检查 |
| GET | `/api/info` | 模型是否可用于推理、特征数、缓存规模 |
| POST | `/api/train` | multipart 上传 `csv`、`seed`、`epochs`，启动或续训 |
| GET | `/api/status` | 查询状态（含 `total_batches_saved` 等） |
| POST | `/api/infer` | multipart 上传无标签 `csv`（亦接受 `file`），返回逐行预测/错误 |
| POST | `/api/predict` | `/api/infer` 的别名 |
| POST | `/api/reset` | 清空检查点与进度 |
| GET | `/api/weights` | 训练完成后下载 `weights.npz`（未完成返回 409） |

`/api/infer` 响应要点：

```json
{
  "ok": true,
  "inference_count": 3,
  "n_rows": 5,
  "unique_images": 4,
  "cache_hits": 1,
  "shared_images": 0,
  "predictions": [3, 7, 3, null, 1],
  "errors": [null, null, null, "boom", null],
  "rows": [
    {"row": 1, "index": 0, "prediction": 3, "error": null},
    {"row": 4, "index": 3, "prediction": null, "error": "boom"}
  ]
}
```

`inference_count` 是本批**实际发起推理**的图片数（不含缓存命中与等待其它
批次共享结果的图片）；`rows` 与上传行一一对应，顺序不变。

## 测试

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -q
```

测试覆盖：

- 续训 vs 不中断权重逐项一致（含多次崩溃、写盘途中崩溃、epoch 边界）；
- CSV 内容/种子/轮数变化的拒绝与进度保留；
- CSV 校验、指纹稳定性；
- 完整 HTTP 生命周期、权重下载、错误处理；
- 批量推理：无标签 CSV 校验与 /255 归一化、行序保持、批内去重、跨批次
  并发去重（先算独有图片再等共享图片）、缓存键含权重与偏置、LRU 256 容量、
  失败按行报错且下次重算、共享失败传播。

## 目录结构

```
app/
  trainer.py            # 训练核心：数据加载、动量 SGD、原子检查点、恢复
  inference.py          # 批量推理：归一化、LRU 缓存、并发去重引擎
  web.py                # Flask 路由
  templates/index.html  # 训练 + 批量推理页面
scripts/make_sample_csv.py
tests/                  # pytest 测试 + 崩溃子进程 helper
Dockerfile
docker-compose.yml
requirements.txt
```
