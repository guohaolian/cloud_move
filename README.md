# cloudmove demo

用 `data/CMSK/*.nc` 里的 AHI CloudMask 数据做一个组会展示小 demo：

1. 每帧卫星云掩膜里，取站点周围小窗，计算云像元比例（cloud fraction）时间序列。
2. 用相邻两帧二值云图估计光流（Farneback），把最新一帧按光流外推 1–3 步（10/20/30 min），得到站点未来云比例预报。

站点：`LAT_SITE = -23.762361`, `LON_SITE = 133.875389`

## Quick start

```powershell
cd E:\pythoncode\cloudmove
python -m pip install -r requirements.txt
python demo.py
```

输出在 `outputs/`：

- `cloud_fraction_timeseries.csv`
- `cloud_fraction_timeseries.png`
- `optical_flow_example.png`

## Notes

- `CloudMaskBinary` 里有大量 NaN（视场外等），计算 cloud fraction 时会自动忽略 NaN。
- 光流外推是一个轻量 demo（假设速度场在 10–30 min 内不变），适合展示思路；要更稳健可以做：只对云边界算光流、对 flow 做中值滤波、或用多尺度/正则化方法（TV-L1）。

## Pixel size (1 px 对应实际距离)

这个产品的像素并不是严格等距投影格点，所以 **1px 对应距离会随位置变化**。最稳妥的估算方式是：用文件里的 `Latitude/Longitude` 网格，在站点附近取相邻像元，用球面距离（haversine）算 km/px。

我在这批样例数据（站点附近）上算到的结果是：

- 东西向 `dx ≈ 2.05 km/px`
- 南北向 `dy ≈ 2.32 km/px`
- 单像元面积约 `~4.75 km²/px`

可复现脚本：

```powershell
python pixel_size.py
```

## Animated GIF (更直观的动图展示)

为了组会展示更直观，可以生成一个动图：每个时刻显示站点窗口观测云图、由相邻两帧估计的光流箭头、以及外推 10/20/30min 的预测云图。

```powershell
python gif_demo.py
```

输出：`outputs/cloud_nowcast.gif`
