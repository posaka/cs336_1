对于一个 shape 为 (6, 7, 8) 的 Tensor：
数值	中文名称	英文名称
3	阶数 / 维数	Rank / Number of dimensions (ndim)
6	第一个维度的大小 / 长度	Size of the first dimension
7	第二个维度的大小 / 长度	Size of the second dimension
8	第三个维度的大小 / 长度	Size of the third dimension

需要区分的概念
- Rank（阶数）：Tensor 有几个轴（axes）。这里是 3。
- Dimension / Axis（维度 / 轴）：Tensor 的某个方向，例如 axis 0、axis 1、axis 2。
- Dimension size（维度大小）：某个轴上有多少个元素，例如 axis 0 的 size 是 6。
- Shape（形状）：所有维度大小组成的元组，即 (6, 7, 8)。