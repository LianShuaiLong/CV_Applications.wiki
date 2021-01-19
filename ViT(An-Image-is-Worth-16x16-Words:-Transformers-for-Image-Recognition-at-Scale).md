## 将transformer应用到CV中：

1. 将self-attention机制与现有的CNN架构相结合

2. 将self-attention机制替换CNN架构 

ViT: **尽可能地将NLP领域的transformer不作修改地搬到CV领域来**

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/ViT/wiki/ViT.jpg)

需要解决的问题：
* NLP处理的语言数据是序列化的，而图像数据是三维的(HxWxC)
  将图像数据进行序列化：首先将输入图像分成固定的patchs(比如分为9个patch)，然后将每个patch进行reshape为一个向量，得到flatten patch，具体：

  假设原图维度为HxWxC,将其用PxP的patch分为为N个patch，那么每个patch的维度就是PxPxC,然后进行reshape就可以得到$P^2C$维向量,将 N个patch reshape后的向量concat在一起就得到了一个 $N*P^2C$ 的二维矩阵，相当于NLP中输入transformer的词向量。

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/ViT/wiki/patch.jpg)

* 当patch的大小变化时候，输入到transformer的向量$P^2C$大小也会变化
  为了避免模型结构受到patch size的影响，作者对上述过程得到的flattened patches向量做了Linear Projection(线性投影)，将不同长度的flattened patch向量转化为固定长度的向量（记做D维向量）

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/ViT/wiki/linear_projection.jpg)

通过上述两个步骤就实现了：HxWxC->NxPxPxC->Nx$P^2C$->NxD,输入三维图像到序列数据之间的转换

* transformer模型本身是没有位置信息的，而CV中的patch是有位置信息的。
  用position embedding将位置信息加到模型中去，如下图所示编号有0-9的紫色框表示各个位置的position embedding，而紫色框旁边的粉色框则是经过linear projection之后的flattened patch向量。文中采用将position embedding（即图中紫色框）和patch embedding（即图中粉色框）相加的方式结合position信息

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/ViT/wiki/position-embedding.png)


## Reference

[1.知乎解读](https://zhuanlan.zhihu.com/p/266311690)

[2.muti-head self-attention⭐⭐⭐⭐](https://zhuanlan.zhihu.com/p/47282410)

[3.multi-head self-attention⭐⭐⭐⭐⭐](https://zhuanlan.zhihu.com/p/109983672)