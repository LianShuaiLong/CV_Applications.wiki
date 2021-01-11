# 影像去背（英语：Image Matting）
是指借由计算前景的颜色和透明度，将前景从影像中撷取出来的技术，影像中的每个像素会有代表其**前景透明度**的值，称作阿法值（英语：Alpha），一张影像中所有阿法值的集合称作阿法遮罩（英语：Alpha Matte），阿法值为1代表该像素属于前景，0则代表该像素属于背景。阿法值也可能介于0,1之间，表示对应到的影像像素为半透明，例如烟雾、动态模糊。
# Trimap
一张影像的“Trimap”，是指将影像中的每个像素划分为三种区域：前景（英语： Foreground）、背景（英语：Background）和待确认（英语：Unknown）。算法会将标定好的前景和背景当成已知，再借由颜色等资讯将待确认区域中的像素标为前景或背景

Alpha matting的数学模型：$I=\alpha F+(1-\alpha)B$

其中$F$代表前景,$B$代表背景,在大多数自然图像中，大多数像素点都属于**绝对前景**或者**绝对背景**，如何将其它**混合点的α值**(也就是Unknown区域)准确的估计出来是alpha matting的关键

现有算法有一类会将Trimap和原图同时作为输入(Trimap-based);另外有一类则不用Trimap，是一种Trimap-free的算法，Modnet属于后者。

# Modnet

**base idea: trimap-free = trimap prediction + trimap-based matting**

**Modnet: trimap-free = semantic estimation +  detail prediction +  semantic-detail fusion**

其中semantic estimation主要作用是预测人像的整体轮廓，一个粗略的前景mask就足够了，可以用一个低分辨率的监督信号

detail prediction用来区分前景与背景的过度区域，判断该区域的点究竟属于前景人像还是背景区域，这部分用来预测边缘细节，所以需要高分辨率的监督信号

Modnet网络结构图:

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/matting/wiki/Modnet.png)

网络包括:**(1).low-resolution branch S;(2).High-Resolution Branch D;(3).Fusion Branch F**

S里面使用了channel-wise attention的SE-Block,``we notice that some channels have more accurate semantics than others,Besides, the indices of these channels vary in different images``，S branch的监督信号：**thumbnail of the ground truth matte αg**，通过将gt的matte进行downsample+Gauss blur(可以去掉一些语义分割用不到的细节信息)，损失函数采用L2范数，因为人像mask应该是smooth的

D的输入由三部分组成：1.原始图像I 2.S的中间特征 3.S的输出(人像语义分割图)，D整体是一个Encoder-Decoder结构，S的输出作为Decoder输入的一部分。D的监督信号是

[参考文献1](https://zh.wikipedia.org/wiki/%E5%BD%B1%E5%83%8F%E5%8E%BB%E8%83%8C)