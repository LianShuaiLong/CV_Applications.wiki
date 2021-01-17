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

(1).S里面使用了channel-wise attention的SE-Block,``we notice that some channels have more accurate semantics than others,Besides, the indices of these channels vary in different images``，S branch的监督信号：**thumbnail of the ground truth matte αg**，通过将gt的matte进行downsample+Gauss blur(可以去掉一些语义分割用不到的细节信息)，损失函数采用L2范数，因为人像mask应该是smooth的

(2).D的输入由三部分组成：1.原始图像I 2.S的中间特征 3.S的输出(人像语义分割图)，D整体是一个Encoder-Decoder结构，S的输出作为Decoder输入的一部分。D的监督信号是：

$\iota_d=m_d||d_p-\alpha_g||_1$

其中$m_d$是对$\alpha_g$(gt)进行$dilate(\alpha_g)-erode(\alpha_g)$操作得到的**人像到背景的过度区域**,当$m_d=1$时，代表的是该像素点处于过度区域，否则$m_d=0$,可以看出来$m_d=1$所代表的区域就是Trimap里面的unknown区域。``Although dp may contain inaccurate values for the pixels with md = 0,it has high precision for the pixels with md = 1.``是说虽然对于$m_d=0$的区域D branch预测的可能不准确，但是对于$m_d=1$的区域D branch预测的精度会很高，因为对于确定区域(Trimap中的前景和背景区域),$m_d$的取值为0，而对于Unknown区域，$m_d$的取值为1，所以$m_d$在这里起到了一个attention的作用

注：

``腐蚀：腐蚀会把物体的边界腐蚀掉，卷积核沿着图像滑动，如果卷积核对应的原图的所有像素值为1，那么中心元素就保持原来的值，否则变为零。主要应用在去除白噪声，也可以断开连在一起的物体。``

``膨胀：卷积核所对应的原图像的像素值只要有一个是1，中心像素值就是1.一般在除噪声，先腐蚀再膨胀，因为腐蚀在去除白噪声的时候也会使图像缩小，所以我们之后要进行膨胀。当然也可以用来将两者物体分开``

``膨胀后的结果减去腐蚀后的结果常用来做边缘检测。``

**推测的设计原理：S branch是用来做sementic estimation的，需要用到高层语义信息，所以S branch的Encoder结构较深; D branch是用来进行detail prediction的，需要用到浅层特征，如果能够再有额外的信息输入，那么D branch完全可以利用一个较浅/窄的带有skip-connection的Encoder-Decoder结构，较浅的网络结构可以在保证网络非线性的前提下尽可能保留有效信息用于detail prediction**

(3).F的输入由两部分组成:$Upsample(S(I))$和$D(I,S(I))$,监督信号为:$L_\alpha=||\alpha_p−\alpha_g||_1+L_c$ ,$L_c$用来度量$\alpha_p$+原图(包括gt前景，gt背景)抠出来的图像与$\alpha_g$+原图(包括gt前景，gt背景)抠出来的图像之间的差异，需要注意的是$L_c$与$||\alpha_p-\alpha_g||_1$并不等价，可视化分析如下：
| $\alpha_g$ |  |  |  |  |
| :------| ------: | :------: | ------: | :------: |
| 0 | 0 | 0 | 0 | 0 |
| 0 | 0 | 1 | 0 | 0 |
| 0 | 1 | 1 | 1 | 0 |
| 0 | 1 | 1 | 1 | 0 |
| 0 | 0 | 1 | 0 | 0 |

| $\alpha_p$ |  |  |  |  |
| :------| ------: | :------: | ------: | :------: |
| 0 | 0 | 0 | 0 | 0 |
| 0.1 | 0.2 | 1 | 0 | 0 |
| 0 | 1 | 1 | 1 | 0 |
| 0 | 1 | 1 | 1 | 0 |
| 0 | 0 | 1 | 0 | 0 |

那么对于上面的$\alpha_p$和$\alpha_g$来说，$||\alpha_p−\alpha_g||_1=(0.1-0)+(0.2-0)=0.3$,现在考虑输入图像的一个通道，假设该通道各像素点取值如下：

| $I_g$ |  |  |  |  |
| :------| ------: | :------: | ------: | :------: |
| 0 | 0 | 0 | 0 | 0 |
| 100 | 10 | 200 | 0 | 0 |
| 0 | 200 | 200 | 200 | 0 |
| 0 | 200 | 200 | 200 | 0 |
| 0 | 0 | 200 | 0 | 0 |

那么$L_c = 0.1 * 100 - 0 * 100 + 0.2 * 10 - 0 * 10 = 12 $,$L_c$相当于根据原图各位置像素取值对$\alpha_p$各位置的取值进行reweight

训练网络所用loss:

$L=\lambda_s(L_s)+\lambda_d(L_d)+\lambda_\alpha(L_\alpha)$ ,$\lambda_s=1,\lambda_d=10,\lambda_\alpha=1$

* 关于D branch的loss的一些思考：D branch主要是为了得到人像到背景过度区域(unknown区域)的$\alpha$值,所以重点应该在unknown区域，对于确定的前景区域和确定的背景区域，可以使用在loss的贡献值为0将其屏蔽掉，具体来说，就是利用$m_d=0$将其屏蔽掉；那么此处你可能有些疑问，既然D branch的重点在unknown区域，为什么不直接用$m_d*\alpha_g$做监督信号？这里我自己的理解就是一句话，**"减轻D branch的任务压力"**,D 的任务是预测detail，我们很难保证任务前景部分/背景部分没有类似人物发丝的detail，如果我们利用后者做监督信号，那么D的任务就无形中包含了"区别detail是否在unknown区域"的任务，这个任务对于D branch是没有必要的，所以我们直接利用$m_d=0$reweight的方式将其屏蔽掉即可；退一步说，即使D branch的输出结果里面在确定前景和确定背景区域有很多detail，F branch也是可以在$\alpha_g$的监督信号下利用前景的detail信息同时去掉背景的detail信息的。

## SOC in MODNet

SOC是MODNet里面用于transfer learning的一种自监督策略

具体的思路是在将MODNet迁移到一个新的没有label的domain时：

1.F branch输出在unknown区域的取值应该与D branch的输出一致

2.F branch输出在确定前景与确定背景区域的取值应该与S branch的输出一致

具体做法：

对于F branch的输出$\alpha_p$,通过下面两个方面进行一致性约束：

首先记：$\tilde{s_p},\tilde{d_p},\tilde{\alpha_p}=M(\tilde{I})$

1.对于约束1,$\tilde{\tilde{m_d}}=dilate(\tilde{\alpha_p})-erode(\tilde{\alpha_p})$,$\tilde{m_d}*||\alpha_p-\tilde{d_p}||~0$

2.对于约束2，$||Gaussblur(downsample(\tilde{\alpha_p}))-\tilde{s_p}||_2$

但是对于约束2，会导致$\tilde{\alpha_p}$变得模糊(这个应该是作者实验得出的结论，单单通过约束2我觉得无法得出的这样的结论),进而在约束1的条件下使得D branch的输出$\tilde{d_p}$变得模糊，为了防止这种情况，在应用SOC前，先经$M$复制一份$M'$，并且固定好$M'$的参数，记$M'$中D branch的输出为$\tilde{d'_p}$，为了防止$\tilde{d_p}$变得模糊，利用$\tilde{d'_p}$对$\tilde{d_p}$加上约束$\tilde{m_d}*||\tilde{d'_p}-\tilde{d_p}||=0$

这样以来利用SOC进行迁移学习的整体loss为：$l_{cons}+l_{dd}=\frac{1}{2}||Gaussblur(downsample(\tilde{\alpha_p}))-\tilde{s_p}||_2+\tilde{m_d}||\alpha_p-\tilde{d_p}||_1+\tilde{m_d}||\tilde{d'_p}-\tilde{d_p}||_1$

关于SOC部分的思考：

1.对于1的一致性约束我感觉完全没问题，所以在在迁移学习过程中区分绝对前景和绝对背景的能力还是可以满足要求的

2.对于2的约束，$M'$的存在其实已经假定$M'$对我们所需要的细节信息可以完全提取出来(可能会有多余的细节)，这样才能在$M'$输出$\tilde{d'_p}$的监督下保证$\tilde{d_p}$可以对Unknown区域的预测是准确的，利用$\tilde{d'_p}$监督$\tilde{d_p}$,进一步利用$\tilde{d_p}$监督$\tilde{\alpha_p}$的Unknown区域

这部分具体的效果我觉得需要训练来决定.(自监督策略一定要从各种方面挖掘自身的有效信息，比如SOC中的$M'$)

## OFD策略

OFD策略是MODNet提出的针对video matting时可能会存在的'闪烁'现象，对于场景变化较慢的视频可以利用前后帧对应位置像素值的平均值作为'闪烁点'的新的像素取值，但是对于场景变化较快的视频，该策略可能会达到适得其反的作用。

[参考文献1-影像去背wiki百科](https://zh.wikipedia.org/wiki/%E5%BD%B1%E5%83%8F%E5%8E%BB%E8%83%8C)

[参考文献2-图像形态学操作:膨胀和腐蚀](https://www.cnblogs.com/wojianxin/p/12545642.html)