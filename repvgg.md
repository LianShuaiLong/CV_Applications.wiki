## Repvgg结构设计范式遵循'VGG式'：

1. 没有任何分支结构,即通常所说的plain或feed-forward架构

2. 仅使用3x3卷积

3. 仅使用ReLU作为激活函数

RepVGG模型的基本架构：将20多层3x3卷积堆起来，分成5个stage，每个stage的第一层是stride=2的降采样(舍弃了vgg里面的maxpooling)，每个卷积层用ReLU作为激活函数;RepVGG-A的5个stage分别有[1, 2, 4, 14, 1]层，RepVGG-B的5个stage分别有[1, 4, 6, 16, 1]层，宽度是[64, 128, 256, 512]的若干倍，这里的倍数是随意指定的诸如1.5,2.5这样的“工整”的数字，没有经过细调

## 为什么要用VGG范式:

1. 3x3卷积非常快。在GPU上，3x3卷积的计算密度（理论运算量除以所用时间）可达1x1和5x5卷积的四倍

   **——也就是说在相同的计算时间内GPU完成3x3卷积的计算量是1x1/5x5卷积的计算量的4倍,从一定程度上说明了只利用FLOPS(模型所需算力/计算量)作为模型复杂度标准是有一定缺点的；但是需要注意的是作者是在1080ti上做的实验，一些计算加速库，例如NVIDIA cuDNN and Intel MKL，对3x3卷积是进行过Winograd快速卷积优化过的,所以说作者得出速度快是和计算架构有强联系的,这部分作者有在4.4的limitations说明：RepVGG models are fast, simple and practical ConvNets designed for the maximum speed on GPU and specialized hardware, less concerning the number of parameters or theoretical FLOPs. Though RepVGG models are more parameter-efficient than ResNets, they may be less favored than the mobile-regime models like MobileNets and ShuffleNets for low-power devices.)**

2. 单路架构非常快，因为并行度高。同样的计算量，“大而整”的运算效率远超“小而碎”的运算。

   **——为什么单路架构的并行度高？**

   **猜测**：并行度指的是可以同时利用GPU多个计算单元的能力，可以将网络不同层放到不同的计算单元进行同时计算，单路架构可以将每一层都放在不同的计算单元，但是多路架构就没办法将每一层放到不同的计算单元，例如resnet只能将resblock放在不同的计算单元进行同时计算

3. 单路架构省内存。例如，**ResNet的shortcut虽然不占计算量，却增加了一倍的显存占用**。(MAC:内存访问开销)

4. 单路架构灵活性更好，容易改变各层的宽度（如剪枝）

5. RepVGG主体部分只有一种算子：3x3卷积接ReLU。在设计专用芯片时，给定芯片尺寸或造价，我们可以集成海量的3x3卷积-ReLU计算单元来达到很高的效率。别忘了，单路架构省内存的特性也可以帮我们少做存储单元。

## 结构重参数化

作为multi-branch代表性计算架构ResNet，其性能好的一种解释是ResNet的分支结构（shortcut）产生了一个大量子模型的隐式ensemble（因为每遇到一次分支，总的路径就变成两倍）

既然多分支架构是对训练有益的，而我们想要部署的模型是单路架构(因为VGG范式的优点1,2,3)，作者提出解耦训练时和推理时架构：

1. 训练一个多分支模型

2. 将多分支模型**等价转换**为单路模型：

    ——为每一个3x3卷积层添加平行的1x1卷积分支和恒等映射分支，构成一个RepVGG Block

    ![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/repvgg/wiki/RepVGG.jpg)

    训练得到多分支模型后，可以将RepVGG Block里面的并行支路合并为一个3x3的卷积层

    ![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/repvgg/wiki/re-parameter.png)
 
    数学计算过程：

    ![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/classification/repvgg/wiki/re-param-cal.png)

    三个分支都有BN（batch normalization）层，其参数包括**累积得到的均值**及**标准差**和**学得的缩放因子**及**bias**。这并不会妨碍转换的可行性，因为**推理时的卷积层和其后的BN层可以等价转换为一个带bias的卷积层（也就是通常所谓的“吸BN”）**
     
    从这一转换过程中，我们看到了“结构重参数化”的实质：训练时的结构对应一组参数，推理时我们想要的结构对应另一组参数；只要能把前者的参数等价转换为后者，就可以将前者的结构等价转换为后者

3. 部署单路模型


   **最后需要注明的是，RepVGG是为GPU和专用硬件设计的高效模型，追求高速度、省内存，较少关注参数量和理论计算量。在低算力设备上，可能不如MobileNet和ShuffleNet系列适用。**

## 参考文献
1.[RepVGG论文](https://arxiv.org/pdf/2101.03697.pdf)

2.[RepVGG作者讲解](https://www.zhihu.com/people/ding-xiao-yi-93/posts)

3.[RepVGG知乎讲解](https://zhuanlan.zhihu.com/p/343660471)

4.[卷积神经网络中的Winograd快速卷积算法](https://www.cnblogs.com/shine-lee/p/10906535.html)

5.[CNN中的FLOPs](https://www.zhihu.com/question/65305385)

6.[CNN中的FLOPS,MAC,模型并行度](https://zhuanlan.zhihu.com/p/144938518)








