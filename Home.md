Welcome to the CV_Applications wiki!
# 1. neural-style-transfer
##  * Gram矩阵
深度学习中经典的风格迁移大体流程是：
1. 准备基准图像(content image)和风格图像(style image)
2. 使用深层网络分别提取基准图像（加白噪声）和风格图像的特征向量（或者说是特征图feature map）
3. 分别计算两个图像的特征向量的Gram矩阵，以两个图像的Gram矩阵的差异最小化为优化目标，不断调整基准图像，使风格不断接近目标风格图像

这里边比较关键的一个是利用网络提取图像的``风格``，一般来说浅层网络提取的是``局部的细节纹理特征``，深层网络提取的是更抽象的轮廓、大小等信息。``浅层特征``结合起来表现出来的感觉就是``图像的风格``，由这些``特征向量计算出来的的Gram矩阵``来表示一幅图像的风格，利用Gram矩阵就可以把图像特征之间隐藏的联系提取出来，也就是各个特征之间的相关性高低。如果两个图像的特征向量的Gram矩阵的差异较小，就可以认定这两个图像风格是相近的。

Gram矩阵计算：

``n维欧式空间中任意k个向量之间两两的内积所组成的矩阵，称为这k个向量的格拉姆矩阵(Gram matrix)``

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/Gram.png)

更具体的：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/Gram_cal.png)

向量的内积,也叫向量的点乘，对两个向量执行内积运算，就是对这两个向量对应位一一相乘之后求和的操作，内积的结果是一个标量

**两个向量的内积有什么用呢**？``一个重要的应用就是可以根据内积判断向量a和向量b之间的夹角和方向关系``

Gram Matrix可看做是图像各特征之间的``偏心协方差矩阵（即没有减去均值的协方差矩阵）``，Gram计算的是两两特征之间的相关性，哪两个特征是同时出现的，哪两个是此消彼长的等等。另一方面，``Gram的对角线元素``，还体现了每个特征在图像中出现的量，因此，Gram矩阵可以度量各个维度自己的特性以及各个维度之间的关系，所以可以反映整个图像的大体风格。``只需要比较Gram矩阵就可以比较两个图像的风格差异了``。

[参考博客](https://blog.csdn.net/dcrmg/article/details/81231044)

##  * LBFGS算法：
数值优化是许多机器学习算法的核心。一旦你确定用什么模型，并且准备好了数据集，剩下的工作就是训练了。估计模型的参数（训练模型）通常归结为最小化一个多元函数f(x)，其中输入x是一个高维向量，也就是模型参数。换句话说，如果你求解出

$x^*=argmin_{x}f(x)$

那么x*就是最佳的模型参数
### 牛顿法
大多数数值优化算法都是迭代式的，它们产生一个序列，该序列最终收敛于x*，使得f(x)达到全局最小化。假设，我们有一个$x_n$，我们希望我们的下一个$x_{n+1}$有这种属性：

$f(x_{n+1})<f(x_n)$

牛顿的方法是在点$x_n$附近使用二次函数近似$f$。假设$f$是二次可微的，我们可以用$f$在点$x_n$的泰勒展开来近似$f$。

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/taylor.png)

其中，$\nabla f(x)$ 和 $\nabla ^2 f(x)$分别为目标函数$f$在点$x_n$的梯度和Hessian矩阵。当$||\Delta x||\to 0$时，上面的近似展开式是成立的。你可能记得微积分中一维泰勒多项式展开，这是其推广。

为了简化符号，将上述二次近似记为$h_n$，记$x_{n+1}=x_n+\Delta x$，那么上式可以写作：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/appro.png)

其中$g_n$和$H_n$分别表示目标函数在点$x_n$处的梯度和Hessian矩阵。
我们想找一个$\Delta x$，使得$f$在$x_n$的二次近似最小。注意上式是$\Delta x$的函数，将上式对$\Delta x$求导：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/gradient.png)

令导数等于0得到二次近似函数的局部极值点，如果我们假设屏幕快照$f$是凸函数，则$H_n$是正定的，那么局部极值点就是全局极值点（凸二次规划）。

解出:

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/gradient_res.png)

这就得到了一个很好的搜索方向，在实际应用中，我们一般选择一个步长α，即按照下式更新$x$：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/update_x.png)

使得$f(x_{n+1})$相对于$f(x_n)$的减小量最大化。
迭代算法伪码：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/update_process.png)

步长α的确定可以采用任何line search算法，其中最简单的一种是backtracking line search。该算法简单地选取越来越小的步长α，直到$f$的值小到满意为止
``pytorch里面的LBFGS算法中该取值默认为1``

**``牛顿法最大的问题在于我们必须计算海森矩阵的逆,对许多函数而言，海森矩阵可能根本无法计算，更不用说表示出来求逆了。``**

所以，在实际应用中牛顿法很少用于大型的优化问题。但我们可以对海森矩阵做近似求解，也可以用来优化问题。

### 拟牛顿法
拟牛顿法采用QuasiUpdate的策略生成$H_n^-1$,基本思路是利用优化过程中的变量自身和它的梯度信息估计Hessian矩阵

算法更新模型参数步骤如下：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/fake_newton.png)

跟牛顿法相比，只是把屏幕快照 $H_n^ -1$的计算交给了QuasiUpdate。为了辅助QuasiUpdate，计算了几个中间变量。QuasiUpdate只需要上个迭代的${H_n}^-1$,输入和梯度的变化量（$s_n$和$g_n$）。如果QuasiUpdate能够返回精确的$\nabla{f(x)}^2$的逆，则拟牛顿法等价于牛顿法。

``注意我们唯一用到海森矩阵的逆的地方就是求它与梯度的乘积，所以我们根本不需要在内存中将其显式地、完全地表示出来。这对接下来要阐述的L-BFGS特别有用。``

在估计过程中Hessian矩阵必须满足的两个条件：

1.正割条件(Secant Condition)

Secant Condition约束使得在$x_n$处对$f$的二阶近似对于$x_n$的梯度与$f$对于$x_n$的梯度相等，于是我们可以得到：

$\nabla h(x_n)$=$g_n$

$\nabla h(x_{n+1})=g_{n+1}$

根据``微分中值定理``,我们可以得到:

$H_{n+1}(x_{n+1}-x_n)=(g_{n+1}-g_n)$

具体推导过程：设$f(x)=\nabla h(x)$,进一步可以得到$f(x_{n+1})-f(x_n)=\nabla h(x_{n+1})-\nabla h(x_n)=g_{n+1}-g_{n}$

根据微分中值定理$f(x_{n+1})-f(x_n)=(f(\epsilon))^`(x_{n+1}-x_n)$

进一步可以而得到$(f(\epsilon))^`(x_{n+1}-x_n)=g_{n+1}-g_n$

而这里的$(f(\epsilon))^`$就可以用$H_{n+1}$来近似表示

进一步，我们记:$s_{n+1}=x_{n+1}-x_{n}$,$y_{n+1}=g_{n+1}-g_n$
​	
就可以得到$H_{n+1}^-1*y_{n+1}=s_n$,就可以利用$s_{n+1}$和$y_{n+1}$来计算$H_{n+1}^-1$

2.对称条件
  
海森矩阵是函数的二阶偏导数矩阵显然满足对称条件，即$H^T=H$

BFGS在上述基础上，又对一个Hessian矩阵添加可额外条件，最终解决了Hessian逆矩阵的估计问题：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/BFGS.png)

但我们仍然未解决Hessian庞大的内存占用问题，我们仍然需要保存每次迭代的$s_n$和$y_n$的历史值,L-BFGS算法在BFGS的基础上解决了BFGS算法的内存占用问题：

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/lbfgs.png)

[参考博客1](https://www.hankcs.com/ml/l-bfgs.html) [参考博客2](https://blog.csdn.net/qq_35733289/article/details/104122158)
##  * Hessian矩阵：
是一个多元函数的二阶偏导数构成的方阵，描述了函数的局部曲率。Hessian矩阵常用于牛顿法解决优化问题，利用Hessian矩阵可判定多元函数的极值问题。在工程实际问题的优化设计中，所列的目标函数往往很复杂，为了使问题简化，常常将目标函数在某点邻域展开成泰勒多项式来逼近原函数，此时函数在某点泰勒展开式的矩阵形式中会涉及到[Hessian矩阵](https://blog.csdn.net/qq_34886403/article/details/83589108)

![image](https://github.com/LianShuaiLong/CV_Applications/blob/master/neural-style-transfer/wiki/Hessian%20Matrix.png)
##  * 基于二阶导数的数值优化算法为什么比基于一阶导数的数值优化算法收敛的更快
从几何上说，牛顿法就是用一个二次曲面去拟合你当前所处位置的局部曲面，而梯度下降法是用一个平面去拟合当前的局部曲面，通常情况下，二次曲面的拟合会比平面更好，所以牛顿法选择的下降路径会更符合真实的最优下降路径

[具体解释](https://www.zhihu.com/question/19723347) 
# 2.matting 
