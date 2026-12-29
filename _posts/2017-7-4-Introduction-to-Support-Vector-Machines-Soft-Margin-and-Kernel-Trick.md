---
layout: post
type: blog
title: "Introduction to Support Vector Machines - Soft Margin Formulation and Kernel Trick"
comments: true
mathjax: true
summary: "Intuitive visual and mathematical guide to Soft Margin SVM, slack variables, Lagrange multipliers, and the SVM Kernel Trick formula."
last_modified_at: 2026-12-16
image: "/images/blog/svm-kernel-trick.svg"
keywords: ["Soft Margin SVM", "SVM Kernel Trick", "Lagrange multipliers KKT", "RBF kernel inner product", "slack variables hinge loss"]
---

This is the second part of the series on Support Vector Machines covering Soft Margin Formulation and the Kernel Trick for linearly inseparable data. Part 1 covers the [hard-margin Support Vector Machine derivation and Lagrangian dual](/Introduction-to-Support-Vector-Machines-Motivation-and-Basics/). In the first part, we left off with the case where the data points did not seem to be linearly separable.

<figure class="post-inline-figure">
  <img src="/images/svm/non_separability.svg" width="600" height="390" alt="Linearly inseparable 2D dataset with an outlier Plus inside the Star cluster" loading="lazy" decoding="async">
  <figcaption>Figure 1. Linearly inseparable training set motivating soft-margin slack penalties and nonlinear kernel mappings.</figcaption>
</figure>

## Soft Margin Formulation
Let us discuss our first solution of Soft Margin Formulation, which would allow us to make a few mistakes while keeping the margin as wide as possible.

### Motivation
To motivate this technique, please note the following points:

1 - Almost all the real world datasets have data that is not linearly separable. So, we would be presented with cases like these more frequently than we think.

2 - Sometimes, even if the training data is linearly separable, we might not want to choose a decision boundary which perfectly separates the data to avoid overfitting. For example, consider the following diagram:

<figure class="post-inline-figure">
  <img src="/images/svm/soft_margin_motivation.svg" width="600" height="390" alt="Overfitted blue hard-margin boundary vs. wide-margin black soft-margin boundary" loading="lazy" decoding="async">
  <figcaption>Figure 2. Hard-margin overfitting (blue dashed line chasing one outlier) vs. soft-margin generalization (solid black boundary preserving a wide margin).</figcaption>
</figure>

Here, the blue decision boundary perfectly separates all the training points. But is it really recommended to have this line as a decision boundary? Would it be able to generalize well on unseen data? If we think about it, it would not, as it is too close to the points for each class. And for all we know, the plus point close to decision boundary is an outlier or a point labeled incorrectly. Thus, in this case, we would prefer the black line as our decision boundary which makes a minimum number of mistakes while keeping the margin as wide as possible. So, this would be our goal from now on.

### How it Works (Mathematically)
Mathematically, our objective should be to minimize

<center>
$L = \frac{1}{2} \|w\|^{2} + C(\#\ of\ mistakes)$
</center>

where C is the weight we give to the mistakes. If C is small, it would mean that we give less weight to each mistake and can make a lot of mistakes and if C is large, it would mean we can't afford to make mistakes and would try to keep it as less as possible. This is a hyper-parameter which we will have to tune by trial and error method.

However, all mistakes should not incur the same penalty. Data points on the wrong side of margin which are far away should incur more penalty than the ones close to the margin. Consider the following diagram. We introduce a slack variable $\xi_{i}$ for each data point $x_{i}$ which is nothing but the distance of the point from the margin if it is on the wrong side. So, larger the distance of the point from the margin, more is the penalty. It's zero for all the points which are classified correctly.

<figure class="post-inline-figure">
  <img src="/images/svm/slack_variable.svg" width="600" height="390" alt="Soft-margin slack variables xi measuring distance past violated +1 and -1 margin planes" loading="lazy" decoding="async">
  <figcaption>Figure 3. Slack variables xi_i quantify proportional hinge penalties for points crossing their class margin plane while remaining zero for well-separated points.</figcaption>
</figure>

Our objective now is to minimize following:

<center>
$L = \frac{1}{2} \|w\|^{2} + C \sum_{i} \xi_{i}$&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;-&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(A)
</center>

which loosely translates to maximizing the margin while minimizing the number of mistakes. In this case, our constraint for optimization would also change to following:

<center>
$y_{i}(\vec{w}.\vec{x}_{i} + b) \ge 1 - \xi_{i}$&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;-&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(B)
</center>

The left-hand side of the inequality could be thought of like the confidence of classification. If it is $\ge$ 1, then we are a hundred percent confident that the point is correctly classified and value of the penalty ($\xi$) would be zero. If it is less than 1, we would incur a linear penalty and the value of $\xi$ would be proportional to how far away the point is from the margin.

Next, we'll make use of [Lagrange Multiplier](https://en.wikipedia.org/wiki/Lagrange_multiplier) again to enforce the constraint from the equation (B). Formally, our objective would then become to minimize the following with respect to $\vec{w}, b, \xi_{i}$:

<center>
$L = \frac{1}{2} {\|\vec{w}\|}^{2} + C \sum_{i} \xi_{i} + \sum_{i} \lambda_{i} (y_{i} (\vec{w}\ .\ \vec{x}_{i} + b) - 1 + \xi_{i})$
</center>

Subsequently, we have to follow the same process we followed in the first part of the post. We first do partial differentiation with respect to the variables we want to optimize, then replace the obtained value in our objective function and optimize to find the values of $\lambda$s. In this case, our $\lambda$s would non-zero for the points which are closest to the margin as well as the points which are on the wrong side of the margin. This is because they'll play a key role in deciding the position of the decision boundary. Thus, these points would constitute our support vectors in the case of Soft Margin formulation.

## Kernel Trick
Now, let us explore the second solution of using "Kernel trick" to tackle the problem of linear inseparability. Kernel functions are generalized functions which could be thought of as a black box which takes two vectors (of any dimension) as input and output how similar they are. Some popular kernel functions used in SVM could be found [here](https://en.wikipedia.org/wiki/Kernel_method#Popular_kernels). 

### Motivation
Just as a recap, the objective function from the previous part is as follows:

<center>
$L = \sum_{i} \lambda_{i} - \frac{1}{2} \sum_{i} \sum_{j} \lambda_{i} \lambda_{j} y_i y_j \vec{x}_{i}.\vec{x}_{j}$
</center>

Here we observed its dependence on dot product between input vector pairs. This dot product is nothing but the similarity measure between the two vectors. If the dot product is a small quantity, we say the vectors are very different and if it is large, we say they are quite similar. Hence, to generalize our objective function to higher dimensional spaces (and thus posing the problem of separating data points in multidimensional space), we can replace this dot product with the kernel function.

### How it Works (Mathematically)
Mathematically, a kernel function can be written as:

<center>
$K(x, y) = \ <\phi(x), \phi(y)>$
</center>

Here $x$ and $y$ are input vectors and $\phi$ is a transformation function. Thus, kernel function essentially takes the dot product of transformed input vectors.

Now, the trick to tackle linear separability problem in two-dimensional space is to project/transform the input vectors into higher dimensional space and hope that the data points now can be perfectly separable by a hyperplane in that space like shown in the figure below.

<figure class="post-inline-figure">
  <img src="/images/svm/kernel_mapping.svg" width="620" height="390" alt="3D feature mapping phi(x) separating classes with a linear hyperplane" loading="lazy" decoding="async">
  <figcaption>Figure 4. Lifting 2D inputs via phi(x) into a higher-dimensional space where a linear hyperplane cleanly separates both classes.</figcaption>
</figure>

These transformations are computationally expensive except for the cases where the objective function (which we care to optimize) depends on the dot product of the input vectors. This is perfect for us! The reason behind this exception is that the dot product of the transformed vectors (that is the kernel function) turns out to be a simple function of the dot product of the original vectors. In other words, a simple transformation of the dot product of input vectors could tell us the similarity between them in a higher dimensional space. Pretty great, right?!

Let us take a simple example to give you a better understanding of this technique. Suppose we have the following linearly inseparable data. Clearly, soft margin formulation won't work well here as any linear decision boundary would make a lot of mistakes. Instead, let us try to apply kernel trick to map this 2-dimensional data to 3 dimensions.

<figure class="post-inline-figure">
  <img src="/images/svm/kernel_trick.svg" width="600" height="390" alt="Radially non-separable 2D dataset with inner Plus cluster and outer Star ring" loading="lazy" decoding="async">
  <figcaption>Figure 5. Radially structured 2D classes where every linear decision boundary incurs high classification error.</figcaption>
</figure>

Let us take two points $P_1 = (x_{1}, y_{1})$ and $P_2 = (x_{2}, y_{2})$, and define a transformation $\phi(x,y) = (x^{2},y^{2}, \sqrt{2}xy)$. So, the kernel function (or the similarity function) between any two points can be defined as:

<center> $K(P_1, P_2) = <\phi(x_1,y_1), \phi(x_2,y_2)>$ </center>  
<center> $K(P_1, P_2) = x_{1}^{2}x_{2}^{2} + y_{1}^{2}y_{2}^{2} + 2 x_{1}y_{1}x_{2}y_{2}$ </center>

If you observe, the right-hand side of the equation is an equation of a circle in 2-dimensional space. Thus, our notion of similarity is now changed. Instead of saying points on the same side of the line are similar, we say points which together fall inside or outside a circle are similar. In this sense, this trick lets us have a non-linear decision boundary in 2-d space.

<figure class="post-inline-figure">
  <img src="/images/svm/circle_decision_boundary.svg" width="600" height="390" alt="Circular nonlinear 2D decision boundary induced by quadratic polynomial kernel" loading="lazy" decoding="async">
  <figcaption>Figure 6. Quadratic kernel K(P_1, P_2) = (P_1^T P_2)^2 induces a circular boundary in 2D without materializing explicit 3D coordinates.</figcaption>
</figure>

When we project these points into 3-dimensional space, points near the origin of the circle (that is pluses) would move upward (along the z-axis) less than the points far away from the origin (the stars). So, we can easily find a hyperplane which would separate the two classes in 3-dimensional space. [This video](https://www.youtube.com/watch?v=3liCbRZPrZA) provides a good visualization of the same.

But, how's the transformation inexpensive, you ask? Let us further simplify the kernel function:

<center> $K(P_1, P_2) = (x_{1}x_{2} + y_{1}y_{2})^{2}$ </center>  
<center> $K(P_1, P_2) = (P_1^{T}P_2)^{2}$ </center>

Hence, as we see, the kernel function is nothing but a simple transformation of the dot product of input vectors, making this technique computationally inexpensive. We usually choose the appropriate kernel function for our application based on our domain knowledge and by cross-validating.

## Concluding Remarks
With this, we reached the end of this post. In modern deep learning and retrieval stacks, kernel inner-product geometry reappears directly inside normalized dense-embedding similarity and [permission-aware HNSW vector search](/labs/acl-rag-hnsw-explorer/), while margin trade-offs remain a staple of [Senior and Staff ML interview loops](/common-pitfalls-in-ml-interviews/). You can also test linear vs. neural margin classifiers on the [Sarcasm Headlines NLP benchmark](/datasets/sarcasm-headlines-dataset/). In case you have any questions or suggestions, please let me know in comments. Cheers!

