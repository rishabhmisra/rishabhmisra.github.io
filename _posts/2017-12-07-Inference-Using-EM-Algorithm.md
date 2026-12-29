---
layout: post
type: blog
title: "Inference using EM algorithm"
comments: true
mathjax: true
summary: "Step-by-step derivation of the Expectation-Maximization (EM) algorithm, ELBO lower-bound optimization, KL divergence, and Variational Inference."
last_modified_at: 2026-12-16
image: "/images/blog/em-lower-bound.svg"
keywords: ["Expectation-Maximization derivation", "ELBO evidence lower bound", "KL divergence variational inference", "Jensen inequality EM", "latent codebook learning"]
---

In the companion article on [Maximum Likelihood motivation for the EM algorithm](/Maximum-Likelihood-Estimates-Motivation-For-EM-Algorithm/), we learned about scenarios where the Expectation-Maximization (EM) algorithm proves useful and outlined how it infers model parameters in the presence of latent variables. If you haven't already, I would encourage you to read that first so that you have the necessary context. In this post, we dive deeper into the algorithm: first proving how EM optimizes the Evidence Lower Bound (ELBO) on log-likelihood at every step, and then showing how MCMC and Variational Inference approximate intractable E-steps. **Note**: This post is mathematical.

## Diving Deeper into EM
Let us consider $V$ to be a set of observed variables, $Z$ to be a set of hidden variables and $\theta$ to be a set of parameters. Then, our goal is to find a set of parameters, $\theta$, that maximizes the likelihood of the observed data:
<center>
$p(V | \theta) = \sum_{Z} p(V, Z | \theta)$
</center>
Now, let us consider a distribution $q(Z)$ over the latent variables. For any choice of $q(Z)$, we can decompose the likelihood in the following fashion:
<center>
$\text{ln} p(V | \theta) = \sum_{Z} q(Z) \text{ln} \frac{p(V, Z | \theta)}{q(Z)} - \sum_{Z} q(Z) \text{ln} \frac{p(Z | V, \theta)}{q(Z)} = \mathcal{L}(q,\theta) + \text{KL}(q||p)  \textbf{ - (A) }$
</center>
At this point, we should carefully study the form of the above equation. The first term contains joint distribution over $V$ and $Z$ whereas the second term contains conditional distribution of $Z$ given $V$. The second term is a well known distance measure between two distributions and is known as [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence). One of the properties of KL divergence is that it's always non-negative (i.e $\text{KL}(q||p) \ge 0$). Using this property in (A), we deduce that $\mathcal{L}(q,\theta) \le \text{ln} p(V | \theta)$, that is $\mathcal{L}(q,\theta)$ acts as a lower bound on the log likelihood of data. These observations, very shortly, would help in demostrating that EM algorithm does indeed maximize the log likelihood.

### E-step
Suppose that the current value of the parameter vector is $\theta^{\text{old}}$. Keeping in mind the relation given by (A), in the E step, we try to maximize the lower bound $\mathcal{L}(q,\theta^{\text{old}})$ with respect to $q(Z)$ while holding $\theta^{\text{old}}$ fixed. The solution to this maximization problem is easily seen by noting that the value of $\text{ln} p(V | \theta^{\text{old}})$ does not depend on $q(Z)$ and so the largest value of $\mathcal{L}(q,\theta^{\text{old}})$ will occur when the Kullback-Leibler divergence vanishes, in other words when $q(Z)$ is equal to the posterior distribution $p(Z | V, \theta^{\text{old}})$. In this case, the lower bound will equal the log likelihood, as illustrated in the following figure \[1\].
<figure class="post-inline-figure">
  <img src="/images/em/e_step.svg" width="720" height="260" alt="E-step decomposition showing KL divergence vanishing when q(Z) equals posterior p(Z | V, theta_old)" loading="lazy" decoding="async">
  <figcaption>Figure 1. E-step at fixed theta_old: setting q(Z) equal to the exact posterior p(Z | V, theta_old) drives KL(q || p) to zero so the lower bound L(q, theta_old) touches ln p(V | theta_old).</figcaption>
</figure>

### M-step
In the subsequent M-step, the distribution $q(Z)$ is held fixed and the lower bound $\mathcal{L}(q,\theta)$ is maximized with respect to $\theta$ to give some new value $\theta^{\text{new}}$. This will cause the lower bound $\mathcal{L}$ to increase (unless it is already at a maximum), which will necessarily cause the corresponding log-likelihood function to increase. Because the distribution $q$ is determined using the old parameter values rather than the new values and is held fixed during the M step, it will not equal the new posterior distribution $p(Z|V, \theta^{\text{new}})$, and hence there will be a nonzero KL divergence. The increase in the
log-likelihood function is, therefore, greater than the increase in the lower bound, as shown in the following figure \[2\]. 
<figure class="post-inline-figure">
  <img src="/images/em/m_step.svg" width="720" height="275" alt="M-step maximizing lower bound L(q, theta) to theta_new with nonnegative KL divergence lift" loading="lazy" decoding="async">
  <figcaption>Figure 2. M-step with q(Z) held fixed: maximizing L(q, theta) yields theta_new, raising ln p(V | theta_new) by Delta L plus nonnegative KL(q || p_new).</figcaption>
</figure>

If we substitute $q(Z) = p(Z|V, \theta^{\text{old}})$ into the expression of $\mathcal{L}$, we see that, after the E step, the lower bound takes the following form:
<center>
$\mathcal{L}(q,\theta) = \sum_{Z} p(Z|V, \theta^{\text{old}}) \text{ln} p(V, Z | \theta) - \sum_{Z} p(Z|V, \theta^{\text{old}}) \text{ln} p(Z|V, \theta^{\text{old}}) = \mathcal{Q}(\theta, \theta^{\text{old}}) + \text{const}  \textbf{ - (B) }$
</center>
where the constant is simply the negative entropy of the $q$ distribution and is therefore independent of $\theta$. Thus in the M-step, the quantity that is being maximized is the expectation of the complete-data log likelihood. This is exactly what we saw in the outline of EM algorithm in the previous post.

### Putting it all together
I know it's a lot to digest at once. So, I'll try to summarize the discussion with the help of following figure \[3\] which would help in connecting the dots.
<figure class="post-inline-figure">
  <img src="/images/em/em.svg" width="680" height="360" alt="Iterative concave ELBO lower-bound tangent maximization on incomplete-data log-likelihood" loading="lazy" decoding="async">
  <figcaption>Figure 3. Coordinate ascent view of EM: each E-step constructs a concave ELBO tangent at the current parameter estimate, and each M-step moves to its global maximum.</figcaption>
</figure>
The red curve depicts the in-complete data log likelihood, $\text{ln} p(V | \theta)$, whose value we wish to maximize. We start with some initial parameter value $\theta^{\text{old}}$, and in the first E-step we evaluate the posterior distribution over latent variables, which gives rise to a lower bound $\mathcal{L}(q,\theta^{\text{old}})$ whose value equals the log likelihood at $\theta^{\text{old}}$, as shown by the blue curve. In the M step, the bound is maximized giving the value $\theta^{\text{new}}$, which gives a larger value of log likelihood than $\theta^{\text{old}}$. The subsequent E-step then constructs a bound that is tangential at $\theta^{\text{new}}$ as shown by the green curve.

## Approximation methods for inference in EM
As we understood from the previous section, in the EM algorithm, we need to evaluate the expectation of the complete-data log likelihood with respect to the posterior distribution of the latent variables. However, for many models of practical interest, it will be infeasible to evaluate the posterior distribution or indeed to compute expectations with respect to this distribution. This could be because the dimensionality of the latent space is too high to work with directly or because the posterior distribution has a highly complex form for which expectations are not analytically tractable.

In such situations, we need to resort to approximation schemes, and these falls broadly into two classes, according to whether they rely on **stochastic** or **deterministic** approximations. Stochastic techniques such as Markov chain Monte Carlo generally have the property that given infinite computational resource, they can generate exact results, and the approximation arises from the use of a finite amount of processor time. On the other hand, we also have deterministic approximation schemes which are based on analytical approximations
to the posterior distribution. As such, they can never generate exact results, and so their strengths and weaknesses are complementary to those of sampling methods. One such family of approximation techniques are called variational inference or variational Bayes. Let us try to get some high-level understanding of how each type of technique works.

### Markov chain Monte Carlo
Since explaining Markov chain Monte Carlo (MCMC) algorithms in detail is out of scope for this post, I would try to give you a high-level idea about it. MCMC methods comprise a class of algorithms for sampling from a probability distribution. By constructing a [Markov chain](https://en.wikipedia.org/wiki/Markov_chain) that has the desired distribution (in this case, the posterior of latent variables) as its equilibrium distribution, one can obtain a sample of the desired distribution by observing the chain after a number of steps. The more steps there are, the more closely the distribution of the sample matches the actual desired distribution.

MCMC could be used to approximate the E Step of EM algorithm for models in which it can't be performed analytically. So, $\mathcal{Q}(\theta, \theta^{\text{old}})$ from equation (B) could be written as:
<center>
$\mathcal{Q}(\theta, \theta^{\text{old}}) \simeq \frac{1}{L} \sum_{l=1}^{L} \text{ln} p(V, Z^{(l)} | \theta)$
</center>
where we have used sampling method to obtain $L$ samples, $\{Z^{(l)}\}$, to approximate the expectation over complete data log likelihood $\mathcal{Q}$. Now, next question you would have in mind is that how do we obtain these samples?

To that end, we would use an MCMC algorithm called Gibbs Sampling. It works as follows: consider the distribution $p(Z \| V, \theta^{\text{old}})$ consisting of $M$ hidden variables $\{z_1, z_2, ..., z_M\}$ from which we wish to sample, and suppose that we have chosen some initial values for these variables (could be random). Then, each step of the Gibbs sampling procedure involves replacing the value of one of the variables by a value drawn from the distribution of that variable conditioned on the values of the remaining variables. That is, we replace $z_i$ by a value drawn from the distribution $p(z_i \| \\{z_{\\i}\\}, V, \theta^{\text{old}})$, where $z_i$ denotes the $i^{th}$ component of $Z$, and $z_{\\i}$ denotes $z_1, ... , z_M$ but with $z_i$ omitted. This process is repeated $L$ times to obtain the required samples. Once that is done, the rest of the EM algorithm remains the same. This type of EM algorithm is known as **Gibbs EM**. 

### Variational Inference
Unlike MCMC, Variational inference is based on analytical approximations to the posterior distribution, for example by assuming that it factorizes in a particular way or that it has a specific parametric form such as a Gaussian. This type of assumption could also improve the scalability of these methods.

The approximation in Variational Inference comes from considering a restricted family of distributions $q(Z)$ and then seek the member of this family for which the KL divergence is minimized. The goal is to restrict the family sufficiently that they comprise only tractable distributions, while at the same time allowing the family to be sufficiently rich and flexible that it can provide a good approximation to the true posterior distribution.

One such restriction comes from assuming that $q(Z)$ can be factorized as $q(Z) = \Pi_{i=1}^M q_i(Z_i)$ where $Z$ is partitioned into disjoint groups denoted by $Z_i$ where $i= 1, ..., M$. Apart from this assumption, we place no restriction on the distributions of individual factors. Without going into Mathematical details, it can be shown that the optimal solution for these factored distributions can be found as:
<center>
$\text{ln} q_{j}^{*}(Z_j) \propto \textbf{E}_{i \neq j}[\text{ln} p(X,Z)]$
</center>
where 
<center>
$\textbf{E}_{i \neq j}[\text{ln} p(V,Z)] = \sum_{Z} \text{ln} p(V, Z) \Pi_{i \neq j} q_i$
</center>

This form of solution conveys that the log of the optimal solution for factor $q_j$ is obtained simply by considering the log of the joint distribution over all hidden and visible variables and then taking the expectation with respect to all of the other factors $\{q_i\}$ for $i = j$. This and other types of restrictions provide us an easy way to approximate the posterior after which using EM algorithm is straightforward.

## Concluding Remarks
This concludes the article. Hopefully, you now see how EM optimizes the ELBO log-likelihood lower bound across E and M steps and how variational factorizations approximate intractable posteriors. That same variational latent-variable foundation powers modern discrete representation learning - including [RQ-VAE Semantic-ID generative recommenders](/wrong-recommender-encode-generate/), which you can rotate and inspect live in the [3D Semantic-ID latent codebook explorer](/labs/semantic-id-explainer/). Let me know if you have any questions or feedback in the comments. Cheers!

