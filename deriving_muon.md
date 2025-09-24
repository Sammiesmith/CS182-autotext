[jeremybernste.in](/)

  * [research](/research/)
  * [teaching](/teaching/)
  * [writing](/writing/)
  * [cv](/cv/)



# Deriving Muon

Boston, 7 Mar 2025

Particle tracks in a bubble chamber. _Fermilab._

We recently proposed _Muon_ : a new neural net optimizer. Muon has garnered attention for its excellent practical performance: it was used to set [NanoGPT speed records](https://github.com/KellerJordan/modded-nanogpt) leading to [interest from the big labs](https://arxiv.org/abs/2502.16982).

What makes Muon particularly special to me is that we derived the core numerical methods from an exact theoretical principle. This is in contrast to popular optimizers like [Adam](https://arxiv.org/abs/1412.6980), which have more heuristic origins and [often converge slower than Muon](https://kellerjordan.github.io/posts/muon/#results). In this post, I will walk through a derivation of Muon. I hope this will provide context that may help researchers extend the methods to new layer types and beyond.

While this post focuses on the theory behind Muon, I recommend checking out [Keller’s post](https://kellerjordan.github.io/posts/muon/) to learn more about the algorithm—including the substantial ingenuity that went into making the implementation run fast.

📘 _Muon is joint work with Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista and Laker Newhouse. Keller's write-up is online[here](https://kellerjordan.github.io/posts/muon/)._

## What is Muon?

Muon is an optimizer specifically designed for \\(\mathsf{Linear}\\) neural network layers. By \\(\mathsf{Linear}\\), I mean layers that take an input vector \\(x\\) and multiply by a weight matrix \\(W\\) to return an output vector \\(y = W x\\). There is also an expectation that the vectors \\(x\\) and \\(y\\) are “dense” activation vectors, meaning the entries are close to unit size. This latter requirement separates the \\(\mathsf{Linear}\\) layer from, say, an \\(\mathsf{Embedding}\\) layer that takes one-hot inputs.

The **Linear** layer is an important building block in neural networks.

While it may seem suprising—and it is certainly non-standard—to use different optimizers for different layer types, this is part of our [broader mission](https://modula.systems) to “modularize” the theory of deep learning. The idea is to break up the architecture into building blocks, derive theory and algorithms for each separate piece, then work out how to glue the pieces together at the end.

The Lego Transformer. Thanks to Idan Shenfeld for letting me play with this.

To handle individual layers, our idea is to normalize the weight updates in a clever way so that, given the structure of the inputs, the weight updates automatically induce a desirable effect on the outputs. As a community, we have invested so much effort into thinking about how to normalize the activations: think [batch norm](https://arxiv.org/abs/1502.03167), [layer norm](https://arxiv.org/abs/1607.06450), [RMS norm](https://arxiv.org/abs/1910.07467), etc. Why not also consider how the weights and weight updates influence the activations?

📚 _A major thesis of our work on the[modular norm](https://arxiv.org/abs/2405.14813) is that different layer types require different optimization logic. Our followup work on [modular duality](https://arxiv.org/abs/2410.21265) provides a framework for deriving optimizers for any layer type, and shows how to glue the pieces together to build one global optimizer. _

## Muon in four steps

Okay, time to focus! Back to Muon! In this post, we are going to derive the following version of the Muon update rule:

\\[W \gets W - \eta \times \sqrt{\frac{\texttt{fan-out}}{\texttt{fan-in}}} \times \mathrm{NewtonSchulz}(\nabla_W \mathcal{L}).\\] 

To unpack this expression:

  * the scalar parameter \\(\eta\\) sets the step size;
  * \\(\texttt{fan-out}\\) and \\(\texttt{fan-in}\\) are the dimensions of the weight matrix \\(W\\);
  * \\(\nabla_W \mathcal{L}\\) is the gradient of the loss \\(\mathcal{L}\\) with respect to the weights \\(W\\);
  * \\(\mathrm{NewtonSchulz}\\) is an orthogonalization routine—I’ll explain later!



In practice, Muon uses a [slightly different dimensional pre-factor](https://x.com/YouJiacheng/status/1895025349920202817), but [I’d actually expect](https://x.com/jxbz/status/1846188906733044029) the one here [to scale better](https://arxiv.org/abs/2310.17813). The other difference is that in the Python implementation we apply Newton-Schulz to the momentum (essentially a running average of gradients) instead of to the gradient itself.

## Step 1: Metrizing the linear layer

First, we will _metrize_ the linear layer: that is, we will equip the inputs, weights and outputs with relevant measures of size. This will help us control the sizes of these quantities and also their updates through training.

In a neural network, a linear layer is intended to map from “dense” input vectors to “dense” output vectors. By “dense”, we mean that the average size of the entries is around one. We can quantify the average size of the entries using the _root-mean-square (RMS) norm_ :

\\[\|v\|_{\text{RMS}} := \sqrt{\frac{1}{d}\sum_{i=1}^d v_i^2} = \sqrt{\frac{1}{d}} \times \|v\|_2,\\] 

where \\(d\\) is the dimension of the vector \\(v\\). The second equality states that the RMS norm is a normalized version of the Euclidean norm. If all the entries of a vector are \\(\pm 1\\), then the RMS norm of the vector is one.

Now, we ask the question: _how can a weight matrix affect the RMS norm of its outputs, given that we know the RMS norm of its inputs?_ To answer this question, we need a tool known as the _operator norm_ of a matrix.

The operator norm tells us how much a matrix can stretch an input vector.

The RMS-to-RMS operator norm is defined as the maximum amount by which a matrix can increase the average entry-size of its inputs:

\\[\|W\|_{\text{RMS} \to \text{RMS}} := \max_{x \neq 0} \frac{\|Wx\|_{\text{RMS}}}{\|x\|_{\text{RMS}}} = \sqrt{\frac{\texttt{fan-in}}{\texttt{fan-out}}} \times \|W\|_*\\] 

The second equality says that the RMS-to-RMS operator norm is equivalent to a normalized version of the spectral norm \\(\|\cdot\|_*\\) of the matrix. The spectral norm is the largest singular value of the matrix.

📕 _The idea of equipping linear layers with the RMS-to-RMS operator norm comes from Appendix E of my paper["A Spectral Condition for Feature Learning"](https://arxiv.org/abs/2310.17813) with Greg Yang and Jamie Simon._

## Step 2: Perturbing the linear layer

We train a neural network by updating the weight matrices. These weight updates lead to changes in the layer outputs. In this step of the derivation, we will show that the operator norm of the weight update allows us to bound how much the outputs can change in response.

Consider applying an update \\(\Delta W\\) to the weights of a linear layer. The resulting change in output \\(\Delta y\\) is given by:

\\[\Delta y = (W + \Delta W)x - Wx = \Delta W x.\\] 

We can bound the size of the output perturbation \\(\|\Delta y\|_{\text{RMS}}\\) in terms of the size of the weight perturbation \\(\|\Delta W\|_{\text{RMS} \to \text{RMS}}\\) just by applying the definition of the RMS-to-RMS operator norm:

\\[\|\Delta y\|_{\text{RMS}} = \|\Delta W x\|_{\text{RMS}} \leq \|\Delta W\|_{\text{RMS} \to \text{RMS}} \times \|x\|_{\text{RMS}}. \tag{$\star$}\\] 

A good way to think about this inequality is as the very simplest example of a more general idea: connecting the size of the weight update to the amount of change induced in the resulting function.

📗 _I started working on this idea of connecting weight space change to function space change through inequalities in my paper["On the Distance Between two Neural Networks and the Stability of Learning"](https://arxiv.org/abs/2002.03432) with Arash Vahdat, Yisong Yue and Ming-Yu Liu. The most advanced version of this idea currently appears in our paper on the [modular norm](https://arxiv.org/abs/2405.14813) with Tim Large, Yang Liu, Minyoung Huh, Hyojin Bahng and Phillip Isola._

## Step 3: Dualizing the gradient

For the third step in the derivation, we consider choosing a weight update to maximize the linear improvement in loss \\(\mathcal{L}\\) while maintaining a bound on the amount that the outputs can change in response. The rationale is that if the weight update makes the layer outputs change too much, this could de-stabilize the overall network. In symbols, we would like to solve:

\\[\min_{\Delta W} \;\langle \nabla_W \mathcal{L}, \Delta W \rangle \quad \text{subject to} \quad \|\Delta y\|_{\text{RMS}} \leq \eta.\\] 

To construct a proxy for solving this problem, we can apply inequality \\((\star)\\) from the previous section to switch from controlling the size of the output change to directly controlling the size of the weight update itself. If the input has size \\(\|x\|_{\text{RMS}} \leq 1\\), we obtain the following problem as a proxy:

\\[\min_{\Delta W} \;\langle \nabla_W \mathcal{L}, \Delta W \rangle \quad \text{subject to} \quad \|\Delta W\|_{\text{RMS} \to \text{RMS}} \leq \eta. \tag{$\dagger$}\\] 

In words: let’s minimize the linearized loss while controlling the size of the weight update. Seems reasonable! We refer to solving \\((\dagger)\\) as “dualizing the gradient” under the RMS-to-RMS operator norm. If the gradient has singular value decomposition (SVD) given by \\(\nabla_W \mathcal{L} = U \Sigma V^\top\\), then \\((\dagger)\\) is solved by:

\\[\Delta W = - \eta \times \sqrt{\frac{\texttt{fan-out}}{\texttt{fan-in}}} \times UV^\top. \tag{$\S$}\\] 

In words: we keep the singular vectors of the gradient but throw away the magnitudes of the singular values. This corresponds to “orthogonalizing” the gradient. A sanity check that this is a sensible operation is to see that the update \\((\S)\\) encourages inequality \\((\star)\\) to hold tightly, meaning that the update tries to saturate the bound on the change in output. Later on, we will see that this property leads to learning rate transfer across width.

One challenge remains before we can turn the update rule \\((\S)\\) into a workable algorithm. Orthogonalizing the gradient would naïvely require computing the SVD of the gradient, which seems too expensive to be practical at large-scale. But fear not, we shall develop a workaround!

📙 _The idea of dualizing linear layers under the RMS-to-RMS operator norm comes from my paper["Modular Duality in Deep Learning"](https://arxiv.org/abs/2410.21265) with Laker Newhouse. An earlier draft is [available here](https://openreview.net/forum?id=JimfKP7qrU). Many ideas in this paper were developed with Tim Large before he ran off to Silicon Valley._

## Step 4: Dualizing fast via Newton-Schulz

The final step in the derivation is to work out a fast means of performing the gradient orthogonalization step:

\\[\nabla_W \mathcal{L} = U \Sigma V^\top \mapsto UV^\top.\\] 

We proposed performing this step via a so-called “Newton-Schulz” iteration. The main idea underlying the technique is that odd matrix polynomials \\(p(X)\\) “commute” with the SVD. In other words, for an odd polynomial

\\[p(X) := a \cdot X + b \cdot XX^\top X + c \cdot XX^\top X X^\top X + \cdots,\\] 

applying \\(p\\) to the matrix \\(X\\) is equivalent to applying \\(p\\) directly to the singular values of \\(X\\) and then putting the singular vectors back together:

\\[p(X) = p(U \Sigma V^\top) = U p(\Sigma) V^\top.\\] 

To orthogonalize a matrix, we would like to set all the singular values to one. Since all the singular values are positive, we can think of this as applying the _sign function_ to the singular values. While the sign function is an odd function, it is unfortunately not a polynomial. However, we can produce low-order odd polynomials that converge to the sign function when iterated. A simple example [(Kovarik, 1970)](https://epubs.siam.org/doi/10.1137/0707031) is the cubic polynomial:

\\[p_3(\Sigma) := \frac{3}{2} \cdot \Sigma - \frac{1}{2} \cdot \Sigma \Sigma^\top \Sigma.\\] 

To visualize this cubic, we plot the scalar function \\(y = p_3(x)\\) on the left. And on the right, we plot the cubic composed with itself 5 times to obtain \\(y = p_3\circ p_3 \circ p_3 \circ p_3 \circ p_3(x)\\). Notice that the iterated cubic starts to resemble the sign function in the neighbourhood of the origin:

In fact, \\(p_3 \circ p_3 \circ p_3 \circ \cdots \circ p_3 (\Sigma)\\) will converge to \\(\mathrm{sign}(\Sigma)\\) so long as the initial singular values are normalized to be less than \\(\sqrt{3}\\). We call this a “Newton-Schulz iteration” following the terminology of [Nick Higham](https://convexoptimization.com/TOOLS/procrust94.pdf).

All that remains is to combine update rule \\((\S)\\) with a Newton-Schulz iteration, _et voilà_ —we have derived our version of Muon!

📗 _I worked out the idea of dualizing the gradient via Newton-Schulz in close collaboration with Tim Large. I wrote down the idea in Appendix A of my paper[Old optimizer, new norm: An anthology](https://arxiv.org/abs/2409.20325) with Laker Newhouse. We also came up with the idea of graphically tuning the Newton-Schulz coefficients to accelerate the convergence. Tuning the coefficients and sharing the results via [Desmos](https://www.desmos.com/) became an important practical and social aspect of the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt), with researchers from all over the world [sharing their Newton-Schulz coefficients](https://x.com/YouJiacheng/status/1893704552689303901)._ For further reading, I wrote up a page on Newton-Schulz for the [Modula docs](https://docs.modula.systems/algorithms/newton-schulz). 

## Payoff #1: Fast training with automatic learning rate transfer

Phew, that was a lot of work! But we are finally ready to see the payoff. The first payoff is that dualizing the gradient under the RMS-to-RMS operator norm leads to both fast and scalable training. The following plot shows that dualizing the gradient under the RMS-to-RMS norm leads to learning rate transfer across width _and_ a much better final loss than training with Adam.

Training MLPs on CIFAR. Dualized training is both faster than conventional training and leads to automatic learning rate transfer across width. SP stands for standard parameterization and μP stands for maximal update parameterization. Thanks to Laker Newhouse for running this experiment.

The reason that dualizing the gradient in the RMS-to-RMS operator norm leads to learning rate transfer across width is that the dualized updates encourage inequality \\((\star)\\) to hold tightly, meaning that the updates try to induce a controlled amount of RMS output change independent of width.

There was already a well-known technique for achieving learning rate transfer across width: the so-called [_maximal update parameterization_](https://proceedings.mlr.press/v139/yang21c.html), or μP for short. We have shown that the μP learning rate scaling is obtained automatically by dualizing the gradient in the “correct” norm. As such, I believe that μP and Muon are really two sides of the same coin.

📘 _We wrote down the general idea of using normalized updates to obtain learning rate transfer in my paper["On the Distance Between two Neural Networks and the Stability of Learning"](https://arxiv.org/abs/2002.03432) with Arash Vahdat, Yisong Yue and Ming-Yu Liu. The idea that dualizing linear layers under the RMS-to-RMS operator leads to both learning rate transfer and faster training is from my paper ["Modular Duality in Deep Learning"](https://arxiv.org/abs/2410.21265) with Laker Newhouse._

## Payoff #2: Simpler numerical properties

A more subtle payoff is that Muon has somewhat simpler numerical properties than other optimizers. To visualize this, I ran an experiment inspired by [Jesus et al. (2020)](https://arxiv.org/abs/2012.02550) where we watermark an initial weight matrix with the letter “a” and then track the erasure of the watermark as we train. This allows us to visually tell how much the weights move through training.

In the following plot, we show the final visibility of the watermark after training with both dualized and non-dualized updates over a range of different learning rates. As can be seen, not only does dualized training converge faster, but it also leads to faster erasure of the watermark.

Dualized training converges faster and erases the watermark faster. I wrote up a thorough explanation for this effect in the [Modula docs](https://docs.modula.systems/examples/weight-erasure).

I believe this experiment underscores how properly metrized and dualized deep learning can have an impact on the kinds of number systems and precision levels we use to represent and train neural networks.

This effect also has theoretical implications. Many researchers took the observation that the weight entries seem to hardly move in standard training as evidence that it was safe to study deep learning in a [linearized regime around the initialization](https://arxiv.org/abs/1902.06720). This is the so-called [neural tangent kernel (NTK) regime](https://arxiv.org/abs/1806.07572). But the weight erasure experiment shows that in dualized training the weights can move substantially from their initial values.

📕 _The weight erasure experiment is currently only written up in full in the[Modula docs](https://docs.modula.systems/examples/weight-erasure). We mention the effect verbally in the discussion section of my paper on [Modular Duality in Deep Learning](https://arxiv.org/abs/2410.21265) with Laker Newhouse._

## Related work

There have been a couple of papers from the past decade that also had the idea of orthogonalizing and dualizing the gradients in deep learning optimization. I highly recommend checking out the following two papers:

  * [Stochastic spectral descent (2015)](https://papers.nips.cc/paper_files/paper/2015/hash/f50a6c02a3fc5a3a5d4d9391f05f3efc-Abstract.html) by David Carlson, Edo Collins, Ya-Ping Hsieh, Lawrence Carin & Volkan Cevher.
  * [Duality structure gradient descent (2017)](https://arxiv.org/abs/1708.00523) by Thomas Flynn.



We had the idea for spectral norm dualization independently of these papers. That said, our main theoretical novelties in hindsight are to propose using the Newton-Schulz iteration to enable very fast orthogonalization on GPUs, and to propose using the RMS-to-RMS operator norm instead of the spectral norm, leading to learning rate transfer across width.

It is also important to credit the proponents and developers of the Shampoo optimizer. The kinds of numerical routines used inside Shampoo are what [made me realize back in August 2024](https://x.com/jxbz/status/1821610272454537459) that orthogonalization could be feasible on GPUs at scale. Check out the following papers:

  * [Scalable Second Order Optimization for Deep Learning (2020)](https://arxiv.org/abs/2002.09018) by Rohan Anil, Vineet Gupta, Tomer Koren, Kevin Regan & Yoram Singer.
  * [A Distributed Data-Parallel PyTorch Implementation of the Distributed Shampoo Optimizer for Training Neural Networks At-Scale (2023)](https://arxiv.org/abs/2309.06497) by Hao-Jun Michael Shi et al.



Finally, I must mention the AlgoPerf competition. It feels like it breathed fresh life into the field of deep learning optimization, and spurred me to [take a closer look at Shampoo](https://x.com/jxbz/status/1819846348130418706). Check out the two write-ups from the team:

  * [Benchmarking Neural Network Training Algorithms (2023)](https://arxiv.org/abs/2306.07179) by George Dahl et al.
  * [Accelerating neural network training: An analysis of the AlgoPerf competition (2025)](https://openreview.net/forum?id=CtM5xjRSfm) by Priya Kasimbeg et al.



If you are interested to find more papers on this topic, I am collating a reading list on the [Modula docs](https://docs.modula.systems/intro/reading-list). Let me know if I should add anything!

## Conclusion: The geometry of neural networks

To summarize, in this post:

  * we derived a version of Muon in four steps;
  * we showed the resulting method leads to scalable and fast training;
  * we showed the resulting method has novel numerical properties.



I want to finish the post by discussing what I see as the bigger picture here.

For a long time, neural networks felt to me like inscrutable beasts. A tangled web of complicated interacting effects: high-dimensional spaces, tensors, compositionality, stochasticity… You name it! The analytical tools we had at our disposal felt inadequate in the face of this complexity.

I am now feeling more optimistic that we can in fact disentangle this complicated web and formalize a neural network as a set of precise mathematical concepts with understood interactions. I see this as the long-term goal of the [Modula project](https://modula.systems/). I have been lucky to work with some of the best scientists and mathematicians in the world to get to this point.

Can we distentangle neural networks into precise mathematical concepts?

One of these important mathematical concepts is the idea of _geometry_. There is an old and deep connection between optimization and geometry, with different notions of distance leading to different optimization theories:

Different notions of distance lead to different optimization theories.

In Muon, we are exploiting the geometry of a matrix that acts as a linear operator between RMS-normed vector spaces. In particular, we build on a geometric connection between distance in weight space and distance in function space. We have already put significant work into extending this idea to general network architectures: starting with my work on [deep relative trust](https://arxiv.org/abs/2002.03432) and leading up to our most recent work on the [modular norm](https://arxiv.org/abs/2405.14813) and [modular duality](). I am excited to see where this work goes from here!

## Citing this blog post

To cite this blog post, you can use the following BibTeX entry:

Copied!
    
    
    @misc{bernstein2025deriving,
      author = {Jeremy Bernstein},
      title = {Deriving Muon},
      url = {https://jeremybernste.in/writing/deriving-muon},
      year = {2025}
    }
    

The official citation for the Muon optimizer is:

Copied!
    
    
    @misc{jordan2024muon,
      author = {Keller Jordan and Yuchen Jin and Vlado Boza and Jiacheng You and Franz Cesista and Laker Newhouse and Jeremy Bernstein},
      title = {Muon: An optimizer for hidden layers in neural networks},
      url = {https://kellerjordan.github.io/posts/muon/},
      year = {2024}
    }

Python code for Muon is available [here](https://github.com/KellerJordan/muon).

## Acknowledgements

I am grateful to Phillip Isola, Laker Newhouse, Isha Puri and Akarsh Kumar for helpful discussions and feedback on this blog post. I am extremely grateful to Phillip Isola for granting me the freedom to pursue this research. Thanks to Jyo Pari for doing the lego transformer photo shoot with me.

Please enable JavaScript to view the comments.
