## Word Representation -- Word Vector

### One-hot Vector 

encode no meaningful notion of **similarity or other relationship** (dot product = 0)

### Distributional Semantics 

A word’s meaning is given by the words that frequently appear close-by. When a word $ w $ appears in a text, its **context** is the set of words that appear nearby (within a fixed-size window). We use the many contexts of $ w $ to build up a representation of $ w $.

#### Co-occurrence Matrices

**Document-level:**
1. Determine a vocabulary $ \nu $
2. Make a matrix of size $ |\nu| \times |\nu| $ of zeros
3. Walk through a sequence of documents. For each document, for each word $ w $ in the document, add all the counts of the other words $ w' $ in the document to the row corresponding to $ w $ at the column corresponding to $ w' $
4. Normalize the rows by the sum

![co-ocurrence](img/co-ocurrence.png)

Shorter windows encode syntactic properties. Larger windows encode more semantic (topic-like) properties.

**Issues**:
1. Dimension is too high. -> Subsequent classification models have sparsity issues

> High-dimensional vectors tend to be unwieldy in today’s neural systems. Modern neural methods tend to operate on dense vectors.

**Solution**:

Dimensionality Reduction: Singular Value Decomposition of co-occurrence matrix

2. Raw counts of words end up over-emphasizing the importance of very common words like "the". 

**Solution**:

Taking the log token frequency ends up being much more useful.

#### Word2vec

The word2vec model represents each word in a fixed vocabulary as a low-dimensional (much smaller than vocabulary size) vector. We will build a dense vector for each word, chosen so that it is similar to vectors of words that appear in similar contexts, measuring similarity as the vector **dot (scalar) product**.

##### skipgram

Go through each position $ t $ in the text, which has a center word $ c $ and context (“outside”) words $ o $. Use the similarity of the word vectors for $ c $ and $ o $ to calculate the probability of $ o $ given $ c $ (or vice versa). Keep adjusting the word vectors to maximize this probability.

![word2vec](img/word2vec.png)

###### objective function

For each position $ t = 1, ..., T $, predict context words within a window of fixed size $ m $, given center word $ w_t $. Data likelihood:

$$
\text{Likelihood} = L(\theta) = \prod_{t=1}^{T} \prod_{\substack{-m \le j \le m \\ j \ne 0}} P(w_{t+j} \mid w_t; \theta)
$$

$ \theta $ is all variables to be optimized.

The objective function is the (average) negative log likelihood:

$$
J(\theta) = -\frac{1}{T} \log{L(\theta)} = -\frac{1}{T} \sum_{t=1}^{T} \sum_{\substack{-m \le j \le m \\ j \ne 0}} \log{P(w_{t+j} \mid w_t; \theta)}
$$

We want to minimize the objective function.

###### Question 1: How to calculate $ P(w_{t+j} \mid w_t; \theta) $

We will use two vectors per word $ w $:
- $ v_w $ when $ w $ is a center word
- $ u_w $ when $ w $ is a context word

These word vectors are subparts of the big vector of all parameters $ \theta $

Then for a center word $ c $ and a context word $ o $:

$$
P(o|c) = \frac{\exp(u_o^T v_c)}{\sum_{w \in \nu} \exp(u_w^T v_c)}
$$

This is the **Softmax** function.

###### Question 2: How to minimize the objective function

We use **gradient descend**.

$$
\theta_j^{new} = \theta_j^{old} - \alpha \frac{\partial}{\partial \theta_j^{old}} J(\theta)
$$

So we need to compute all vector gradients.

$$
\frac{\partial J(\theta)}{\partial v_c} = -\frac{1}{T} \sum_{t=1}^{T} \sum_{\substack{-m \le j \le m \\ j \ne 0}} \frac{\partial}{\partial v_c}\log{P(w_{t+j} \mid w_t; \theta)}
$$

$$
\begin{align*}
\frac{\partial}{\partial v_c} \log{P(w_{t+j} \mid w_t; \theta)} 
&= \frac{\partial}{\partial v_c} \log{\frac{\exp(u_o^T v_c)}{\sum_{w \in \nu} \exp(u_w^T v_c)}} \\
&= \frac{\partial}{\partial v_c} \log{\exp(u_o^T v_c)} - \frac{\partial}{\partial v_c} \log{\sum_{w \in \nu} \exp(u_w^T v_c)} \\
&= u_o - \frac{\partial}{\partial v_c} \log{\sum_{w \in \nu} \exp(u_w^T v_c)}
\end{align*}
$$

$$
\begin{align*}
\frac{\partial}{\partial v_c} \log{\sum_{w \in \nu} \exp(u_w^T v_c)}
&= \frac{1}{\sum_{w \in \nu} \exp(u_w^T v_c)} \frac{\partial}{\partial v_c} \sum_{w \in \nu} \exp(u_w^T v_c) \\
&= \frac{1}{\sum_{w \in \nu} \exp(u_w^T v_c)} \sum_{x \in \nu} \frac{\partial}{\partial v_c} \exp(u_x^T v_c) \\
&= \frac{1}{\sum_{w \in \nu} \exp(u_w^T v_c)} \sum_{w \in \nu} u_x \exp(u_x^T v_c) \\
&= \sum_{x \in \nu} \frac{\exp(u_x^T v_c)}{\sum_{w \in \nu} \exp(u_w^T v_c)} u_x \\
&= \sum_{x \in \nu} Softmax(u_x^T v_c) u_x \\
&= \sum_{x \in \nu} P(x|c) u_x
\end{align*}
$$

So,
$$
\begin{align*}
\frac{\partial}{\partial v_c} \log{P(w_{t+j} \mid w_t; \theta)} 
&= u_o - \sum_{x \in \nu} P(x|c) u_x \\
&= u_o - E[u_x] \\
&= "observed" - "expected"
\end{align*} 
$$

###### Why two vectors? 

Easier optimization. Average both at the end.

##### Skipgram-negative-sampling

$ \sum_{w \in \nu} \exp(u_w^T v_c) $ is computationally expensive.

**idea:** train binary logistic regressions to differentiate a true pair (center word and a word in its context window) versus several “noise” pairs (the center word paired with a random word)

We take K negative samples (using word probabilities). Maximize probability of real outside word; minimize probability of random words.

Sample with $ P(w) = \frac{U(w)^{\frac{3}{4}}}{Z} $, the unigram distribution $ U(w) $ raised to the $ \frac{3}{4} $ power. The power makes less frequent words be sampled a bit more often.

Objective function is
$$
\log{\sigma(u_o^T v_c)} + \sum_{l=1}^k [\log{\sigma(-u_l^T v_c)}]
$$

$ \sigma $ is the logistic function. $ u_l $ is drawn from a distribution over $ \nu $.

##### Continuous Bag of Words (CBOW)

Predict center word from (bag of) context words

### Evaluation Method

!!! 类型 Intrinsic vs. Extrinsic
    Intrinsic:
    - Evaluation on a specific/intermediate subtask (**Word Vector Analogies**, **Meaning similarity**)
    - Fast to compute
    - Helps to understand that system
    - Not clear if really helpful unless correlation to real task is established 

    Extrinsic:
    - Evaluation on a real task (**named entity recognition**)
    - Can take a long time to compute accuracy
    - Unclear if the subsystem is the problem or its interaction or other subsystems
    - If replacing exactly one subsystem with another improves accuracy

#### Hyperparameter Fine-tuning

- Performance increases with larger corpus sizes.
- Performance is lower for extremely low dimensional word vectors:
    Lower dimensional word vectors are not able to capture the different meanings of the different words in the corpus.
> Extremely high dimensional vectors:
    Intuitively, it would seem that these vectors would capture noise in the corpus that doesn’t allow generalization, i.e. resulting in high variance.

## Language Model

predict what word comes next

given a sequence of words $ x^{(1)}, x^{(2)}, ..., x^{(t)} $, compute the probability distribution of the next word $ x^{(t+1)} $: 

$$ 
P(x^{(t+1)} | x^{(t)}, ..., x^{(1)}) 
$$

where $ x^{(t+1)} $ can be any word in the vocabulary $ V = \{w_1, ..., w_{|V|}\} $

if we have some text $ x^{(1)}, ..., x^{(T)} $, then the probability of this text (according to the Language Model) is:

$$ 
\begin{align*}
P(x^{(1)}, ..., x^{(T)}) 
&= P(x^{(1)}) \times P(x^{(2)} | x^{(1)}) \times ... \times P(x^{(T)} | x^{(T-1)}, ..., x^{(1)}) \\ 
&= \prod_{t=1}^T P(x^{(t)} | x^{(t-1)}, ..., x^{(1)})
\end{align*}
$$

### n-gram Language Model

**Definition:** An n-gram is a chunk of n consecutive words

**Idea:** Collect statistics about how frequent different n-grams are and use these to predict next word

First we make a Markov assumption: $ x^{(t+1)} $ depends only on the preceding n-1 words.

$$ 
\begin{align*}
P(x^{(t+1)} | x^{(t)}, ..., x^{(1)}) 
&= P(x^{(t+1)} | x^{(t)}, ..., x^{(t-n+2)}) \\ 
&= \frac{P(x^{(t+1)}, x^{(t)}, ..., x^{(t-n+2)})}{P(x^{(t)}, ..., x^{(t-n+2)})} \\
&= \frac{\text{prob of a n-gram}}{\text{prob of a (n-1)-gram}} \\
&= \frac{count(x^{(t+1)}, x^{(t)}, ..., x^{(t-n+2)})}{count(x^{(t)}, ..., x^{(t-n+2)})}
\end{align*}
$$

By counting them in some large corpus of text, we get these n-gram and (n-1)-gram probabilities.

#### Sparsity Problems with n-gram Language Models

![sparsity_problem](img/sparsity_problem.png)

Increasing n makes sparsity problems worse. Typically, we can’t have n bigger than 5.

#### Storage Problems with n-gram Language Models

Storage: Need to store count for all n-grams you saw in the corpus.

Increasing n or increasing corpus increases model size.

### fixed-window neural Language Model

![nlm](img/nlm.png)

**Improvements over n-gram LM:**
- No sparsity problem
- Don’t need to store all observed n-grams

**Remaining problems:**
- Fixed window is too small. Enlarging window enlarges W. Window can never be large enough!
- $ x^{(1)} $ and $ x^{(2)} $ are multiplied by completely different weights in W. No symmetry in how the inputs are processed.

### Recurrent Neural Networks (RNN)

**Core idea:** Apply the same weights W repeatedly

![rnn](img/rnn.png)

**Advantages:**
- Can process any length input
- Computation for step t can (in theory) use information from many steps back
- Model size doesn’t increase for longer input context
- Same weights applied on every timestep, so there is symmetry in how inputs are processed.

**Disadvantages:**
- Recurrent computation is slow
- In practice, difficult to access information from many steps back

#### Training an RNN Language Model

- Get a big corpus of text which is a sequence of words $ x^{(1)}, ..., x^{(T)} $
- Feed into RNN-LM; compute output distribution $ \hat{y}^{(t)} $ for every step t.
- Loss function on step t is cross-entropy between predicted probability distribution $ \hat{y}^{(t)} $ and the true next word $ y^{(t)} $ (one-hot for $ x^{(t+1)} $)

$$
J^{(t)}(\theta) = CE(\mathbf{y}^{(t)}, \hat{\mathbf{y}}^{(t)}) = -\sum_{w \in V} \mathbf{y}_w^{(t)} \log \hat{\mathbf{y}}_w^{(t)} = -\log \hat{\mathbf{y}}_{x_{t+1}}^{(t)}
$$

**“Teacher forcing”**

However, computing loss and gradients across entire corpus at once is too expensive (memory-wise)! So we compute loss for a sentence (actually, a batch of sentences), compute gradients and update weights. Repeat on a new batch of sentences.

#### Backpropagation for RNNs

**Question:** What’s the derivative of $ J^{(t)}(\theta) $ w.r.t. the repeated weight matrix $ \mathbf{W}_h $?

**Answer:**
$$
\frac{\partial J^{(t)}}{\partial W_h} = \sum_{i=1}^{t} \frac{\partial J^{(t)}}{\partial W_h} |_{(i)}
$$

The gradient w.r.t. a repeated weight is the sum of the gradient w.r.t. each time it appears

#### Problems with RNNs: Vanishing and Exploding Gradients

##### Vanishing gradient

Consider the gradient of the loss $ J^{(i)}(\theta) $ on step i, with respect to the hidden state $ \mathbf{h}^{(j)} $ on some previous step j. Let $ l = i - j $

$$
\begin{align*}
\frac{\partial J^{(i)}(\theta)}{\partial h^{(j)}} &= \frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} \prod_{j < t \leq i} \frac{\partial h^{(t)}}{\partial h^{(t-1)}} \\
&= \frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} \prod_{j < t \leq i} W_h = \frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} W_h^l
\end{align*}
$$

Consider if the eigenvalues of $ W_h $ are all less than 1. We can write $ \frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} W_h^l $ using the eigenvectors of $ W_h $ as a basis:

$$
\frac{\partial J^{(i)}(\theta)}{\partial h^{(i)}} W_h^l = \sum_{i=1}^n c_i \lambda_i^l \mathbf{q}_i \approx 0
$$

$ \lambda_i^l $ approaches 0 as l grows, so gradient vanishes.

Gradient signal from far away is lost because it’s much smaller than gradient signal from close-by. So, model weights are updated only with respect to near effects, not long-term effects. The model is unable to predict long-distance dependencies at test time. It’s too difficult for the RNN to learn to preserve information over many timesteps.

##### Exploding gradient

If the gradient becomes too big, then the SGD update step becomes too big. This can cause bad updates: we take too large a step and reach a weird and bad parameter configuration (with large loss).

**Solution:**
**Gradient clipping:** if the norm of the gradient is greater than some threshold, scale it down before applying SGD update.

### Long Short-Term Memory RNNs (LSTMs)

On step t, there is a hidden state $ \mathbf{h}^{(t)} $ and a cell state $ \mathbf{c}^{(t)} $
- Both are vectors length n
- The cell stores long-term information
- The LSTM can read, erase, and write information from the cell

The selection of which information is erased/written/read is controlled by three corresponding gates (gates are calculated things whose values are probabilities)
- The gates are also vectors of length n
- On each timestep, each element of the gates can be open (1), closed (0), or somewhere in-between
- The gates are dynamic: their value is computed based on the current context

![lstm](img/lstm.png)

![lstm1](img/lstm1.png)

The LSTM architecture makes it much easier for an RNN to preserve information over many timesteps.

#### Bidirectional RNNs

On timestep t:
- Forward RNN: $ \overrightarrow{h}^{(t)} = \mathrm{RNN}_{\mathrm{FW}} (\overrightarrow{h}^{(t-1)}, x^{(t)}) $
- Backward RNN: $ \overleftarrow{h}^{(t)} = \mathrm{RNN}_{\mathrm{BW}} (\overleftarrow{h}^{(t+1)}, x^{(t)}) $
- Concatenated hidden states: $ h^{(t)} = [\overrightarrow{h}^{(t)}; \overleftarrow{h}^{(t)}] $

Bidirectional RNNs are only applicable if you have access to the entire input sequence. They are not applicable to Language Modeling, because in LM you only have left context available.

#### Multi-layer RNNs

![multi-layer_rnn](img/multi-layer_rnn.png)

Multi-layer or stacked RNNs allow a network to compute more complex representations – they work better than just have one layer of high-dimensional encodings!

#### TreeRNN

### Convolutional Neural Nets

**idea:** compute vectors for every possible word subsequence of a certain length

![cnn](img/cnn.png)

Single Layer CNN for Sentence Classification
1. Word vectors: $ x_i \in \mathbb{R}^k $; Sentence: $ x_{1:n} = x_1 \oplus x_2 \oplus ... \oplus x_n $ (vectors are concatenated)
2. Filter applied to concatenation of words in range: $ x_{i:i+j} $ (symmetric more common)
3. Convolutional filter $ w \in \mathbb{R}^{hk} $ applied to all possible windows $ {x_{1:h}, x_{2:h+1}, ..., x_{n-h+1:n}} $
   - Filter is done as a long vector over window of h words
   - Filter could be of size h = 2, 3, or 4 words
4. To compute feature (one channel) for CNN layer: $ c_i = f(w^T x_{i:i+h-1} + b) $. Result is a feature map: $ \mathbf{c} = [c_1, c_2, ..., c_{n-h+1}] \in \mathbb{R}^{n-h+1} $
5. Apply max pooling layer: $ \hat{c} = max{\mathbf{c}} $
6. Final feature vector: $ \mathbf{z} = [\hat{c}_1, ..., \hat{c}_m] $ (assuming m filters w)
7. Simple final softmax layer: $ y = softmax(Wz + b) $

### Evaluating Language Models

The standard evaluation metric for Language Models is perplexity.

$$
\mathrm{perplexity} = \prod_{t=1}^{T} (\frac{1}{P_{\mathrm{LM}} ({\boldsymbol{x}}^{(t+1)} \mid {\boldsymbol{x}}^{(t)}, \ldots, {\boldsymbol{x}}^{(1)})})^{1/T}
$$

This is equal to the exponential of the cross-entropy loss

$$
J(\theta) = \prod_{t=1}^{T} (\frac{1}{\hat{y}_{x_{t+1}}^{(t)}})^{1/T} = \exp(\frac{1}{T} \sum_{t=1}^{T} -\log{\hat{y}}_{x_{t+1}}^{(t)}) = \exp(J(\theta))
$$

Lower perplexity is better!

## Machine Translation

translate a sentence x from one language (the source language) to a sentence y in another language (the target language)

### sequence-to-sequence model

involves 2 RNNs: **encoder** and **decoder**

![seq2seq](img/seq2seq.png)

#### Training a Neural Machine Translation system

Get a big parallel corpus.

Seq2seq is optimized as a single system. Backpropagation operates “end-to-end”.

### Attention

**Problem:** Encoding of the source sentence needs to capture all information about the source sentence. Information bottleneck!

**Core idea:** on each step of the decoder, use direct connection to the encoder to focus on a particular part of the source sequence

- We have encoder hidden states $ h_1, \ldots, h_N \in \mathbb{R}^h $
- On timestep t, we have decoder hidden state $ s_t \in \mathbb{R}^h $
- We get the attention scores $ e^t $ for this step: 
$$
e^t = [s_t^T h_1, \ldots, s_t^T h_N ] \in \mathbb{R}^N 
$$
- We take softmax to get the attention distribution $ \alpha^t $ for this step (this is a probability distribution and sums to 1)
$$
\alpha^t = softmax(e^t) \in \mathbb{R}^N 
$$
- We use $ \alpha^t $ to take a weighted sum of the encoder hidden states to get the attention output $ a_t $
$$
a_t = \sum_{i=1}^N \alpha_i^t h_i \in \mathbb{R}^h 
$$
- Finally we concatenate the attention output $ a_t $ with the decoder hidden state $ s_t $ and proceed as in the non-attention seq2seq model
$$
[a_t; s_t] \in \mathbb{R}^{2h} 
$$

![attention](img/attention.png)

#### Attention variants

There are several ways you can compute $ e \in \mathbb{R}^N $ from $ h_1, \ldots, h_N \in \mathbb{R}^{d_1} $ and $ s \in \mathbb{R}^{d_2} $

- **Basic dot-product attention:** $ e_i = s^T h_i \in \mathbb{R} $
This assumes $ d_1 = d_2 $

![dot_product](img/dot_product.png)

- **Multiplicative attention:** $ e_i = s^T W h_i \in \mathbb{R} $
where $ W \in \mathbb{R}^{d_2 \times d_1} $ is a weight matrix. Perhaps better called “bilinear attention”

![multiplicative](img/multiplicative.png)

- **Reduced-rank Multiplicative attention:** $ e_i = s^T (U^T V) h_i = (U s)^T (V h_i) $
For low rank matrices $ U \in \mathbb{R}^{k \times d_2} $, $ V \in \mathbb{R}^{k \times d_1} $, $ k \ll d_1, d_2 $

![reduced_rank](img/reduced_rank.png)

- **Additive attention:** $ e_i = v^T \tanh{(W_1 h_i + W_2 s)} \in \mathbb{R} $
where $ W_1 \in \mathbb{R}^{d_3 \times d_1} $, $ W_2 \in \mathbb{R}^{d_3 \times d_2} $ are weight matrices and $ v \in \mathbb{R}^{d_3} $ is a weight vector.
$ d_3 $ (the attention dimensionality) is a hyperparameter.
“Additive” is a weird/bad name. It’s really using a feed-forward neural net layer.

**More general definition of attention:** Given a set of vector values, and a vector query, attention is a technique to compute a weighted sum of the values, dependent on the query. The weighted sum is a selective summary of the information contained in the values, where the query determines which values to focus on. Attention is a way to obtain a fixed-size representation of an arbitrary set of representations (the values), dependent on some other representation (the query).

### Transformer

#### Motivation

##### Linear Interaction Distance

RNNs are unrolled “left-to-right”. It encodes linear locality: a useful heuristic! Nearby words often affect each other’s meanings.

**Problem:** RNNs take O(sequence length) steps for distant word pairs to interact. Hard to learn long-distance dependencies (because gradient problems!)

##### Parallelizability

RNNs forward and backward passes have O(seq length) unparallelizable operations. Future RNN hidden states can’t be computed in full before past RNN hidden states have been computed. Particularly problematic as sequence length increases, as we can no longer batch many examples together due to memory limitations.

#### Self-Attention

1. For each word $ x_i $, calculate its <font color="blue">query</font>, <font color="green">key</font>, and <font color="red">value</font>
$$
q_i = Q x_i, k_i = K x_i, v_i = V x_i
$$
2. Calculate attention score between <font color="blue">query</font> and <font color="green">keys</font>
$$
e_{ij} = q_i \cdot k_j
$$
3. Take the softmax to normalize attention scores
$$
\alpha_{ij} = softmax(e_{ij})
$$
4. Take a weighted sum of <font color="red">values</font>
$$
Output_i = \sum_j \alpha_{ij} v_j
$$

![self_attention](img/self_attention.png)

**Vectorized formulation:**

1. With embeddings stacked in $ X \in \mathbb{R}^{n \times d} $, calculate <font color="blue">queries</font>, <font color="green">keys</font>, and <font color="red">values</font>
$$
XQ, XK, XV
$$
where $ Q, K, V \in \mathbb{R}^{d \times d} $
2. Calculate attention score $ E \in \mathbb{R}^{n \times n} $ between <font color="blue">query</font> and <font color="green">keys</font>
$$
E = (XQ)(XK)^T = X(Q K^T)X^T
$$
3. Take the softmax to normalize attention scores
$$
A = softmax(E)
$$
4. Take a weighted sum of <font color="red">values</font>
$$
Output = A XV = softmax((XQ)(XK)^T) XV
$$
where $ Output \in \mathbb{R}^{n \times d} $

![single_head](img/single_head.png)

##### Scaled Dot Product

the dot product tends to take on extreme values, as its variance scales with dimensionality d

$$
Output = softmax(\frac{(XQ)(XK)^T}{\sqrt{d}}) XV
$$

##### Multi-Headed Self-Attention

- Let $ Q_l, K_l, V_l \in \mathbb{R}^{d \times \frac{d}{h}} $, where h is the number of attention heads, 
and l ranges from 1 to h.
- Each attention head performs attention independently: 
$$
Output_l = softmax((X Q_l)(X K_l)^T) X V_l 
$$
where $ Output_l \in \mathbb{R}^{\frac{d}{h}} $
- Then the outputs of all the heads are combined
$$
Output = Y[Output_1; \ldots; Output_h] 
$$
where $ Y \in \mathbb{R}^{d \times d} $

Each head gets to “look” at different things, and construct value vectors differently.

In practice, multi-head self-attention is no more expensive than single-head due to the low-rankness of the transformations we apply.

When we perform multi-head self-attention in the matrix form, we first reshape XQ, XK and XV each into a matrix of shape $ \mathbb{R}^{n \times h \times \frac{d}{h}} $,  splitting the model dimensionality into two axes, for the number of heads and the number of dimensions per head. We can then transpose the matrices to $ \mathbb{R}^{h \times n \times \frac{d}{h}} $, the number of heads kind of like a batch axis. So, the total computation is the same as the single-head.

![multi_head](img/multi_head.png)

##### Masked Multi-Head Self-Attention

To use self-attention in decoders, we need to ensure we can’t peek at the future.

To enable parallelization, we mask out attention to future words by setting attention scores to $ -\infty $.

$$
e_{ij} = 
\begin{cases}
    q_i^T k_j, j < i \\
    -\infty, j \ge i
\end{cases}
$$

![mask](img/mask.png)

#### Feed Forward Layer

**Problem:** Since there are no element-wise non-linearities, self-attention is simply performing a re-averaging of the value vectors.

Apply a feedforward layer to the output of attention, providing non-linear activation (and additional expressive power).

$$
m_i = MLP(Output_i) = W_2 \cdot ReLU(W_1 \cdot Output_i + b_1) + b_2
$$

#### Positional Encodings

Since self-attention doesn’t build in order information, we need to encode the order of the sentence in the inputs.

Consider representing each sequence index as a vector $ p_i \in \mathbb{R}^d $

Easy to incorporate this info into our self-attention block: just add the $ p_i $ to our inputs!

$$
\tilde{x}_i = x_i + p_i
$$

#### Encoder-Decoder architecture

![transformer](img/transformer.png)

#### Cross-Attention

- Let $ h_1, \ldots, h_T \in \mathbb{R}^d $ be output vectors from the Transformer encoder; $ z_1, \ldots, z_T \in \mathbb{R}^d $ be input vectors from the Transformer decoder
- Then keys and values are drawn from the encoder (like a memory):
$$
k_i = K h_i, v_i = V h_i
$$
- And the queries are drawn from the decoder:
$$
q_i = Q z_i
$$

#### Drawbacks

##### Quadratic compute in self-attention

Computing all pairs of interactions means our computation grows quadratically with the sequence length!

## Pretraining

### Subword models

**Problem:** We assume a fixed vocab of tens of thousands of words, built from the training set. All novel words seen at test time are mapped to a single UNK.

**idea:** At training and testing time, each word is split into a sequence of known subwords.

Byte-pair encoding is a simple, effective strategy for defining a subword vocabulary.
1. Start with a vocabulary containing only characters and an “end-of-word” symbol.
2. Using a corpus of text, find the most common adjacent characters “a,b”; add “ab” as a subword.
3. Replace instances of the character pair with the new subword; repeat until desired vocab size.

Common words end up being a part of the subword vocabulary, while rarer words are split into (sometimes intuitive, sometimes not) components. In the worst case, words are split into as many subwords as they have characters.

### Model pretraining from word embeddings

#### Pretrained word embeddings

Start with pretrained word embeddings (no context!). Learn how to incorporate context in an LSTM or Transformer while training on the task.

**issues:** 
- The training data we have for our downstream task (like question answering) must be sufficient to teach all contextual aspects of language.
- Most of the parameters in our network are randomly initialized!

#### Pretraining whole models

In modern NLP, all (or almost all) parameters in NLP networks are initialized via pretraining. Pretraining methods hide parts of the input from the model, and train the model to reconstruct those parts.

### Pretraining / Finetuning Paradigm

Pretraining can improve NLP applications by serving as parameter initialization.

![pretrain_finetune](img/pretrain_finetune.png)

Pretraining provides parameters $ \hat{\theta} $ by approximating $ min_{\theta} L_{pretrain}(\theta) $ (The pretraining loss). Then, finetuning approximates $ min_{\theta} L_{finetune}(\theta) $, starting at $ \hat{\theta} $ (The finetuning loss). The pretraining may matter because stochastic gradient descent sticks (relatively) close to $ \hat{\theta} $ during finetuning. So, maybe the finetuning local minima near $ \hat{\theta} $ tend to generalize well!

### Pretraining for 3 types of architectures

#### Encoders

Gets bidirectional context – can condition on future!

**pretraining objective:** replace some fraction of words in the input with a special [MASK] token; predict these words. Only add loss terms from words that are “masked out.” If $ \tilde{x} $ is the masked version of x, we’re learning $ p_{\theta}(x \mid \tilde{x}) $. Called **Masked LM**.

![encoder](img/encoder.png)

##### BERT: Bidirectional Encoder Representations from Transformers

Predict a random 15% of (sub)word tokens.
- Replace input word with [MASK] 80% of the time
- Replace input word with a random token 10% of the time
- Leave input word unchanged 10% of the time (but still predict it!)

![BERT](img/BERT.png)

Doesn’t let the model get complacent and not build strong representations of non-masked words.

#### Encoder-Decoders

**span corruption:** Replace different-length spans from the input with unique placeholders; decode out the spans that were removed!

![encoder_decoder](img/encoder_decoder.png)

##### T5

#### Decoders

**pretraining objective:** language modeling

##### GPT: Generative Pretrained Transformer

**Zero-Shot learning:** the ability to do many tasks with no examples, and no gradient updates

**In-context learning:** also known as **few-shot learning**, specify a task by simply prepending examples of the task before your example

**Chain-of-thought prompting** 

**Drawback:**
- Limits to what you can fit in context
- Complex tasks will probably need gradient steps

## Post-training

Language models are not aligned with user intent.

### Instruction finetuning

Collect examples of (instruction, output) pairs across many tasks and finetune an LM

**Limitations:**
- Collecting demonstrations for so many tasks is expensive
- Mismatch between LM objective and human preferences

### Optimizing for human preferences

Let’s say we were training a language model on some task (e.g. summarization). For an instruction x and a LM sample y, imagine we had a way to obtain a human reward of that summary: $ R(x, y) \in \mathbb{R} $, higher is better. Now we want to maximize the expected reward of samples from our LM: $ \mathbb{E}_{\hat{y} \sim p_{\theta} (y \mid x)} [R(x, \hat{y})] $

**Problem:** human-in-the-loop is expensive!
**Solution:** instead of directly asking humans for preferences, model their preferences as a separate (NLP) problem! Train a $ RM_{\phi} (x, y) $ to predict human reward from an annotated dataset, then optimize for $ RM_{\phi} $ instead.

**Problem:** human judgments are noisy and miscalibrated!
**Solution:** instead of asking for direct ratings, ask for pairwise comparisons, which can be more reliable

Bradley-Terry paired comparison model:
$$
J_{RM}(\phi) = -\mathbb{E}_{(x, y^w, y^l) \sim D} [\log \sigma (RM_{\phi} (x, y^w) - RM_{\phi} (x, y^l))]
$$
where $ y^w $ is “winning” sample, $ y^l $ is “losing” sample; $ y^w $ should score higher than $ y^l $

#### Reinforcement Learning from Human Feedback (RLHF)

We have the following:
- A pretrained (possibly instruction-finetuned) LM $ p^{PT}(y \mid x) $
- A reward model $ RM_{\phi} (x, y) $ that produces scalar rewards for LM outputs, trained on a dataset of human comparisons

Now to do RLHF:
- Copy the model $ p^{RL}_{\theta} (y \mid x) $, with parameters $ \theta $ we would like to optimize
- We want to optimize: $ \mathbb{E}_{\hat{y} \sim p^{RL}_{\theta} (\hat{y} \mid x)} [RM_{\phi} (x, \hat{y})] $
- Because learned rewards are imperfect; this quantity can be imperfectly optimized. So we add a penalty for drifting too far from the initialization:
$$
\mathbb{E}_{\hat{y} \sim p_{\theta}^{RL} (\hat{y} \mid x)} [RM_{\phi} (x, \hat{y}) - \beta \log \left(\frac{p_{\theta}^{RL} (\hat{y} \mid x)}{p^{PT} (\hat{y} \mid x)} \right)]
$$
This penalty which prevents us from diverging too far from the pretrained model. In expectation, it is known as the Kullback-Leibler (KL) divergence between $ p_{\theta}^{RL} (\hat{y} \mid x) $ and $ p^{PT} (\hat{y} \mid x) $. Pay a price when $ p_{\theta}^{RL} (\hat{y} \mid x) > p^{PT} (\hat{y} \mid x) $.

#### Direct Preference Optimization (DPO)

Recall, we want to maximize the following objective:

$$
\mathbb{E}_{\hat{y} \sim p_{\theta}^{RL} (\hat{y} \mid x)} [RM (x, \hat{y}) - \beta \log \left(\frac{p_{\theta}^{RL} (\hat{y} \mid x)}{p^{PT} (\hat{y} \mid x)} \right)]
$$

There is a closed form solution to this:

$$
p^*(\hat{y} \mid x) = \frac{1}{Z(x)} p^{PT} (\hat{y} \mid x) \exp \left( \frac{1}{\beta} RM (x, \hat{y}) \right)
$$

Rearrange the terms:

$$
RM(x, \hat{y}) = \beta \log \frac{p^*(\hat{y} \mid x)}{p^{PT}(\hat{y} \mid x)} + \beta \log Z(x)
$$

This holds true for arbitrary LMs:

$$
RM_{\theta} (x, \hat{y}) = \beta \log \frac{p^{RL}_{\theta} (\hat{y} \mid x)}{p^{PT}(\hat{y} \mid x)} + \beta \log Z(x)
$$

Recall, how we fit the reward model $ RM_{\phi} (x, y) $:

$$
J_{RM}(\phi) = -\mathbb{E}_{(x, y^w, y^l) \sim D}[\log \sigma(RM_{\phi}(x, y^w) - RM_{\phi}(x, y^l))]
$$

Notice that we only need the difference between the rewards for $ y_w $ and $ y_l $. Simplify for $ RM_{\theta} (x, y) $:

$$
RM_{\theta}(x, y^w) - RM_{\theta}(x, y^l) = \beta \log \frac{p_{\theta}^{RL}(y^w | x)}{p^{PT}(y^w | x)} - \beta \log \frac{p_{\theta}^{RL}(y^l | x)}{p^{PT}(y^l | x)}
$$

The final DPO loss function is:

$$
J_{DPO}(\theta) = -\mathbb{E}_{(x, y^w, y^l) \sim D} \left[ \log \sigma \left( RM_\theta(x, y^w) - RM_\theta(x, y^l) \right) \right]
$$

We have a simple classification loss function that connects preference data to language model parameters directly!

#### Limitations of RL + Reward Modeling

- Reward hacking
- Human preferences are unreliable

## Benchmarking and Evaluation

### Close-ended evaluation

#### Close-ended tasks

- Limited number of potential answers
- Often one or just a few correct answers
- Enables automatic evaluation as in ML

Examples:
- Sentiment analysis: SST / IMDB / Yelp …
- Entailment: SNLI
- Name entity recognition: CoNLL-2003
- Part-of-Speech: PTB
- Coreference resolution: WSC
- Question Answering: Squad 2

#### Close-ended multi-task benchmark - superGLUE

Attempt to measure "general language capabilities", cover a number of different tasks.

#### challenges

- Choosing your metrics: accuracy / precision / recall / f1-score / ROC
- Aggregating across metrics or tasks
- Spurious correlation

![spurious](img/spurious.png)

### Open-ended evaluation

#### Open-ended tasks

- Long generations with too many possible correct answers to enumerate => can’t use standard ML metrics
- There are now better and worse answers (not just right and wrong)

Example:
- Summarization: CNN-DM / Gigaword
- Translation: WMT
- Instruction-following: Chatbot Arena / AlpacaEval / MT-Bench

#### Content Overlap Metrics

- Compute a score that indicates the lexical similarity between generated and gold-standard (human-written) text
- Fast and efficient
- N-gram overlap metrics (e.g., BLEU, ROUGE, METEOR, CIDEr, etc.)
- Not ideal but often still reported for translation and summarization
- n-gram overlap metrics have no concept of semantic relatedness!

#### Model-based Metrics

- Use learned representations of words and sentences to compute semantic similarity between generated and reference texts
- The embeddings are pretrained, distance metrics used to measure the similarity can be fixed

Examples:
- Vector Similarity
- BERTSCORE
- BLEURT

##### Reference-based evaluation

- Compare human written reference to model outputs
- Used to be ‘standard’ evaluation for most NLP tasks
- Reference-based measures are only as good as their references.

Examples: BLEU, ROUGE, BertScore etc.

##### Reference free evaluation

- Have a model give a score
- No human reference
- Was nonstandard – now becoming popular with GPT4

Examples: AlpacaEval, MT-Bench

#### Human Evalua1ons

Automatic metrics fall short of matching human decisions. Human evaluation is most important form of evaluation for text generation. Gold standard in developing new automatic metrics. New automated metrics must correlate well with human evaluations!

Ask humans to evaluate the quality of generated text overall or along some specific dimension:
- fluency
- coherence / consistency
- factuality and correctness
- commonsense
- style / formality 
- grammaticality
- redundancy

**Issues:**
- Slow
- Expensive
- Inter-annotator disagreement (esp. if subjective)
- Intra-annotator disagreement across time
- Not reproducible
- Precision not recall
- Biases/shortcuts if incentives not aligned (max $/hour)

### Evaluation of LLM

#### Perplexity

#### Massive Multitask Language Understanding (MMLU)

#### Side-by-side ratings

Current gold standard for evaluation of chat LLM

**Cost:**
- Human annotation takes large, community effort
- New models take a long time to benchmark
- Only notable models get benchmarked

#### use a LM evaluator

- Use a LM as a reference free evaluator
- Surprisingly high correlations with human

Common versions: AlpacaEval, MT-bench

**Issues:** Spurious correlations!
- Length 
- GPT-4 self bias

### Issues and challenges with evaluation

- Consistency
- Contamination and overfitting
- biases