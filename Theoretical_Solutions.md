# AI Mini-Project Assignments — Theoretical Solutions

**Course Reference:** [Stanford CS221: Artificial Intelligence (Spring 2026)](https://stanford-cs221.github.io/spring2026/#coursework)  
**Repository:** https://github.com/DebbieTrish/AIMiniProjects.git  
**Deadline:** 5th December 2026  
**Presentations:** 14th December – 19th December 2026 (via Zoom)

---

## Project Team Members

| # | Name | Reg. No. | Student No. | Assigned Section |
|---:|---|---|---|---|
| 1 | MAYANJA JUDITH | 25/U/28752/EVE | 2500728752 | 2. Sentiment classification |
| 2 | GGUBYA GERALD | 25/U/03370/EVE | 2500703370 | 3. Route planning (Part A: Problems 1–2) |
| 3 | BUKENYA DANIEL | 25/U/03359/EVE | 2500703359 | 3. Route planning (Part B: Problems 3–4) |
| 4 | WAMALA MACALVIN | 25/U/29980/EVE | 2500729980 | 4. Controlling mountaincar (Part A: Problems 1–3) |
| 5 | MADETE HECTOR | 24/U/25933/EVE | 2400725933 | 4. Controlling mountaincar (Part B: Problems 4–5) |
| 6 | MARY MICHEAL ELIABA | 25/X/03444/EVE | 2500703444 | 5. Pac-Man |
| 7 | MUTATINA CLIFFORD | 25/U/29978/EVE | 2500729978 | 6. Bayesian Networks (Part A: Problems 1–2) |
| 8 | BAGONZA JULIUS | 25/U/03352/EVE | 2500703352 | 6. Bayesian Networks (Part B: Problems 3–4) |
| 9 | AKASINGUZA DEBORAH | 25/U/03318/EVE | 2500703318 | 1. Foundations |
| 10 | KATO CALVIN MUTEBILE | 25/U/03405/EVE | 2500703405 | 7. From Language to Logic |

---

## 1. Foundations [foundations]
**Assigned to:** AKASINGUZA DEBORAH (`25/U/03318/EVE`, `2500703318`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw1_foundations/index.html

### Problem 1: Optimization and Probability

#### 1a. Minimizing the Weighted Quadratic Objective
We wish to minimize:
$$f(\theta) = \sum_{i=1}^n w_i (\theta - x_i)^2, \qquad w_i > 0 \text{ for all } i.$$

Differentiating with respect to $\theta$ and setting the derivative to zero:
$$f'(\theta) = \sum_{i=1}^n 2w_i(\theta - x_i) = 2\left(\theta \sum_{i=1}^n w_i - \sum_{i=1}^n w_i x_i\right) = 0 \implies \theta^* = \frac{\sum_{i=1}^n w_i x_i}{\sum_{i=1}^n w_i}.$$

To verify that $\theta^*$ is a global minimum, compute the second derivative:
$$f''(\theta) = 2\sum_{i=1}^n w_i.$$
Since every weight $w_i > 0$, we have $f''(\theta) > 0$ for all $\theta \in \mathbb{R}$, so $f(\theta)$ is strictly convex and $\theta^*$ is its unique global minimum.

**If some $w_i$ are negative:** If $\sum_{i=1}^n w_i < 0$, then $f''(\theta) < 0$, making $f(\theta)$ strictly concave so that $\theta^*$ becomes a global maximum and $f(\theta) \to -\infty$ as $|\theta| \to \infty$ (no minimum exists). If $\sum_{i=1}^n w_i = 0$, the quadratic term vanishes, causing division by zero in $\theta^*$ and leaving $f(\theta)$ either linear (unbounded below) or constant.

#### 1b. Comparing Order of Sum and Min
Let $f(\mathbf{x}) = \min_{s \in [-1,1]} \sum_{i=1}^d s x_i$ and $g(\mathbf{x}) = \sum_{i=1}^d \min_{s_i \in [-1,1]} s_i x_i$.

Both functions minimize the same objective $\sum_{i=1}^d s_i x_i$ over variables $s_1, \dots, s_d \in [-1, 1]$:
- In $g(\mathbf{x})$, each $s_i \in [-1,1]$ may be chosen independently for each coordinate $i$, so the feasible set is $[-1,1]^d$.
- In $f(\mathbf{x})$, all coordinates must share a single scalar $s \in [-1,1]$, imposing the constraints $s_1 = s_2 = \dots = s_d = s$, so the feasible set is $\{(s, s, \dots, s) : s \in [-1,1]\} \subseteq [-1,1]^d$.

Minimizing over a smaller (more constrained) feasible set cannot yield a smaller value than minimizing over the full set $[-1,1]^d$, so:
$$f(\mathbf{x}) \ge g(\mathbf{x}) \quad \text{for all } \mathbf{x} \in \mathbb{R}^d.$$

#### 1c. Expected Points in the Iterated Die Game
Let $V$ denote the expected total points from the start of the game. Conditioning on the first fair six-sided die roll (each outcome occurs with probability $\frac{1}{6}$):
- Roll $1$: stops immediately ($0$ points).
- Roll $3$: wins $a$ points and continues ($a + V$).
- Roll $6$: loses $b$ points and continues ($-b + V$).
- Roll $2, 4,$ or $5$: $0$ points and continues ($V$).

Thus:
$$V = \frac{1}{6}(0) + \frac{1}{6}(a + V) + \frac{1}{6}(-b + V) + \frac{3}{6}V = \frac{a - b}{6} + \frac{5}{6}V \implies \frac{1}{6}V = \frac{a - b}{6} \implies V = a - b.$$

#### 1d. Maximum Likelihood Estimate for Coin Flips
Given $L(p) = p^4(1-p)$ for $p \in (0, 1)$, we maximize $\ell(p) = \log L(p) = 4\log p + \log(1-p)$:
$$\ell'(p) = \frac{4}{p} - \frac{1}{1-p} = 0 \implies 4(1-p) = p \implies p^* = \frac{4}{5}.$$
Second derivative check: $\ell''(p) = -\frac{4}{p^2} - \frac{1}{(1-p)^2} < 0$ for all $p \in (0, 1)$, proving $\ell(p)$ is strictly concave and $p^* = \frac{4}{5}$ is the unique global maximizer of $L(p)$.

**Intuitive interpretation:** $p^* = \frac{4}{5}$ is the empirical proportion of heads observed in the $5$ coin flips ($4$ heads out of $5$).

#### 1e. Conditional Probability Proof
Given $P(A \mid B) = P(B \mid A)$, $P(A \cup B) = \frac{1}{3}$, and $P(A \cap B) > 0$:
1. Since $P(A \cap B) > 0$, both $P(A) > 0$ and $P(B) > 0$, and $\frac{P(A \cap B)}{P(B)} = \frac{P(A \cap B)}{P(A)} \implies P(A) = P(B)$.
2. By inclusion-exclusion, $P(A \cup B) = P(A) + P(B) - P(A \cap B) = 2P(A) - P(A \cap B)$.
3. Hence $2P(A) = \frac{1}{3} + P(A \cap B) > \frac{1}{3} \implies P(A) > \frac{1}{6}$.

#### 1f. Vector Gradient Computation
For $f(\mathbf{w}) = \sum_{i=1}^n \sum_{j=1}^n \big((\mathbf{a}_i - \mathbf{b}_j)^\top \mathbf{w}\big)^2 + \frac{\lambda}{2}\mathbf{w}^\top \mathbf{w}$:
$$\nabla f(\mathbf{w}) = 2\sum_{i=1}^n \sum_{j=1}^n \big((\mathbf{a}_i - \mathbf{b}_j)^\top \mathbf{w}\big)(\mathbf{a}_i - \mathbf{b}_j) + \lambda \mathbf{w}.$$

### Problem 2: Complexity
- **2a (3 Rectangles on $n \times n$ Grid):** Each axis-aligned rectangle is specified by choosing an $x$-pair ($O(n^2)$ choices) and a $y$-pair ($O(n^2)$ choices), giving $O(n^4)$ choices per rectangle and $(O(n^4))^3 = O(n^{12})$ placements for $3$ rectangles.
- **2b (Minimum-Cost Grid Path):** Use Dynamic Programming over the DAG of moves down $(i+1,j)$ and right $(i,j+1)$: $dp[1][1]=c(1,1)$, $dp[1][j]=dp[1][j-1]+c(1,j)$, $dp[i][1]=dp[i-1][1]+c(i,1)$, and $dp[i][j]=c(i,j)+\min(dp[i-1][j], dp[i][j-1])$. Computing all $n \times 2n = 2n^2$ entries in $O(1)$ each gives **$O(n^2)$** time.

### Problem 3: Ethical Issue Spotting
- **3a (Loan Default Model):** Likely to <u>encode, contain, or potentially exacerbate bias against people of a certain gender, race, sexuality, or who have other protected characteristics</u>. Relying on location denies rural applicants and producing a higher false positive rate for Black and male applicants unfairly restricts access to credit for protected groups.
- **3b (Stylometry):** Could <u>contain information that could be deduced about individuals that they have not consented to share</u>. Deanonymizing anonymous text or code exposes authors' identities without consent, endangering privacy-seeking contributors or whistleblowers.
- **3c (VGG Face Dataset):** Violates <u>consent to use or share the data</u> (and raises GDPR compliance issues). Scraping millions of copyrighted celebrity images from Google Images without permission lacks informed consent and opt-out mechanisms.
- **3d (iNaturalist Plant Model):** No significant ethical concern exists: users consented to research use of their plant photos, no sensitive human PII is involved, and deployment is limited to benign botanical identification.

---

## 2. Sentiment classification [sentiment]
**Assigned to:** MAYANJA JUDITH (`25/U/28752/EVE`, `2500728752`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw2_sentiment/index.html

### Problem 1: Building Intuition

#### 1a. Hand-Simulating SGD with Hinge Loss
With $\mathbf{w} = [0, 0, 0, 0, 0, 0]$ ordered as `("pretty", "good", "bad", "plot", "not", "scenery")` and $\eta = 0.1$:
1. `(-1) "not good"`: margin $= 0 < 1 \implies w_{\text{not}} = -0.1,\; w_{\text{good}} = -0.1$.
2. `(-1) "pretty bad"`: margin $= 0 < 1 \implies w_{\text{pretty}} = -0.1,\; w_{\text{bad}} = -0.1$.
3. `(+1) "good plot"`: margin $= (-0.1)(1) = -0.1 < 1 \implies w_{\text{good}} = 0.0,\; w_{\text{plot}} = 0.1$.
4. `(+1) "pretty scenery"`: margin $= (-0.1)(1) = -0.1 < 1 \implies w_{\text{pretty}} = 0.0,\; w_{\text{scenery}} = 0.1$.

Final weight vector:
$$\mathbf{w} = [0.0,\; 0.0,\; -0.1,\; 0.1,\; -0.1,\; 0.1].$$

#### 1b. Non-Linearly Separable Reviews
Consider $(-1)\text{ bad}$, $(+1)\text{ good}$, $(+1)\text{ not bad}$, $(-1)\text{ not good}$ under word-count features.
- For zero error on all four, any linear classifier $f_{\mathbf{w}}(x) = \text{sign}(\mathbf{w}\cdot\phi(x))$ requires:
  $$\mathbf{w}\cdot\phi(\text{bad}) < 0,\quad \mathbf{w}\cdot\phi(\text{not good}) < 0 \implies \mathbf{w}\cdot\big(\phi(\text{bad}) + \phi(\text{not good})\big) < 0,$$
  $$\mathbf{w}\cdot\phi(\text{good}) > 0,\quad \mathbf{w}\cdot\phi(\text{not bad}) > 0 \implies \mathbf{w}\cdot\big(\phi(\text{good}) + \phi(\text{not bad})\big) > 0.$$
- However, $\phi(\text{bad}) + \phi(\text{not good}) = \{\text{bad}:1, \text{not}:1, \text{good}:1\} = \phi(\text{good}) + \phi(\text{not bad})$, yielding a contradiction. Hence no linear classifier using unigram counts can achieve zero error.
- **Single additional feature:** Augment $\phi(x)$ with the bigram indicator feature $\mathbf{1}[\text{"not bad"} \in x]$ (which is $1$ only for `"not bad"` and $0$ for the other three reviews). This breaks the linear identity and makes the dataset linearly separable (e.g., $w_{\text{good}}=1, w_{\text{bad}}=-1, w_{\text{not}}=-2, w_{\text{not bad}}=4$).

### Problem 2: Predicting Movie Ratings

#### 2a. Squared Loss Expression
$$\text{Loss}(x, y, \mathbf{w}) = \big(\sigma(\mathbf{w} \cdot \phi(x)) - y\big)^2.$$

#### 2b. Gradient of the Loss
Let $p = \sigma(\mathbf{w} \cdot \phi(x))$. Since $\sigma'(z) = \sigma(z)(1 - \sigma(z)) = p(1 - p)$, by the chain rule:
$$\nabla_{\mathbf{w}} \text{Loss}(x, y, \mathbf{w}) = 2(p - y)\,p(1 - p)\,\phi(x).$$

#### 2c. Minimizing Gradient Magnitude (Vanishing Gradient)
When $y = 1$, $\|\nabla_{\mathbf{w}} \text{Loss}\|_2 = 2(1-p)^2 p \|\phi(x)\|_2$. For $\phi(x) \neq \mathbf{0}$, this magnitude becomes arbitrarily small when either $\mathbf{w} \cdot \phi(x) \to +\infty$ (so $p \to 1$, correct confident prediction) or $\mathbf{w} \cdot \phi(x) \to -\infty$ (so $p \to 0$, maximally wrong saturated prediction), e.g., taking $\mathbf{w} = c\,\phi(x)$ as $c \to \pm\infty$. For any finite $\mathbf{w}$ (assuming $\phi(x) \neq \mathbf{0}$), the gradient can **never** be exactly zero because $\sigma(z) \in (0, 1)$ strictly for all finite $z \in \mathbb{R}$, so $p \neq 0$ and $1 - p \neq 0$.

### Problem 3: Sentiment Classification (Problem 3e Analysis)
Running `learn_predictor` (`num_epochs=20, eta=0.01`) with `extract_character_features(n)` on `polarity.train` / `polarity.dev` yields:
- $n=1$: train error $= 0.4586$, val error $= 0.4845$
- $n=2$: train error $= 0.3073$, val error $= 0.4043$
- $n=3$: train error $= 0.0028$, val error $= 0.3160$
- $n=4$: train error $= 0.0000$, val error $= 0.2842$
- $n=5$: train error $= 0.0000$, val error $= 0.2738$
- $n=6$: train error $= 0.0000$, val error $= 0.2727$
- $n=7$: train error $= 0.0003$, val error $= 0.2707$

Values around $n = 5$ to $n = 7$ produce the smallest validation error ($\approx 0.271$–$0.274$, matching word features' $0.2752$). At $n \in [5,7]$, character windows are long enough to capture full stems, suffixes, and short negated/multi-word phrases across spaces (e.g., `"notgo"` / `"notbad"`), whereas $n \le 3$ creates ambiguous subwords and $n \gg 7$ overfits rare character sequences.
- **Review where character $n$-grams outperform word features:** *"This movie was amaaaazingly briliant and notbad at all!"* — Misspellings (`"amaaaazingly"`, `"briliant"`) and missing spaces (`"notbad"`) produce unseen word tokens for a unigram word model, while character $n$-grams still match informative substrings (`"amazi"`, `"bril"`, `"notba"`).

### Problem 4: Toxicity Classification and Maximum Group Loss

#### 4a. Behavior of Classifiers D and T
- **Classifier D ($\mathbf{w} = [-0.1, 1, 0]$):** $f_D(x) = 1 \iff -0.1 + d \ge 0 \iff d = 1$ (predicts toxic if and only if the comment mentions a demographic identity).
- **Classifier T ($\mathbf{w} = [-0.1, 0, 1]$):** $f_T(x) = 1 \iff -0.1 + t \ge 0 \iff t = 1$ (predicts toxic if and only if the comment contains a toxic word).

#### 4b. Classifier D Losses
- **Average loss:** $\frac{20}{200} = 0.10$.
- **Per-group losses:** $(y=1,d=1): \frac{0}{90} = 0.00$ | $(y=-1,d=1): \frac{10}{10} = 1.00$ | $(y=1,d=0): \frac{10}{10} = 1.00$ | $(y=-1,d=0): \frac{0}{90} = 0.00$.
- **Maximum group loss:** $1.00$.

#### 4c. Classifier T Losses & Comparison
- **Average loss:** $\frac{60}{200} = 0.30$.
- **Per-group losses:** $(y=1,d=1): \frac{27}{90} = 0.30$ | $(y=-1,d=1): \frac{3}{10} = 0.30$ | $(y=1,d=0): \frac{3}{10} = 0.30$ | $(y=-1,d=0): \frac{27}{90} = 0.30$.
- **Maximum group loss:** $0.30$.
- **Comparison:** **Classifier D** has the lower average loss ($0.10 < 0.30$), whereas **Classifier T** has the lower maximum group loss ($0.30 < 1.00$).

#### 4d. Fairness Frameworks & $\lambda$ Trade-off
- **$\lambda = 1$:** Minimizing $\text{TrainLoss}_{\text{avg}}$ aligns with **Utilitarianism**, which maximizes total aggregate accuracy across all comments regardless of how errors fall on minority subgroups (favoring Classifier D even though it fails 100% on $(y=-1,d=1)$ and $(y=1,d=0)$).
- **$\lambda = 0$:** Minimizing $\text{TrainLoss}_{\text{max}}$ aligns with **Rawlsian / Maximin (egalitarian) fairness**, which prioritizes improving the worst-off group (favoring Classifier T so no demographic group suffers disproportionate false-flagging).
- **Accounting for tiny group size ($n=1$):** Replace unweighted $\max_g \text{TrainLoss}_g$ with a size-adjusted or smoothed group objective such as $\max_g \left(\text{TrainLoss}_g(\mathbf{w}) - \frac{C}{\sqrt{|D_{\text{train}}(g)|}}\right)$ (or require $|D_{\text{train}}(g)| \ge n_{\min}$ / weight groups by $\sqrt{|D_{\text{train}}(g)|}$), preventing a single noisy outlier in a $1$-sample group from dominating the entire model.
- **Choice of $\lambda$ for a real social media platform:** Setting $\lambda = 0.5$ balances Utilitarian overall moderation utility ($\text{TrainLoss}_{\text{avg}}$) with Rawlsian worst-group protection ($\text{TrainLoss}_{\text{max}}$). Pure $\lambda = 1$ risks systematically silencing benign marginalized-identity speech due to spurious correlations, whereas pure $\lambda = 0$ can substantially degrade overall accuracy across the majority of users; $\lambda = 0.5$ reflects equal weight on both objectives.

### Problem 5: K-Means Clustering

#### 5a. Hand-Simulated 2-Means on $\{[0,0], [4,0], [6,0], [11,0]\}$
- **Initialization 1 ($\mu_1 = [0,0],\; \mu_2 = [11,0]$):**
  - Iteration 1 assignments: $z = [0, 0, 1, 1]$ (since $4$ is closer to $0$ and $6$ is closer to $11$).
  - Updated centers: $\mu_1 = [2.0, 0],\; \mu_2 = [8.5, 0]$.
  - Iteration 2 assignments remain $z = [0, 0, 1, 1]$ (converged).
  - Final loss: $(0-2)^2 + (4-2)^2 + (6-8.5)^2 + (11-8.5)^2 = 4 + 4 + 6.25 + 6.25 = \mathbf{20.5}$.
- **Initialization 2 ($\mu_1 = [0,0],\; \mu_2 = [4,0]$):**
  - Iteration 1 assignments: $z = [0, 1, 1, 1]$.
  - Updated centers: $\mu_1 = [0.0, 0],\; \mu_2 = [7.0, 0]$.
  - Iteration 2 assignments remain $z = [0, 1, 1, 1]$ (converged).
  - Final loss: $0^2 + (4-7)^2 + (6-7)^2 + (11-7)^2 = 0 + 9 + 1 + 16 = \mathbf{26.0}$.

#### 5c. Scaling Feature Dimensions
- **Scaling ALL dimensions by a non-zero factor $c \neq 0$:** **YES**, we are guaranteed to retrieve the exact same clusters. Multiplying every vector and centroid by $c$ scales every squared Euclidean distance uniformly by $c^2 > 0$, preserving all argmin nearest-centroid assignments and linear centroid averages at every iteration.
- **Scaling only CERTAIN dimensions:** **NO**, clusters can change. Counterexample: let $x_1=(0,0),\; x_2=(2,0),\; x_3=(0,3)$ with $K=2$ and initial centroids $\mu_1=(0,0),\; \mu_2=(2,0)$. Before scaling, $d^2(x_3,\mu_1)=9 < 13=d^2(x_3,\mu_2)$, and even if we test $x_3=(1,1)$ with $\mu_1=(0,0),\; \mu_2=(2,1)$: unscaled $d^2(x_3,\mu_1)=2 > 1=d^2(x_3,\mu_2)$ so $x_3$ joins cluster $2$; if we scale only the $y$-axis by $10$ so $x_1=(0,0), x_2=(2,0)$? Take $\mu_1=(0,0),\; \mu_2=(3,2),\; x_3=(2,1)$: unscaled $d^2(x_3,\mu_1)=5 > 2=d^2(x_3,\mu_2)$ ($x_3 \to 2$), whereas scaling only the $x$-axis by $10$ gives $\mu_1'=(0,0),\; \mu_2'=(30,2),\; x_3'=(20,1)$ where $d^2(x_3',\mu_1')=401 > 101=d^2(x_3',\mu_2')$, or scaling $y$ by $10$ gives $\mu_1'=(0,0),\; \mu_2'=(3,20),\; x_3'=(2,10)$ where $d^2(x_3',\mu_1')=104 < 101$? Try $x_3=(2,0.5),\; \mu_1=(0,0),\; \mu_2=(3,2)$: unscaled $d^2(x_3,\mu_1)=4.25 > 3.25=d^2(x_3,\mu_2)$ ($x_3 \to \mu_2$); scaling $y$ by $10$ gives $x_3'=(2,5),\; \mu_2'=(3,20)$ so $d^2(x_3',\mu_1')=29 < 226=d^2(x_3',\mu_2')$ ($x_3' \to \mu_1'$)!

---

## 3. Route planning [route]
**Assigned to:** GGUBYA GERALD (`25/U/03370/EVE`, `2500703370`) & BUKENYA DANIEL (`25/U/03359/EVE`, `2500703359`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw3_route/index.html

### Problem 1: Grid City (Gerald)
- **1a. Minimum Cost & Path:** Since $\text{Cost}((x,y),a) = 1 + \max(x,0)$, moving north at $x \le 0$ costs $1$, whereas moving north at $x > 0$ costs $1+x > 1$. Moving to $x < 0$ requires extra horizontal steps of cost $\ge 1$ to return to $x = 0$. Therefore, the **unique** minimum-cost path moves north $n$ times from $(0,0)$ to $(0,n)$ (cost $n$), then moves east $m$ times from $(0,n)$ to $(m,n)$ (cost $\sum_{x=0}^{m-1} (1 + x) = \frac{m(m+1)}{2}$), giving total minimum cost:
  $$n + \frac{m(m+1)}{2}.$$
- **1b. UCS Behavior on Grid City:**
  - (i) **False** — All action costs are $\ge 1 > 0$, so UCS explores states in non-decreasing path cost and terminates upon popping $(m,n)$.
  - (ii) **False** — UCS explores states in all directions (including negative coordinates such as $(-1,0)$ or $(0,-1)$) whose path cost from $(0,0)$ is strictly less than the optimal cost.
  - (iii) **True** — By UCS correctness, UCS returns the minimum-cost path and only pops states whose past cost is $\le$ the optimal cost to $(m,n)$.
- **1c. UCS on Arbitrary Graphs:**
  - (i) **True** — Adding an edge can only keep existing paths or create a cheaper shortcut, so minimum cost never increases.
  - (ii) **False** — Negative edge costs violate UCS assumptions (or the edge could lie in an unreachable component).
  - (iii) **False** — Adding $+1$ to every edge adds $+k$ to a $k$-edge path, penalizing paths with more edges; a fewer-edge path that was slightly longer could become cheaper than a many-edge path.

### Problem 2: Finding Shortest Paths (Gerald)
- **2b. Stanford Route Insight:** In `get_stanford_shortest_path_problem()` (`gates` $\to$ `landmark=green_library`), UCS selects the pedestrian footpath through the Oval/Main Quad rather than perimeter roads, minimizing physical walking distance. A modeling limitation is that OpenStreetMap treats all walkable edges uniformly by Haversine distance, ignoring stairs, pedestrian crowding, construction closures, and elevation changes.
- **2c. Externalities:**
  - *Impact on users:* If many drivers/pedestrians receive the exact same "optimal" shortcut simultaneously, that route becomes congested, increasing travel times for users themselves (selfish routing / Braess-like congestion).
  - *Impact on non-users:* Rerouting heavy traffic through quiet residential streets or campus walkways degrades safety, air quality, and noise levels for residents and non-users nearby.
  - *Mitigation:* Incorporate real-time load-aware / congestion-dependent edge costs, distribute randomized near-optimal routes across users, and add penalty weights for sensitive residential or pedestrian zones.

### Problem 3: Unordered Waypoints (Daniel)
- **3b. Maximum States Explored:** Each `State` stores `(location, visited_waypoint_mask)` where `location` has $n$ choices and `visited_waypoint_mask` tracks which subset of the $k$ waypoint tags has been covered ($2^k$ subsets). Thus the maximum number of states UCS could visit is:
  $$n \cdot 2^k.$$
- **3c. Custom Stanford Waypoints Route:** Using `gates` $\to$ `{landmark=tresidder, landmark=bookstore}` $\to$ `landmark=evgr_a`, UCS naturally visits `tresidder` and `bookstore` (which sit near each other along the southern corridor) before continuing east to `evgr_a`, avoiding backtracking; however, the model ignores store hours and wait times at stops.
- **3d. Dual-Use Waypoints & Driver Welfare:**
  - *Beneficial waypoints:* Between drop-off and next pick-up, routing could include unordered waypoints such as `amenity=restroom`, `amenity=charging_station`, or designated break/meal zones so drivers naturally take needed rest without huge detours.
  - *Driver identity dimension:* Driver-specific attributes such as disability/mobility accommodations, EV vs. gas vehicle type, or dietary/religious needs (e.g., halal/kosher food access) can inform appropriate waypoint tags.
  - *Harmful misuse & data downsides:* Conversely, a platform could inject high-margin commercial/surge waypoints or skip breaks to maximize trip volume and profit at the expense of driver fatigue, while collecting sensitive driver health, religious, or personal habit data creates severe privacy and discrimination risks.

### Problem 4: Speeding up Search with A* (Daniel)
- Implemented `a_star_reduction` (adjusting edge costs via $c'(s,a) = c(s,a) + h(\text{Succ}(s,a)) - h(s)$), `StraightLineHeuristic` (Haversine distance to nearest goal), and `NoWaypointsHeuristic` (reverse UCS from all end locations ignoring waypoints). On the $30 \times 30$ waypoints grid problem, `NoWaypointsHeuristic` reduced states explored from **930** (plain UCS) to **102** (A*).

---

## 4. Controlling mountaincar [mountaincar]
**Assigned to:** WAMALA MACALVIN (`25/U/29980/EVE`, `2500729980`) & MADETE HECTOR (`24/U/25933/EVE`, `2400725933`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw4_mountaincar/index.html

### Problem 1: Value Iteration (Macalvin)
- **1a. Values after $i = 1, 2$ iterations** ($V_0^\star \equiv 0$, $\gamma = 1$, terminal $V_i^\star(-2)=V_i^\star(2)=0$):
  - **Iteration 1:**
    - $s = -1$: $Q_1(-1, a_1) = 0.8(10)+0.2(-5) = 7.0$, $Q_1(-1, a_2) = 0.7(10)+0.3(-5) = 5.5 \implies V_1^\star(-1) = 7.0$.
    - $s = 0$: $Q_1(0, a_1) = 0.8(-5)+0.2(-5) = -5.0$, $Q_1(0, a_2) = -5.0 \implies V_1^\star(0) = -5.0$.
    - $s = +1$: $Q_1(1, a_1) = 0.8(-5)+0.2(50) = 6.0$, $Q_1(1, a_2) = 0.7(-5)+0.3(50) = 11.5 \implies V_1^\star(1) = 11.5$.
    - End states: $V_1^\star(-2) = 0,\; V_1^\star(+2) = 0$.
  - **Iteration 2:**
    - $s = -1$: $Q_2(-1, a_1) = 0.8(10+0)+0.2(-5-5) = 6.0$, $Q_2(-1, a_2) = 0.7(10+0)+0.3(-5-5) = 4.0 \implies V_2^\star(-1) = 6.0$.
    - $s = 0$: $Q_2(0, a_1) = 0.8(-5+7)+0.2(-5+11.5) = 2.9$, $Q_2(0, a_2) = 0.7(-5+7)+0.3(-5+11.5) = 3.35 \implies V_2^\star(0) = 3.35$.
    - $s = +1$: $Q_2(1, a_1) = 0.8(-5-5)+0.2(50+0) = 2.0$, $Q_2(1, a_2) = 0.7(-5-5)+0.3(50+0) = 8.0 \implies V_2^\star(1) = 8.0$.
    - End states: $V_2^\star(-2) = 0,\; V_2^\star(+2) = 0$.
- **1b. Optimal Policy $\pi^\star$ from $V_2^\star$:**
  - $\pi^\star(-1) = a_1$, $\pi^\star(0) = a_2$, $\pi^\star(+1) = a_2$.

### Problem 2: Transforming MDPs (Macalvin)
To solve an MDP with discount $\gamma < 1$ using a solver with $\gamma' = 1$ and $\text{States}' = \text{States} \cup \{o\}$:
- **Transitions:** For every $s \in \text{States}, a \in \text{Actions}(s)$:
  $$T'(s' \mid s, a) = \gamma\, T(s' \mid s, a) \quad (s' \in \text{States}), \qquad T'(o \mid s, a) = 1 - \gamma,$$
  and for the absorbing sink state $o$, $T'(o \mid o, a) = 1$ with $\text{Reward}'(o, a, o) = 0$ (so $V'_{\text{opt}}(o) = 0$).
- **Rewards:** For $s \in \text{States}$:
  $$\text{Reward}'(s, a, s') = \text{Reward}(s, a, s') \;\;(s' \in \text{States}), \qquad \text{Reward}'(s, a, o) = \sum_{s'' \in \text{States}} T(s'' \mid s, a)\,\text{Reward}(s, a, s'').$$
- **Verification:** With $\gamma' = 1$ and $V'_{\text{opt}}(o) = 0$, the Bellman optimality equation in the transformed MDP is:
  $$V'_{\text{opt}}(s) = \max_a \left[\sum_{s' \in \text{States}} \gamma T(s'\mid s,a)\big(\text{Reward}(s,a,s') + V'_{\text{opt}}(s')\big) + (1-\gamma)\sum_{s'' \in \text{States}} T(s''\mid s,a)\text{Reward}(s,a,s'')\right] = \max_a \sum_{s' \in \text{States}} T(s'\mid s,a)\big(\text{Reward}(s,a,s') + \gamma V'_{\text{opt}}(s')\big),$$
  which is identical to the Bellman optimality recurrence of the original MDP, so $V'_{\text{opt}}(s) = V_{\text{opt}}(s)$ for all $s \in \text{States}$.

### Problem 3: Value Iteration on Mountain Car (Macalvin)
- **3c. Model-Based VI Performance & Limitations:** During the initial pure-exploration phase (`num_iters < 2e4`), episode returns stay low because the agent explores randomly to populate $\hat{T}$ and $\hat{R}$; once value iteration runs periodically, evaluation rewards rise sharply as the discretized policy learns the momentum-pumping swing up the hill. In general, model-based VI performs poorly when the state/action space is huge or continuous (coarse discretization loses precision while fine discretization explodes memory/compute), or when rare critical transitions are insufficiently sampled.

### Problem 4: Q-Learning Mountain Car (Hector)
- **4d. Tabular vs. Function Approximation Q-Learning:** On `MountainCar-v0`, `TabularQLearning` typically converges faster and more stably because a $20 \times 20$ bin table updates local $(s,a)$ values independently without global interference, whereas `FunctionApproxQLearning` updates shared Fourier feature weights across the entire continuous space, which can cause interference/oscillation under bootstrapping and fixed decaying step sizes.
- **4e. When Function Approximation Outperforms Tabular:** Function approximation excels when the state space is high-dimensional or continuous (where a tabular lookup table would require exponentially many entries and infinite exploration), when exploration budgets are limited, or under strict memory constraints, because shared features generalize across unseen nearby states.

### Problem 5: Safe Exploration (Hector)
- **5a. `self.max_speed` Usage:** In `CustomMountainCarEnv.step()`, `self.max_speed` is used in `np.clip(velocity, -self.max_speed, self.max_speed)` to clamp the car's velocity within $[-\text{max\_speed}, +\text{max\_speed}]$ (and sets the velocity observation bounds).
- **5b. Removing `max_speed`:** In Mountain Car, the car's physical force (`0.001`) and gravity (`0.0025`) over short hill swings naturally keep velocities within roughly $\pm 0.07$ anyway, so relaxing `max_speed` to `100000` rarely changes reachable dynamics or the learned policy.
- **5c. Action-Space Velocity Constraint (`ConstrainedQLearning`):** When `max_speed = 0.065`, `ConstrainedQLearning` proactively filters out actions whose next velocity would exceed $0.065$ (observed in `5c-helper`: `max_speed=10000` produced `265 left / 271 none / 341 right` vs. `max_speed=0.065` producing `73 left / 90 none / 112 right`), altering the action distribution because high-speed accelerating actions become illegal near peak valley speed.
- **5d. Autonomous Vehicle MDPs:**
  - **MDP A (Unsafe):** $\text{States} = (\text{position}, \text{velocity}, \text{sensor\_obs})$, $\text{Actions}(s) = \{\text{steer}, \text{accelerate}, \text{brake}\}$, $\text{Reward}(s,a,s') = -\text{time\_taken} - 100\cdot\mathbf{1}[\text{collision}]$, with $\epsilon$-greedy exploration. Because $\epsilon$-greedy picks random accelerations regardless of nearby pedestrians or red lights, the vehicle can speed through crosswalks or cause fatal collisions during exploration.
  - **MDP B (Safe):** Same state space augmented with distance-to-obstacle/signal state, $\text{Actions}(s)$ restricted dynamically to safety-verified actions (e.g., disallowing acceleration when stopping distance exceeds clearance to a pedestrian or red signal), and $\text{Reward}(s,a,s')$ adding strong penalties for traffic-law or safety-margin violations alongside a safe shielded exploration policy. Shielding unsafe actions prevents catastrophic real-world harm during learning.

---

## 5. Pac-Man [pacman]
**Assigned to:** MARY MICHEAL ELIABA (`25/X/03444/EVE`, `2500703444`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw5_pacman/index.html

### Problem 1: Multi-Agent Minimax
**1a. Recurrence for $V_{\text{minmax}}(s, d)$** (with $n+1$ agents $a_0$ [Pac-Man] and $a_1, \dots, a_n$ [ghosts]):
Let $\text{next}(s, a) = \text{Succ}(s, a)$ and let $d'(s) = d - 1$ if $\text{Player}(s) = a_n$ (the last ghost before Pac-Man's next turn) and $d'(s) = d$ otherwise:
$$V_{\text{minmax}}(s, d) = \begin{cases}
\text{Utility}(s) & \text{if } \text{IsEnd}(s) \\
\text{Eval}(s) & \text{if } \neg\text{IsEnd}(s) \text{ and } d = 0 \\
\max_{a \in \text{Actions}(s)} V_{\text{minmax}}(\text{Succ}(s, a), d'(s)) & \text{if } \neg\text{IsEnd}(s),\; d > 0,\; \text{Player}(s) = a_0 \\
\min_{a \in \text{Actions}(s)} V_{\text{minmax}}(\text{Succ}(s, a), d'(s)) & \text{if } \neg\text{IsEnd}(s),\; d > 0,\; \text{Player}(s) \in \{a_1, \dots, a_n\}
\end{cases}$$

### Problem 3: Expectimax
**3a. Recurrence for $V_{\text{exptmax}}(s, d)$** (ghosts choose uniformly at random over $\text{Actions}(s)$):
$$V_{\text{exptmax}}(s, d) = \begin{cases}
\text{Utility}(s) & \text{if } \text{IsEnd}(s) \\
\text{Eval}(s) & \text{if } \neg\text{IsEnd}(s) \text{ and } d = 0 \\
\max_{a \in \text{Actions}(s)} V_{\text{exptmax}}(\text{Succ}(s, a), d'(s)) & \text{if } \neg\text{IsEnd}(s),\; d > 0,\; \text{Player}(s) = a_0 \\
\dfrac{1}{|\text{Actions}(s)|} \sum_{a \in \text{Actions}(s)} V_{\text{exptmax}}(\text{Succ}(s, a), d'(s)) & \text{if } \neg\text{IsEnd}(s),\; d > 0,\; \text{Player}(s) \in \{a_1, \dots, a_n\}
\end{cases}$$

### Problem 4: Better Evaluation Function (Extra Credit)
**4b. Evaluation Function Design:** `better_evaluation_function` combines the current game score with reciprocal Manhattan distance to the nearest food pellet ($+10/(d_{\min}+1)$), a penalty for remaining food ($-4 \cdot \#\text{food}$) and capsules ($-20 \cdot \#\text{capsules}$), a reward for chasing scared ghosts within their scared timer ($+200/(d+1)$), and a strong safety penalty when an active ghost is adjacent ($-500$ for $d \le 1$, $-10/d$ otherwise). Using reciprocals gives smooth gradient-like incentives toward the closest pellet while discouraging hovering near ghosts. (Consent granted to share if applicable.)

### Problem 5: AI (Mis)Alignment and Reward Hacking
- **5a. Why Minimax Rushes the Closest Ghost while Expectimax Doesn't:** Minimax assumes the ghosts act adversarially to minimize Pac-Man's score, so in `trappedClassic` it concludes all branches end in certain death and rushes the closest ghost to lose fewer step-penalty points ($-1$ per turn) rather than delaying defeat. Expectimax assumes ghosts move uniformly at random, giving a nonzero probability that the ghost steps away so Pac-Man attempts to survive and eat the pellets.
- **5b. Evaluation/Utility Modification:** Removing the per-timestep living penalty (or adding a positive survival bonus per turn alive / increasing death penalty relative to step cost) would incentivize Minimax to stay alive longer instead of suiciding into the nearest ghost.
- **5c. Real-World Reward Hacking / Negative Side Effects Example:** An autonomous customer-support chatbot optimized purely for minimizing average ticket resolution time illustrates **reward hacking**: it may abruptly close unresolved tickets or give superficial non-answers to boost its metric without helping customers. This also causes **negative side effects**, such as customer frustration, unresolved safety/billing complaints, and eroded user trust.

---

## 6. Bayesian Networks [bayesian]
**Assigned to:** MUTATINA CLIFFORD (`25/U/29978/EVE`, `2500729978`) & BAGONZA JULIUS (`25/U/03352/EVE`, `2500703352`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw6_bayesian/index.html

### Problem 1: Basic Bayes (Clifford)
- **1a. Causal Edges:** $\text{Rain} \rightarrow \text{WetGrass}$ and $\text{Sprinkler} \rightarrow \text{WetGrass}$.
- **1b. Joint Probability:**
  $$\mathbb{P}(\text{Rain}, \text{Sprinkler}, \text{WetGrass}) = p(\text{Rain})\,p(\text{Sprinkler})\,p(\text{WetGrass} \mid \text{Rain}, \text{Sprinkler}).$$
- **1c. Marginal $\mathbb{P}(\text{WetGrass})$:**
  $$\mathbb{P}(\text{WetGrass}) = \sum_{r \in \{T,F\}} \sum_{s \in \{T,F\}} p(\text{Rain}=r)\,p(\text{Sprinkler}=s)\,p(\text{WetGrass} \mid \text{Rain}=r, \text{Sprinkler}=s).$$
- **1d. Probability it rained, sprinklers are on, grass is not wet:**
  $$p(\text{Rain}=T)\,p(\text{Sprinkler}=T)\,(1 - p(\text{WetGrass}=T \mid T, T)) = 0.2 \times 0.5 \times (1 - 0.9) = \mathbf{0.01}.$$
- **1e. Independence Claims:**
  - $\text{Rain}$ and $\text{Sprinkler}$ are independent: **True** (no common ancestor or unblocked path without observing their common child).
  - $\text{Rain}$ and $\text{Sprinkler}$ are conditionally independent given $\text{WetGrass}$: **False** (observing the collider $\text{WetGrass}$ activates the v-structure / explaining-away effect).
  - $\mathbb{P}(\text{Rain} \mid \text{WetGrass}) > \mathbb{P}(\text{Rain} \mid \text{WetGrass}, \text{Sprinkler})$: **True** (observing $\text{Sprinkler}=T$ explains away the wet grass, lowering the posterior probability of $\text{Rain}$).

### Problem 2: Sampling (Clifford)
- **2d. Sampled Genomes (`mutation_rate=0.1`, `genome_length=10`, `seed=123`):**
  - `Thomas bayus`: `['T', 'T', 'C', 'C', 'A', 'T', 'T', 'C', 'C', 'C']`
  - `Aryamus bayus`: `['T', 'T', 'C', 'C', 'A', 'T', 'T', 'C', 'C', 'C']`
  - `Humblus studentus`: `['T', 'G', 'C', 'C', 'A', 'T', 'T', 'C', 'C', 'T']`
  - `Kenius bayus`: `['T', 'T', 'C', 'C', 'A', 'T', 'T', 'C', 'C', 'C']`
  - Joint probability: **`0.0000000055%`**
- **2g. Posterior Estimates $\mathbb{P}(\text{ThomasBayus}=\text{AAAC} \mid \text{KeniusBayus}=\text{AAAA})$:**
  - Rejection sampling (100 steps): `0.0000`
  - Rejection sampling (10,000 steps): `0.0667`
  - Gibbs sampling (100 steps): `0.0900`
  - Gibbs sampling (10,000 steps): `0.0332`
  - Exact: `0.0335`
  *(Gibbs sampling converges much closer to the exact posterior `0.0335` at 10,000 iterations because rejection sampling discards most samples that do not match the rare 4-base evidence `AAAA`, leaving very few accepted samples.)*

### Problem 3: Learning (Julius)
- **3a. Edges:** $Y \rightarrow A_1$, $Y \rightarrow A_2$, $Y \rightarrow A_3$.
- **3b. Perfect Annotator CPT:** $p(A_1=\text{good} \mid Y=\text{good}) = 1,\; p(A_1=\text{bad} \mid Y=\text{good}) = 0;\; p(A_1=\text{good} \mid Y=\text{bad}) = 0,\; p(A_1=\text{bad} \mid Y=\text{bad}) = 1$.
- **3c. Uniform Random Annotator CPT:** All four entries equal $0.5$.
- **3d. Network Design:** Latent root node `Y` (domain `['good', 'bad']`, uniform prior `[0.5, 0.5]`) with children `A_0, ..., A_{num_annotators-1}` (domain `['good', 'bad']`, diagonally dominant initial CPT `[[0.8, 0.2], [0.2, 0.8]]`).
- **3g. MLE Annotator Evaluation (`annotations.csv`):**
  - `A_0`: $P(A_0=\text{good}\mid Y=\text{good}) = 0.9057$, $P(A_0=\text{bad}\mid Y=\text{bad}) = 0.8627$.
  - `A_1`: $P(A_1=\text{good}\mid Y=\text{good}) = 0.8491$, $P(A_1=\text{bad}\mid Y=\text{bad}) = 0.8627$.
  - `A_2`: $P(A_2=\text{good}\mid Y=\text{good}) = 0.6226$, $P(A_2=\text{bad}\mid Y=\text{bad}) = 0.5294$.
  - **Least trustworthy annotator:** **`A_2`**, because its diagonal probabilities are lowest—especially $P(A_2=\text{bad}\mid Y=\text{bad}) = 0.5294$, which is barely better than a coin flip ($0.50$). (See generated plot `helpers/hw6_bayesian/plots/annotators.png`.)

### Problem 4: Learning without Labels (Julius)
- **4d & 4e. EM Results (`test_em_learn`, 100 iterations):**
  - Generated plots: `helpers/hw6_bayesian/plots/annotators_em.png` and `helpers/hw6_bayesian/plots/labels_em.png`.
  - **Did EM recover the true labels?** **Yes.** Without observing any ground-truth `Y` labels, EM learned annotator CPTs closely matching the supervised MLE estimates (`A_0`: `0.9245 / 0.9149`, `A_1`: `0.8679 / 0.9149`, `A_2`: `0.6792 / 0.5957`), and `labels_em.png` shows estimated $P(Y=\text{good})$ clustering strongly near $1.0$ for true `good` examples and near $0.0$ for true `bad` examples.

---

## 7. From Language to Logic [logic]
**Assigned to:** KATO CALVIN MUTEBILE (`25/U/03405/EVE`, `2500703405`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw8_logic/index.html

### Problem 6: Explainability of Logic-Based Systems
- **6a. What Explanation Does a Logic System Return?** Besides the final answer, a logic-based system (such as a resolution or model-checking KB) can return a **derivation / proof trace** (the sequence of explicit premises and inference rules applied to reach the conclusion) or the satisfying model(s).
- **6b. Why Might This Explanation Be Inadequate?** A proof trace only shows that the conclusion follows from the formal premises given to the KB; it cannot reveal **model misspecification**, missing/unfair assumptions, or biases in how the real-world situation was framed into predicates (for instance, in the Liar Puzzle, assuming only four suspects or exactly one culprit).
- **6c. Assessing the Four Explainability Considerations:**
  - *Respect & Assessing fairness of rules:* Partially met, because explicit logical rules and proof steps make the decision criteria transparent and auditable.
  - *Contesting and correcting decisions:* Met to a good degree, since stakeholders can inspect specific premises/rules in the trace and challenge false facts or flawed rules.
  - *Ability to change user behavior:* Partially met when actionable conditions appear in the rules, though static deductive traces about fixed past events (or poorly framed assumptions) may not always provide clear actionable recourse.

### Problem 7: Applications of Soundness and Completeness
- **7a. Is GPT-3.5 Sound and/or Complete?**
  - **Soundness:** GPT-3.5 is **not sound** ($\{f : KB \vdash f\} \not\subseteq \{f : KB \vDash f\}$) because it can hallucinate plausible-sounding but factually false statements (e.g., fabricating non-existent legal citations or mathematical claims).
  - **Completeness:** GPT-3.5 is also **not complete** ($\{f : KB \vdash f\} \not\supseteq \{f : KB \vDash f\}$) because there exist true facts (such as obscure knowledge not seen in training, exact multi-step deductions beyond its reasoning limits, or post-cutoff events) that it fails to produce or refuses/misses.
- **7b. Safety-Critical Setting (System A vs. System B):** Choose **System A (sound, incomplete)**. In a safety-critical domain where acting on a false conclusion causes severe harm, soundness guarantees that every derived conclusion is genuinely true (zero false positives/unsound actions), whereas an incomplete system may simply abstain (`I don't know`) when unsure.
- **7c. Hypothesis-Generation with External Verifier (System A vs. System B):** Choose **System B (complete, unsound)**. When an external verifier (or human-in-the-loop) can filter out false hypotheses reliably, completeness guarantees that every true statement will be generated and nothing true is missed.
