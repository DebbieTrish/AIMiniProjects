# AI Mini-Project Assignments — Theoretical Solutions

**Course Reference:** [Stanford CS221: Artificial Intelligence (Spring 2026)](https://stanford-cs221.github.io/spring2026/#coursework)  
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
$$f'(\theta) = \sum_{i=1}^n 2w_i(\theta - x_i) = 2\left(\theta \sum_{i=1}^n w_i - \sum_{i=1}^n w_i x_i\right) = 0$$
Solving for $\theta$:
$$\theta^* = \frac{\sum_{i=1}^n w_i x_i}{\sum_{i=1}^n w_i}.$$

To verify that $\theta^*$ is a global minimum, compute the second derivative:
$$f''(\theta) = 2\sum_{i=1}^n w_i.$$
Since every weight $w_i > 0$, we have $f''(\theta) > 0$ for all $\theta \in \mathbb{R}$, so $f(\theta)$ is strictly convex and $\theta^*$ is its unique global minimum.

**If some $w_i$ are negative:** If $\sum_{i=1}^n w_i < 0$, then $f''(\theta) < 0$, making $f(\theta)$ strictly concave so that $\theta^*$ becomes a global maximum and $f(\theta) \to -\infty$ as $|\theta| \to \infty$ (no minimum exists). Even if $\sum_{i=1}^n w_i = 0$, the quadratic term vanishes, causing division by zero in $\theta^*$ and leaving $f(\theta)$ either linear (unbounded below) or constant.

---

#### 1b. Comparing Order of Sum and Min
Let $f(\mathbf{x}) = \min_{s \in [-1,1]} \sum_{i=1}^d s x_i$ and $g(\mathbf{x}) = \sum_{i=1}^d \min_{s_i \in [-1,1]} s_i x_i$.

Both functions minimize the same objective $\sum_{i=1}^d s_i x_i$ over variables $s_1, \dots, s_d \in [-1, 1]$:
- In $g(\mathbf{x})$, each $s_i \in [-1,1]$ may be chosen **independently** for each coordinate $i$, so the feasible set is $[-1,1]^d$.
- In $f(\mathbf{x})$, all coordinates must share a **single** scalar $s \in [-1,1]$, which imposes the extra equality constraints $s_1 = s_2 = \dots = s_d = s$, restricting the feasible set to $\{(s, s, \dots, s) : s \in [-1,1]\} \subseteq [-1,1]^d$.

Because minimizing a function over a subset of the feasible region cannot yield a smaller value than minimizing it over the full feasible region, we have:
$$f(\mathbf{x}) \ge g(\mathbf{x}) \quad \text{for all } \mathbf{x} \in \mathbb{R}^d.$$

---

#### 1c. Expected Points in the Iterated Die Game
Let $V$ denote the expected total number of points earned from the start of the game. Conditioning on the first roll of the fair six-sided die (each outcome in $\{1,2,3,4,5,6\}$ occurs with probability $\frac{1}{6}$):
- Rolling a $1$ ends the game immediately with $0$ additional points.
- Rolling a $3$ yields $+a$ points and restarts the game from the same state (expected remaining points $V$).
- Rolling a $6$ yields $-b$ points and restarts the game (expected remaining points $V$).
- Rolling a $2, 4,$ or $5$ yields $0$ points and restarts the game (expected remaining points $V$).

Thus, $V$ satisfies the recurrence:
$$V = \frac{1}{6}(0) + \frac{1}{6}(a + V) + \frac{1}{6}(-b + V) + \frac{3}{6}(V) = \frac{a - b}{6} + \frac{5}{6}V.$$
Subtracting $\frac{5}{6}V$ from both sides gives $\frac{1}{6}V = \frac{a-b}{6}$, and multiplying by $6$ yields:
$$V = a - b.$$

---

#### 1d. Maximum Likelihood Estimate for Coin Flips
Given $L(p) = p^4(1-p)$ for $p \in (0, 1)$, we maximize the log-likelihood $\ell(p) = \log L(p)$ (valid because $\log$ is strictly increasing):
$$\ell(p) = 4\log p + \log(1-p).$$
Taking the first derivative and setting it to zero:
$$\ell'(p) = \frac{4}{p} - \frac{1}{1-p} = 0 \implies 4(1-p) = p \implies 5p = 4 \implies p^* = \frac{4}{5}.$$
Checking the second derivative for all $p \in (0, 1)$:
$$\ell''(p) = -\frac{4}{p^2} - \frac{1}{(1-p)^2} < 0.$$
Because $\ell''(p) < 0$ on $(0,1)$, $\ell(p)$ is strictly concave, proving that $p^* = \frac{4}{5}$ is the unique global maximizer of $\ell(p)$ and therefore of $L(p)$.

**Intuitive interpretation:** The maximum likelihood estimate $p^* = \frac{4}{5}$ is simply the empirical proportion of heads observed in the $5$ flips ($4$ heads out of $5$ trials).

---

#### 1e. Conditional Probability Proof
We are given $P(A \mid B) = P(B \mid A)$, $P(A \cup B) = \frac{1}{3}$, and $P(A \cap B) > 0$.

1. Since $P(A \cap B) > 0$, both $P(A) > 0$ and $P(B) > 0$. Expanding the conditional probabilities gives:
   $$\frac{P(A \cap B)}{P(B)} = \frac{P(A \cap B)}{P(A)}.$$
2. Dividing both sides by $P(A \cap B) > 0$ yields $P(A) = P(B)$.
3. By the inclusion-exclusion principle:
   $$P(A \cup B) = P(A) + P(B) - P(A \cap B) = 2P(A) - P(A \cap B).$$
4. Substituting $P(A \cup B) = \frac{1}{3}$ and using $P(A \cap B) > 0$:
   $$2P(A) = \frac{1}{3} + P(A \cap B) > \frac{1}{3} \implies P(A) > \frac{1}{6}.$$

---

#### 1f. Vector Gradient Computation
We want $\nabla_{\mathbf{w}} f(\mathbf{w})$ for:
$$f(\mathbf{w}) = \sum_{i=1}^n \sum_{j=1}^n (\mathbf{a}_i^\top \mathbf{w} - \mathbf{b}_j^\top \mathbf{w})^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2.$$
Writing $\mathbf{a}_i^\top \mathbf{w} - \mathbf{b}_j^\top \mathbf{w} = (\mathbf{a}_i - \mathbf{b}_j)^\top \mathbf{w}$ and $\|\mathbf{w}\|_2^2 = \mathbf{w}^\top \mathbf{w}$:
- Using the chain rule $\nabla_{\mathbf{w}}\big((\mathbf{c}^\top \mathbf{w})^2\big) = 2(\mathbf{c}^\top \mathbf{w})\mathbf{c}$ with $\mathbf{c} = \mathbf{a}_i - \mathbf{b}_j$, and
- Using $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\mathbf{w}^\top \mathbf{w}\right) = \lambda \mathbf{w}$,

we obtain by linearity of the gradient:
$$\nabla f(\mathbf{w}) = 2 \sum_{i=1}^n \sum_{j=1}^n \big((\mathbf{a}_i - \mathbf{b}_j)^\top \mathbf{w}\big)(\mathbf{a}_i - \mathbf{b}_j) + \lambda \mathbf{w}.$$

---

### Problem 2: Complexity

#### 2a. Placing 3 Axis-Aligned Rectangles on an $n \times n$ Grid
An axis-aligned rectangle on an $n \times n$ grid is determined by choosing an $x$-interval $[x_1, x_2]$ from the $n$ grid columns ($O(n^2)$ choices) and a $y$-interval $[y_1, y_2]$ from the $n$ grid rows ($O(n^2)$ choices), giving $O(n^4)$ possible placements for a single rectangle. Placing $3$ rectangles independently yields $(O(n^4))^3 = O(n^{12})$ possible configurations.

#### 2b. Minimum-Cost Path on an $n \times 2n$ Grid
**Algorithm (Dynamic Programming):** Because moves only go down $(i+1, j)$ or right $(i, j+1)$, the grid forms a directed acyclic graph (DAG), so negative cell costs $c(i,j)$ cause no negative cycles. Define $dp[i][j]$ as the minimum cost of a path from $(1,1)$ to $(i,j)$:
- Base case: $dp[1][1] = c(1,1)$.
- First row ($j = 2, \dots, 2n$): $dp[1][j] = dp[1][j-1] + c(1,j)$.
- First column ($i = 2, \dots, n$): $dp[i][1] = dp[i-1][1] + c(i,1)$.
- Remaining cells ($2 \le i \le n,\; 2 \le j \le 2n$):
  $$dp[i][j] = c(i,j) + \min\big(dp[i-1][j],\; dp[i][j-1]\big).$$
Compute $dp[i][j]$ in row-major order and return $dp[n][2n]$.

**Runtime:** There are $n \times 2n = 2n^2$ grid states, and each state is computed in $O(1)$ time (two table lookups, one `min`, and one $O(1)$ call to $c(i,j)$), giving an overall time complexity of **$O(n^2)$**.

---

### Problem 3: Ethical Issue Spotting

*(Using the NeurIPS 2023 Ethics Guidelines checklist)*

- **3a (Loan Default Model):** This system is likely to <u>encode, contain, or potentially exacerbate bias against people of a certain gender, race, sexuality, or who have other protected characteristics</u> (and <u>raise human rights concerns</u>). Relying heavily on location systematically denies rural applicants, while having a significantly higher false positive rate for Black and male applicants unfairly withholds credit and economic opportunity from qualified individuals in protected groups.

- **3b (Stylometry for Deanonymization):** This capability could <u>contain information that could be deduced about individuals that they have not consented to share</u> (and potentially <u>raise safety or security concerns</u>). Authors of anonymous essays or open-source code intentionally withhold their identities; applying stylometry to deanonymize them without consent compromises their privacy and could expose whistleblowers, activists, or contributors to retaliation.

- **3c (VGG Face Celebrity Dataset):** This dataset raises concerns around <u>consent to use or share the data</u> (as well as <u>compliance with GDPR and other data-related regulations</u>). Scraping millions of copyrighted celebrity images from Google Images without permission from either the individuals depicted or the copyright holders—and redistributing direct URLs and facial bounding boxes for facial recognition training—lacks informed consent and opt-out mechanisms.

- **3d (iNaturalist Plant Identification Model):** There does **not** appear to be a significant ethical concern in this scenario. Users explicitly consented to their uploaded plant photographs being used for research, the dataset focuses on botanical specimens rather than sensitive personally identifiable human data, and the model is scoped solely to benign in-app plant identification in the wild.

---

## 2. Sentiment classification [sentiment]
**Assigned to:** MAYANJA JUDITH (`25/U/28752/EVE`, `2500728752`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw2_sentiment/index.html

- **Problem 1:** Building intuition (`1a`, `1b`) — *[TODO]*
- **Problem 2:** Predicting Movie Ratings (`2a`, `2b`, `2c`) — *[TODO]*
- **Problem 3:** Sentiment Classification (`3a`–`3e`, analysis of `test_values_of_n` & error analysis) — *[TODO]*
- **Problem 4:** Toxicity Classification and Maximum Group Loss (`4a`, `4b`, `4c`, `4d`) — *[TODO]*
- **Problem 5:** K-means clustering (`5a`, `5b`, `5c`) — *[TODO]*

---

## 3. Route planning [route]
**Assigned to:**  
- **Part A (Problems 1–2):** GGUBYA GERALD (`25/U/03370/EVE`, `2500703370`)  
- **Part B (Problems 3–4):** BUKENYA DANIEL (`25/U/03359/EVE`, `2500703359`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw3_route/index.html

- **Problem 1 (Gerald):** Grid City (`1a`, `1b`, `1c`) — *[TODO]*
- **Problem 2 (Gerald):** Finding Shortest Paths (`2a`–`2c`, Stanford route description) — *[TODO]*
- **Problem 3 (Daniel):** Finding Shortest Paths with Unordered Waypoints (`3a`–`3d`) — *[TODO]*
- **Problem 4 (Daniel):** Speeding up Search with A* (`4a`–`4d`) — *[TODO]*

---

## 4. Controlling mountaincar [mountaincar]
**Assigned to:**  
- **Part A (Problems 1–3):** WAMALA MACALVIN (`25/U/29980/EVE`, `2500729980`)  
- **Part B (Problems 4–5):** MADETE HECTOR (`24/U/25933/EVE`, `2400725933`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw4_mountaincar/index.html

- **Problem 1 (Macalvin):** Value Iteration (`1a`, `1b`) — *[TODO]*
- **Problem 2 (Macalvin):** Transforming MDPs (`2a`) — *[TODO]*
- **Problem 3 (Macalvin):** Value Iteration on Mountain Car (`3a`, `3b`, `3c`) — *[TODO]*
- **Problem 4 (Hector):** Q-Learning Mountain Car (`4a`–`4e`) — *[TODO]*
- **Problem 5 (Hector):** Safe Exploration (`5a`–`5d`) — *[TODO]*

---

## 5. Pac-Man [pacman]
**Assigned to:** MARY MICHEAL ELIABA (`25/X/03444/EVE`, `2500703444`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw5_pacman/index.html

- **Problem 1:** Minimax (`1a`, `1b`) — *[TODO]*
- **Problem 2:** Alpha-beta pruning (`2a`) — *[TODO]*
- **Problem 3:** Expectimax (`3a`, `3b`) — *[TODO]*
- **Problem 4 (Extra Credit):** Evaluation function (`4a`, `4b`) — *[TODO]*
- **Problem 5:** AI (Mis)Alignment and Reward Hacking (`5a`, `5b`, `5c`) — *[TODO]*

---

## 6. Bayesian Networks [bayesian]
**Assigned to:**  
- **Part A (Problems 1–2):** MUTATINA CLIFFORD (`25/U/29978/EVE`, `2500729978`)  
- **Part B (Problems 3–4):** BAGONZA JULIUS (`25/U/03352/EVE`, `2500703352`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw6_bayesian/index.html

- **Problem 1 (Clifford):** Basic Bayes (`1a`–`1e`) — *[TODO]*
- **Problem 2 (Clifford):** Sampling (`2a`–`2g`) — *[TODO]*
- **Problem 3 (Julius):** Learning (`3a`–`3g`) — *[TODO]*
- **Problem 4 (Julius):** Learning without Labels (`4a`–`4e`) — *[TODO]*

---

## 7. From Language to Logic [logic]
**Assigned to:** KATO CALVIN MUTEBILE (`25/U/03405/EVE`, `2500703405`)  
**Assignment Link:** https://stanford-cs221.github.io/spring2026/assignments/hw8_logic/index.html

- **Problem 1:** Propositional logic (`1a`, `1b`, `1c`) — *[TODO]*
- **Problem 2:** First-order logic (`2a`, `2b`, `2c`, `2d`) — *[TODO]*
- **Problem 3:** Liar puzzle (`3a`) — *[TODO]*
- **Problem 4:** Odd and even integers (`4a`) — *[TODO]*
- **Problem 5 (Extra Credit):** Semantic parsing (`5a`, `5b`, `5c`) — *[TODO]*
- **Problem 6:** Explainability of Logic-Based Systems (`6a`, `6b`, `6c`) — *[TODO]*
- **Problem 7:** Applications of Soundness and Completeness (`7a`, `7b`, `7c`) — *[TODO]*
