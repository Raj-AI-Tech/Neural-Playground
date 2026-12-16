<div align="center">

# NEURAL PLAYGROUND

### Learn Neural Networks Visually: Deterministic Flappy Bird Physics, Real-Time NEAT & Deep Neuroevolution, and an Interactive Backpropagation Lab

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pygame](https://img.shields.io/badge/Pygame-2.6%2B-00C853?style=for-the-badge)](https://www.pygame.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![NEAT-Python](https://img.shields.io/badge/NEAT--Python-2.0%2B-7C3AED?style=for-the-badge)](https://neat-python.readthedocs.io/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)

*A complete, from-scratch machine learning laboratory where you watch unscripted neural networks evolve from zero skill to pipe-clearing competence, inspect every neuron and weight live, and experiment separately with gradient descent and backpropagation.*

[Visual Showcase](#-visual-showcase) • [Neural Network Theory](#-complete-neural-network-theory-zero-to-confident) • [Simple Math & Worked Examples](#-mathematics--workflow-in-simple-terms) • [How Networks Are Made](#️-how-neural-networks-are-made) • [How I Built This](#-how-i-built-neural-playground) • [How the Project Works](#️-how-the-project-works) • [Quick Start](#-quick-start)

</div>

---

> [!IMPORTANT]
> **100% Authentic Computation — Zero Fake AI:**
> Nothing in **NEURAL PLAYGROUND** uses scripted rules, prerecorded replays, or decorative flickering animations. Every bird motion obeys fixed-timestep `1/60 s` physics, every AI decision comes directly from real floating-point matrix multiplications or topological graph evaluations, and **Mode B (Backpropagation Deep NN Lab)** is strictly separated from **Flappy Bird Neuroevolution** so learners clearly understand when to use evolutionary search vs. gradient descent.

---

## 📑 Table of Contents

1. [What Makes This Project Special](#-what-makes-this-project-special)
2. [Visual Showcase](#-visual-showcase)
3. [Complete Neural Network Theory (Zero to Confident)](#-complete-neural-network-theory-zero-to-confident)
4. [Mathematics & Workflow in Simple Terms](#-mathematics--workflow-in-simple-terms)
5. [How Neural Networks Are Made](#-how-neural-networks-are-made)
6. [How I Built Neural Playground](#-how-i-built-neural-playground)
7. [How the Project Works (Architecture & Modes)](#️-how-the-project-works)
8. [Configuration, Presets & Hyperparameters](#-configuration-presets--hyperparameters)
9. [Quick Start, CLI & Controls](#-quick-start)
10. [Common Misconceptions & Beginner Glossary](#-common-misconceptions--glossary)
11. [Further Reading & Self-Learning Textbook](#-further-reading--project-documentation)

---

## 🧭 What Makes This Project Special?

Most beginner AI demos either treat neural networks as an invisible black box or run backpropagation on toy text output with zero visual intuition. **NEURAL PLAYGROUND** bridges that gap inside one interactive desktop workstation with **four distinct experiences**:

| Mode / Experience | Learning Paradigm | Default Network Shape | What You Can Observe & Experiment With |
| :--- | :--- | :--- | :--- |
| **Neural Evolution Studio** | Deep Neuroevolution (Elitism + Tournament Selection + Crossover + Gaussian Mutation) | `[5 - 16 - 32 - 16 - 1]` (`70` neurons, `1,185` parameters) | Watch an untrained `80`-genome population start from random weights, fail, mutate, and evolve generation by generation alongside live neuron values (`z`, `a`), fitness charts, failure logs, and engine events |
| **NEAT AI Lab & Live Demo** | NEAT (`neat-python` — NeuroEvolution of Augmenting Topologies) | Starts minimal at `[5 -> 1]` (`num_hidden = 0`) and grows topology | Watch `100` sparse genomes add new hidden neurons and connections across generations with speciation (`compatibility_threshold = 2.4`), stagnation protection, and animated cyan/pink signal particles |
| **Deep Neural Network Lab (Mode B)** | Supervised Gradient Descent & Backpropagation (`NumPy`) | Presets up to `[8 - 32 - 64 - 64 - 32 - 16 - 4]` (`220` neurons, `9,236` params) | Independent non-Flappy lab: build custom dense architectures, pick synthetic datasets (`clusters`, `rings`, `waves`), step through forward passes (`IN -> Z1 -> A1 ... -> OUT`), inspect parameter gradients, and train with `Adam`, `SGD+Momentum`, or `SGD` |
| **Human Simulation Mode** | Keyboard Controls (`SPACE` / `UP`) | Human reflexes | Play the exact same deterministic `1280x720` fixed-timestep Flappy Bird physics engine (`easy`, `normal`, `hard`) and compare human timing directly against evolved agents |

---

## 📸 Visual Showcase

### 1. Unified Command Center (Main Menu)
Launch directly into the Neural Evolution Studio, Independent Deep Neural Network Lab, Human Play, Live AI Demo, NEAT Training Lab, NEAT Network Lab, or Settings—with live best-score and checkpoint status at a glance.

![Neural Playground Main Menu](docs/screenshots/main_menu.png)

### 2. Neural Evolution Studio (Watch Deep Networks Learn from Scratch)
- **Left Panel:** Real Flappy Bird physics running isolated genome attempts on a synchronized pipe seed, plus a live `80`-cell population telemetry grid showing evaluated vs. active genomes.
- **Right Panel:** Full multi-layer Deep Neural Network (`[5-16-32-16-1]`) wired directly to the currently inspected genome—click any node to read its exact weighted sum $z$, activation $a$, activation function, and final jump decision (`>= 0.50`).
- **Bottom Console:** Generation-by-generation best/average fitness graph, post-mortem failure diagnostics, and chronological engine events.

![Neural Evolution Studio](docs/screenshots/neural_evolution_studio.png)

### 3. NEAT Neural Network Lab (Sparse Topology & Live Signal Propagation)
Inspect evolved NEAT genomes with interactive pan/zoom, layer-ordered node graphs, connection thickness scaled by weight magnitude, **cyan/blue** positive signals vs. **pink/red** negative signals, and a synchronized picture-in-picture live game viewport.

![NEAT Neural Network Lab](docs/screenshots/neat_network_lab.png)

### 4. Deep Neural Network Lab — Mode B (Backpropagation & Architecture Builder)
Construct and train custom dense networks (`Small`, `Medium`, `Large`, `Very Deep`, `Custom`) completely independent of Flappy Bird—complete with step-by-step forward propagation timelines (`IN Z1 A1 ... OUT`), weight/gradient inspectors, and real training vs. validation loss/accuracy plots.

![Deep Neural Network Lab](docs/screenshots/deep_nn_lab.png)

---

## 🧠 Complete Neural Network Theory: Zero to Confident

If you have never studied machine learning before, start right here. Everything in deep learning grows from **four surprisingly simple ideas**.

### 1. The Biological Idea vs. The Digital Neuron

In the brain, a biological neuron receives electrical pulses through dendrites, combines them in the cell body, and fires an impulse down its axon if the combined signal crosses a threshold.

An **artificial neuron** does the exact same thing with plain numbers:

1. **Receive Inputs ($x_1, x_2, \dots, x_n$):** Measurements from the problem you want to solve (for our bird: height, vertical speed, distance to the next pipe, and vertical gap offsets).
2. **Multiply Each Input by a Weight ($w_1, w_2, \dots, w_n$):** Weights act like adjustable sensitivity knobs:
   - **Large positive weight ($w \gg 0$):** *"Pay strong attention—when this input goes up, push me toward firing!"*
   - **Large negative weight ($w \ll 0$):** *"Pay strong attention—when this input goes up, hold me back from firing!"*
   - **Near-zero weight ($w \approx 0$):** *"Ignore this input."*
3. **Add a Bias ($b$):** A personal baseline offset. Think of bias as how trigger-happy the neuron is when all inputs are zero (a negative bias makes the neuron cautious; a positive bias makes it eager to fire).
4. **Apply an Activation Function ($f$):** Converts the raw score $z$ into a clean, bounded or nonlinear output $a$.

```mermaid
flowchart LR
    I0["Input x0<br/>(bird_y_norm)"] -->|"* w0"| ADD["Weighted Sum<br/>z = Sum(w_i * x_i) + b"]
    I1["Input x1<br/>(bird_vy_norm)"] -->|"* w1"| ADD
    I2["Inputs x2..x4<br/>(pipe offsets)"] -->|"* w2..w4"| ADD
    BIAS["Bias b<br/>(baseline threshold)"] -->|"+"| ADD
    ADD --> ACT["Activation Function<br/>a = f(z)"]
    ACT --> OUT["Neuron Output a<br/>Passes to next layer or Decision"]
```

---

### 2. Why Stack Neurons into Layers?

A **single neuron** can only slice the world with **one straight line** (for example: *"jump if height > X"*). Flappy Bird isn't that simple—whether you should jump depends on **multiple clues together**: *"Am I below the gap **AND** already falling fast **AND** close to the pipe?"*

Connecting layers solves this cleanly:

```mermaid
flowchart LR
    subgraph L0["Input Layer (5 raw senses)"]
        direction TB
        N0["I0: Height"]
        N1["I1: Velocity"]
        N2["I2: Pipe Dist X"]
        N3["I3: Top Gap dY"]
        N4["I4: Bottom Gap dY"]
    end
    subgraph L1["Hidden Layers (Feature Builders)"]
        direction TB
        H1["Hidden Neuron A<br/>'Falling below gap?'"]
        H2["Hidden Neuron B<br/>'Too close to ceiling?'"]
        H3["Hidden Neuron C<br/>'Pipe approaching soon?'"]
    end
    subgraph L2["Output Layer (Decision)"]
        O0["OUT<br/>Probability of JUMP"]
    end

    N0 & N1 & N2 & N3 & N4 --> H1 & H2 & H3
    H1 & H2 & H3 --> O0
```

- **Input Layer:** Simply holds the current measurements. No weights or activation math happen inside input nodes.
- **Hidden Layers:** Intermediate feature detectors. Early hidden layers spot simple combinations (*"falling fast"*); deeper hidden layers combine those combinations into higher-level instincts (*"recover height before entering the upcoming gap"*).
- **Output Layer:** Translates the final hidden representation into a concrete answer:
  - In **Flappy Bird (`Studio` & `NEAT`)**: `1` sigmoid output neuron interpreted as `JUMP` if `output >= 0.50`, else `DO NOTHING`.
  - In **Deep NN Lab (`Mode B`)**: `2` or `4` softmax outputs representing class probabilities (or `1`–`4` continuous targets for `waves` regression).

> [!NOTE]
> **Why Are Nonlinear Activation Functions Mandatory?**
> If every hidden neuron only computed $z = Wx + b$ without a nonlinear curve (like ReLU, Tanh, or Sigmoid), algebra proves that stacking 10 layers collapses into $W_{\text{combined}} x + b_{\text{combined}}$—no smarter than a 1-layer linear line! **Activation functions are the source of a neural network's curving, decision-shaping power.**

---

### 3. How Do Neural Networks Learn? (Evolution vs. Backpropagation)

Every fresh neural network starts out **completely clueless** because its weights and biases are initialized randomly. Training simply means searching for a set of weights and biases that performs well.

There are **two completely different families of algorithms** for discovering those weights—and **NEURAL PLAYGROUND implements both**:

| Concept | Method A: Neuroevolution (`NEAT` & `Studio DNN Evolution`) | Method B: Supervised Backpropagation (`Deep NN Lab`) |
| :--- | :--- | :--- |
| **Main Question It Answers** | *"Out of many candidate brains, which ones survived farthest—and how can I breed better offspring?"* | *"On this labeled example, how wrong was my prediction—and which tiny nudge to each weight reduces the error?"* |
| **Requires Target Labels?** | **No.** Only needs a scalar **fitness** score at the end of a simulation episode | **Yes.** Needs known input-target pairs `(X, y_true)` |
| **Algorithm Cycle** | Initialize population $\rightarrow$ Simulate each genome $\rightarrow$ Score fitness $\rightarrow$ Select elites/parents $\rightarrow$ Crossover & Mutate $\rightarrow$ Next Generation | Forward pass $\rightarrow$ Compute Loss $L(\hat{y}, y)$ $\rightarrow$ Backpropagate gradients $\frac{\partial L}{\partial W}$ $\rightarrow$ Update weights via optimizer |
| **Can It Change Topology?** | **NEAT:** Yes (adds nodes & connections)<br/>**Studio DNN:** Fixed multi-layer shape, evolves dense matrices | Fixed user-designed dense architecture (`Small` .. `Very Deep` .. `Custom`) |
| **Why It Suits Its Task** | Ideal for games/control where good vs. bad flaps only reveal themselves frames or pipes later | Ideal for classification/regression where immediate per-sample ground truth exists |
| **Key Tradeoff** | Needs many full game episodes across generations, so fitness can fluctuate up and down naturally | Converges smoothly and rapidly per epoch when clean labeled data is available |

> [!TIP]
> **Important Learning Distinction:**
> In **Neuroevolution**, individual birds do **not** "learn from their own mistakes" during a crash using calculus! Instead, a bird crashes, receives its honest fitness score, and **evolutionary selection** favors genomes whose weights avoided that crash when building the next generation. That is why temporary dips in average or best fitness are completely natural in evolutionary runs.

---

### 4. NEAT vs. Fixed-Topology Neuroevolution (Both Are Here!)

Inside **NEURAL PLAYGROUND**, you can compare two flavors of neuroevolution side by side:

1. **NEAT (`ai/` — `neat-python`) — Grow the Brain While Evolving Weights:**
   - Starts with **minimal topology**: `5` inputs wired directly to `1` output (`num_hidden = 0` in `config/neat_config.txt`).
   - Through structural mutations (`node_add_prob = 0.2`, `conn_add_prob = 0.35`), hidden neurons and new connections appear only if evolution discovers they help!
   - **Speciation (`compatibility_threshold = 2.4`)** groups structurally similar genomes into protected species so an innovative new hidden neuron gets time to tune its weights instead of immediately losing to established simpler brains.
2. **Studio DNN Neuroevolution (`dnn/neuroevolution.py`) — Evolve Deep Multi-Layer Matrices Directly:**
   - Starts with a full multi-layer feed-forward deep network (`[5 - 16 - 32 - 16 - 1]` by default) initialized with Xavier weights and small positive biases.
   - Evaluates a population of `80` genomes per generation using **elitism** (top `6` carried over untouched), **tournament selection** (`k = 5`), **crossover** (`75%` rate), and **Gaussian weight/bias mutations** (plus occasional larger jump mutations `large_mutation_prob = 0.04` to escape local plateaus).

---

## 📐 Mathematics & Workflow in Simple Terms

You do not need a PhD to follow the exact equations running inside this project. Every number below comes straight from our actual source code.

### 1. Deterministic Simulation Physics (`game/physics.py` & `config/settings.json`)

An AI can only learn consistently if `1` second of game time means the exact same physics on every computer. Therefore, **NEURAL PLAYGROUND** steps physics using a **fixed timestep** $\Delta t = \frac{1}{60}\text{ s} \approx 0.01667\text{ s}$ instead of raw rendering frame time:

$$v_{t+1} = \text{clamp}\big(v_t + g \cdot \Delta t,\; v_{\text{rise,max}},\; v_{\text{fall,max}}\big)$$

$$y_{t+1} = y_t + v_{t+1} \cdot \Delta t$$

Using the default constants in `config/settings.json`:
- Gravity: $g = 1100.0\text{ px/s}^2$
- Jump impulse: when an agent chooses `JUMP`, vertical velocity immediately becomes $v \leftarrow -380.0\text{ px/s}$ (upward, because screen coordinates grow downward from $y = 0$ at the top)
- Velocity bounds: clamped between $-500.0\text{ px/s}$ (max rise) and $+650.0\text{ px/s}$ (max fall)
- Bird collision circle: radius $= 16.0\text{ px}$ at fixed $x = 320.0\text{ px}$, starting at $y = 310.0\text{ px}$

---

### 2. What the Bird Sees: The 5 Normalized Observations (`observation/observation_schema.py`)

Why don't we pass raw pixels like `y = 412.5` or `vy = 520.0` directly into neural networks? Because large raw numbers push sigmoid/tanh neurons flat against `1` or `-1` (*saturation*), freezing learning!

Instead, `ObservationManager` extracts **5 clean, bounded, game-state numbers** on every simulation step—validated to contain zero `NaN` or `Inf` values:

| Index | Observation Name | Normalized Range | What It Means in Plain English |
| :---: | :--- | :---: | :--- |
| **I0** | `bird_y_norm` | `[0, 1]` | `0.0` near the top ceiling; `1.0` down near the ground (`ground_height = 96.0`) |
| **I1** | `bird_vy_norm` | `[-1, 1]` | Negative when rising from a jump; positive when falling toward the ground |
| **I2** | `next_pipe_dx_norm` | `[-1, 1]` | Horizontal distance from the bird to the next upcoming pipe |
| **I3** | `next_pipe_top_dy_norm` | `[-1, 1]` | Vertical distance from the bird to the **upper lip** of the upcoming pipe gap |
| **I4** | `next_pipe_bottom_dy_norm` | `[-1, 1]` | Vertical distance from the bird to the **lower lip** of the upcoming pipe gap |

---

### 3. Forward Propagation + Worked Flappy Bird Example

For any dense layer in `dnn/model.py`, given input vector $\mathbf{x}$, weight matrix $\mathbf{W}$, and bias vector $\mathbf{b}$:

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad \mathbf{a} = f(\mathbf{z})$$

#### Hand-Worked Example A: Tracing One Live Bird Jump Decision

Suppose the bird is currently approaching a pipe gap slightly below center and falling downward. `ObservationManager` hands its neural network these 5 inputs:

$$\mathbf{x} = \begin{bmatrix} 0.65 & 0.40 & 0.30 & +0.25 & -0.05 \end{bmatrix}$$

Imagine an evolved output neuron with weights $\mathbf{w}$ and bias $b$:

$$\mathbf{w} = \begin{bmatrix} +0.80 & +1.50 & -0.40 & +2.00 & +1.20 \end{bmatrix}, \qquad b = -0.30$$

1. **Multiply each input by its weight:**
   - Bird height clue: $(0.65)(+0.80) = +0.52$
   - Falling velocity clue: $(0.40)(+1.50) = +0.60$
   - Pipe distance clue: $(0.30)(-0.40) = -0.12$
   - Offset below top lip: $(+0.25)(+2.00) = +0.50$
   - Offset to bottom lip: $(-0.05)(+1.20) = -0.06$
2. **Add them up plus the bias $b$ to get weighted sum $z$:**
   $$z = 0.52 + 0.60 - 0.12 + 0.50 - 0.06 + (-0.30) = +1.14$$
3. **Pass $z$ through Sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$:**
   $$\sigma(+1.14) = \frac{1}{1 + e^{-1.14}} \approx 0.7577$$
4. **Apply the controller's jump rule (`jump_threshold = 0.50`):**
   $$\text{Since } 0.7577 \ge 0.50 \implies \textbf{JUMP!}$$

Now notice what happens if the bird rises safely above the center of the gap ($x_3$ becomes negative, $x_1$ becomes negative after flapping): $z$ drops below `0`, $\sigma(z)$ drops below `0.50`, and the controller switches smoothly to **`DO NOTHING`**!

---

### 4. All 7 Activation Functions (`dnn/activations.py`)

Different layers need different shapes of curves. Here is every activation implemented in `dnn/` and exposed inside the Deep NN Lab:

| Activation | Equation $f(z)$ | Output Range | Why Use It? |
| :--- | :--- | :---: | :--- |
| **ReLU** | $\max(0, z)$ | $[0, \infty)$ | Fast and crisp for hidden layers; shuts off negative noise completely |
| **Leaky ReLU** | $\max(0.01 z, z)$ | $(-\infty, \infty)$ | Like ReLU, but keeps a small slope for $z < 0$ so hidden neurons never permanently flatline |
| **Sigmoid** | $\frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Smooth S-curve ideal for binary probabilities and our `>= 0.50` Flappy Bird jump gate |
| **Tanh** | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Zero-centered S-curve great when inputs are balanced in `[-1, 1]` (used inside Studio DNN hidden layers) |
| **Softmax** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$, sum $= 1$ | Turns output scores into mutually competing class probabilities (`clusters` / `rings`) |
| **Linear** | $z$ | $(-\infty, \infty)$ | Leaves predictions unbounded for continuous regression (`waves`) |
| **GELU** | $z \cdot \Phi(z)$ | $\approx [-0.17, \infty)$ | Smooth probabilistic gate popular in modern deep networks |

---

### 5. Weight Initialization: Why Starting Scale Matters (`He` vs. `Xavier`)

When building deep networks (like `[8 - 32 - 64 - 64 - 32 - 16 - 4]`), setting random weights too large causes numbers to **explode** across layers; setting them too small makes signals **shrink to zero** before reaching the output!

Our `ArchitectureSpec` handles this automatically using standard variance-preserving schemes:
- **He Initialization** (default for ReLU-family networks): keeps signal variance steady across ReLU layers by scaling weights proportionally to $\sqrt{2 / n_{\text{in}}}$.
- **Xavier / Glorot Initialization** (used for Tanh/Sigmoid layers and Studio DNN Evolution): balances forward and backward variance proportionally to $\sqrt{1 / n_{\text{in}}}$ or $\sqrt{2 / (n_{\text{in}} + n_{\text{out}})}$.

---

### 6. Fitness Function Math (`ai/fitness.py`)

How do we turn a Flappy Bird run into a fair evolutionary score? If we *only* rewarded passing pipes, Generation 1 (where every bird crashes before Pipe #1) would give every bird fitness `0.0`, leaving evolution blind! Conversely, if we rewarded survival *too* heavily, birds might try to hover near the floor safely without passing pipes.

`FitnessTracker` solves both problems cleanly with two terms updated only while `alive == True`:

$$\text{Fitness} = \min\!\Big(10000.0,\;\; \sum_{\text{alive steps}} 0.015 \;+\; 10.0 \times \text{pipes\_passed}\Big)$$

- **Early-generation signal (`+0.015` per frame = `0.90` fitness/second at `60` FPS):** Separates a bird that dives straight into the ground (`0.4 s` $\rightarrow$ `0.36` fitness) from one that flies smoothly toward Pipe #1 (`2.0 s` $\rightarrow$ `1.80` fitness).
- **Pipe breakthrough dominance (`+10.0` per unique pipe passed):** Passing just **1 pipe** (`+10.0`) outweighs over `11` seconds of empty-air survival—forcing evolution to prioritize threading gaps cleanly, while deduplication prevents double-counting the same pipe and `finalize()` locks fitness permanently upon death.

---

### 7. Supervised Loss, Backpropagation & Optimizers (`Mode B` Only)

Inside the **Deep Neural Network Lab**, every training iteration measures error using a **loss function** and updates parameters via the **calculus chain rule**:

- **Mean Squared Error (`mse`):** $L = \frac{1}{N}\sum (\hat{y} - y)^2$ — natural for continuous `waves` regression.
- **Binary Cross-Entropy (`bce`):** $L = -\frac{1}{N}\sum \big[y\log(\hat{y}) + (1-y)\log(1-\hat{y})\big]$ — sharp penalty when confident binary predictions are wrong.
- **Categorical Cross-Entropy (`cce`):** $L = -\frac{1}{N}\sum_c y_c\log(\hat{y}_c)$ — pairs naturally with Softmax for multi-class `clusters` and `rings`.

#### Hand-Worked Example B: 1 Complete Backpropagation Weight Update

Imagine the tiniest possible 1-weight linear neuron predicting a single target value $y_{\text{true}} = 1.0$:
- Input $x = 2.0$, current weight $w = 0.30$, bias $b = 0.0$, learning rate $\eta = 0.10$.

1. **Forward Pass:**
   $$\hat{y} = w \cdot x = (0.30)(2.0) = 0.60$$
2. **Compute Squared Error Loss:**
   $$L = (\hat{y} - y_{\text{true}})^2 = (0.60 - 1.00)^2 = (-0.40)^2 = 0.16$$
3. **Backpropagate via the Chain Rule:**
   How much does loss change if prediction changes? $\frac{\partial L}{\partial \hat{y}} = 2(\hat{y} - y_{\text{true}}) = 2(-0.40) = -0.80$.
   How much does prediction change if weight changes? $\frac{\partial \hat{y}}{\partial w} = x = 2.0$.
   Multiply them together:
   $$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w} = (-0.80)(2.0) = -1.60$$
4. **Gradient Descent Update (`w_new = w_old - lr * grad`):**
   $$w_{\text{new}} = 0.30 - (0.10)(-1.60) = 0.30 + 0.16 = 0.46$$
5. **Verify Error Shrank:** With $w = 0.46$, the new prediction is $(0.46)(2.0) = 0.92$, and the new loss drops from `0.16` down to $(0.92 - 1.0)^2 = \mathbf{0.0064}$!

Mode B lets you train with three real optimizers (`dnn/optimizers.py`):
- **SGD:** Direct step $w \leftarrow w - \eta \nabla w$.
- **SGD + Momentum:** Accumulates velocity across steps to glide smoothly through flat regions and dampen oscillation.
- **Adam** (default, `lr = 0.006`): Tracks both smoothed gradients (1st moment) and squared gradient scales (2nd moment) per parameter for fast, stable deep-network convergence.

---

## 🛠️ How Neural Networks Are Made

Whether you train a network with evolutionary selection or gradient descent, building a reliable neural system follows **five modular engineering stages**:

```mermaid
flowchart TB
    S1["1. Clean Inputs & Contracts<br/>Convert raw state or data into bounded<br/>float arrays (no NaN / Inf)"]
    S2["2. Network Representation<br/>• NEAT: Node + Connection Genome DAG<br/>• DNN: Dense weight matrices W[l], biases b[l]"]
    S3["3. Traceable Forward Pass<br/>Execute in topological / layer order and<br/>save intermediate z and a snapshots"]
    S4["4. Objective Evaluation<br/>• Evolution: Episode FitnessTracker<br/>• Supervised: Loss against targets y_true"]
    S5["5. Parameter Improvement Loop<br/>• Evolution: Elitism + Crossover + Mutation<br/>• Supervised: Backprop + Adam / Momentum / SGD"]

    S1 --> S2 --> S3 --> S4 --> S5
    S5 -->|"Better Weights / Topology"| S2
```

1. **Decouple World State from AI Logic:** Never wire raw UI coordinates or keyboard events into a brain. Define a stable observation contract first (`observation_schema.py`).
2. **Make Forward Computation Observable:** A visualizer should *never* re-run an approximation of the network on the side. Capture exact per-neuron `z`, `a`, and contribution arrays directly inside the real forward pass (`ForwardTrace` / activation-tracking snapshot).
3. **Isolate Environments During Population Evaluation:** Every genome in a generation needs its own independent bird, pipes, collision detector, and `FitnessTracker` so sibling genomes never leak mutable state into one another.
4. **Never Block the UI Thread:** Run multi-genome evaluation or multi-epoch gradient training on a coordinated background worker and pass immutable read-only snapshots to Pygame on the main thread.

---

## 📖 How I Built `NEURAL PLAYGROUND`

This codebase was architected across four disciplined phases so each layer remained clean, testable, and reusable:

```mermaid
flowchart LR
    P1["Phase 1<br/>Flappy Simulation<br/>game/, core/, observation/,<br/>controllers/"]
    --> P2["Phase 2<br/>NEAT Engine<br/>ai/, storage/,<br/>config/neat_config.txt"]
    --> P3["Phase 3<br/>Live Visualizer<br/>visualization/,<br/>activation tracking + particles"]
    --> P4["Mode B + Studio<br/>dnn/, Deep NN Lab,<br/>Neural Evolution Studio"]
```

1. **Phase 1 — Deterministic Flappy Bird Simulation:** Built fixed-timestep physics (`1/60 s`), fair randomized pipe spawning (`max_gap_delta = 210.0`), circle-vs-pipe collision geometry, JSON persistent best scores, an abstract controller interface (`controllers/`), and normalized 5-feature observation extraction—all running identically with or without a window.
2. **Phase 2 — Real NEAT Neuroevolution Engine:** Wired `neat-python` (`2.0.0+`) into isolated per-genome environments managed by a background training engine with pause/resume/speed controls (`1x` through `MAX`), deterministic generation pipe seeding, champion archiving, and checkpoint save/load recovery.
3. **Phase 3 — Interactive Neural Visualization Engine:** Built an exact feed-forward activation-tracking evaluator tested to match `neat-python`'s outputs within tight floating-point tolerance, alongside camera pan/zoom, topological node layout, weight-scaled connection curves, signal particles, and node/connection inspectors.
4. **Phase 4 — Deep Neural Network Lab & Neural Evolution Studio:** Implemented a pure-NumPy dense neural network engine (`dnn/`) supporting 7 activations, 3 losses, 3 optimizers, gradient diffs, 5 architecture presets, and two full-screen laboratories: **Mode B (Backpropagation Lab)** and **Neural Evolution Studio** (`[5-16-32-16-1]` evolving live from Generation 1).

---

## ⚙️ How the Project Works

### Repository Architecture (`109` Python Files • `20,442` Total Lines)

| Directory | Purpose | Key Files / Responsibilities |
| :--- | :--- | :--- |
| `core/` | App shell & loop | `application.py` (mode transitions), `clock.py` (fixed `dt`), `state_manager.py`, `event_manager.py`, `diagnostics.py` |
| `game/` | Simulation engine | `environment.py`, `bird.py`, `physics.py`, `pipe.py`, `pipe_manager.py`, `collision.py`, `scoring.py`, `game_renderer.py` |
| `observation/` | Sensory extractor | `observation_schema.py`, `observation_manager.py` — validates and normalizes the 5 AI inputs |
| `controllers/` | Action interface | Abstract `Action` dispatch cleanly separating human keyboard presses from AI controller decisions |
| `ai/` | NEAT engine | `neat_engine.py`, `genome_controller.py`, `network_adapter.py`, `population_manager.py`, `fitness.py`, `evolution.py`, `training_manager.py`, `live_demo.py`, `champion_manager.py` |
| `dnn/` | Deep NN & Studio Evo | `model.py`, `architecture.py`, `activations.py`, `losses.py`, `optimizers.py`, `datasets.py`, `trainer.py`, `neuroevolution.py` |
| `visualization/` | Real-time network UI | `network_data_adapter.py`, `network_topology.py`, `network_layout.py`, `network_renderer.py`, `dnn_renderer.py`, `dnn_stepper.py`, `signal_animation.py`, `camera.py`, `panels/` |
| `ui/` | Screens & dashboards | `main_menu.py`, `neural_evolution_studio.py`, `neural_network_lab.py`, `training_dashboard.py`, `deep_nn_lab.py`, `live_demo_hud.py`, `settings_menu.py`, `hud.py` |
| `storage/` | JSON & checkpoints | `score_manager.py`, `settings_manager.py`, `checkpoint_manager.py`, `genome_manager.py`, `training_history.py`, `dnn_storage.py` |
| `config/` | Runtime tuning | `settings.json` (window, difficulty presets, physics) and `neat_config.txt` (NEAT evolutionary rules) |
| `audio/` & `assets/` | Media & sound | Procedural sound/media integration and assets |
| `tests/` | Automated pytest suite | Unit & integration tests for physics, collisions, scoring, observations, NEAT equivalence, checkpoints, DNN backprop, and evolution |

### Runtime Decision Loop (Per Simulation Step)

```mermaid
sequenceDiagram
    participant Env as FlappyEnvironment (dt = 1/60s)
    participant Obs as ObservationManager
    participant Net as Active Network (NEAT or DNN)
    participant Vis as Immutable Snapshot
    participant UI as Pygame Renderer (Main Thread)

    loop Fixed Simulation Step
        Env->>Obs: Read bird Y, VY and next pipe gap
        Obs->>Net: Pass validated [I0, I1, I2, I3, I4]
        Net->>Net: Compute hidden activations + output neuron
        Net->>Vis: Emit weights, biases, z, a, and decision
        alt output >= 0.50
            Net->>Env: Action = JUMP (vy = -380.0 px/s)
        else output < 0.50
            Net->>Env: Action = DO NOTHING
        end
        Env->>Env: Update physics, pipes, collisions, FitnessTracker
    end
    Vis-->>UI: Render live game viewport + neural signals smoothly
```

---

## 🎛️ Configuration, Presets & Hyperparameters

### 1. Flappy Bird Difficulty Presets (`config/settings.json`)

| Difficulty | Pipe Speed (`px/s`) | Pipe Gap (`px`) | Pipe Spacing (`px`) | Default? |
| :--- | :---: | :---: | :---: | :---: |
| `easy` | `210.0` | `195.0` | `360.0` | Optional |
| `normal` | `250.0` | `165.0` | `320.0` | Optional |
| `hard` | `300.0` | `140.0` | `285.0` | Active default in `config/settings.json` |

### 2. Neural Evolution Studio Presets (`dnn/neuroevolution.py`)

All Studio presets share the exact same **5 Flappy Bird inputs $\rightarrow$ 1 jump sigmoid output**:

| Preset Key | Architecture Name | Dimensions | Hidden Activations -> Output | Population Default |
| :--- | :--- | :--- | :--- | :---: |
| `compact` | `Compact Deep [5-12-16-8-1]` | `5 -> 12 -> 16 -> 8 -> 1` | `tanh -> relu -> tanh -> sigmoid` | `80` genomes (`elite_count = 6`) |
| `standard` *(default)* | `Deep 4L [5-16-32-16-1]` | `5 -> 16 -> 32 -> 16 -> 1` | `tanh -> relu -> tanh -> sigmoid` | `80` genomes (`crossover_rate = 0.75`) |
| `wide` | `Deep 5L [5-24-48-24-12-1]` | `5 -> 24 -> 48 -> 24 -> 12 -> 1` | `tanh -> gelu -> relu -> tanh -> sigmoid` | `80` genomes (`weight_mutation_rate = 0.22`) |

### 3. NEAT Hyperparameters (`config/neat_config.txt`)

- **Population:** `pop_size = 100`, `fitness_criterion = max`, `fitness_threshold = 2500.0`, `seed = 42`
- **Topology:** `num_inputs = 5`, `num_outputs = 1`, `num_hidden = 0`, `initial_connection = full_direct`, `feed_forward = True`
- **Structural Mutations:** `conn_add_prob = 0.35`, `conn_delete_prob = 0.15`, `node_add_prob = 0.2`, `node_delete_prob = 0.1`
- **Speciation & Elitism:** `compatibility_threshold = 2.4`, `max_stagnation = 15`, `species_elitism = 2`, `elitism = 2`, `survival_threshold = 0.25`

### 4. Deep Neural Network Lab Presets & Datasets (`dnn/architecture.py` & `dnn/datasets.py`)

| Preset Key | Dimensions | Notes |
| :--- | :--- | :--- |
| `small` | `4 -> 8 -> 8 -> 2` | Fast starter classification network (`relu`, `tanh`, `softmax`) |
| `medium` | `8 -> 16 -> 32 -> 16 -> 4` | Balanced 5-layer network using `relu` & `gelu` |
| `large` *(default)* | `8 -> 32 -> 64 -> 64 -> 32 -> 16 -> 4` | `7` total layers, `220` neurons, `9,236` trainable parameters |
| `very_deep` | `8 -> 32 -> 64 -> 64 -> 64 -> 64 -> 32 -> 16 -> 4` | `9`-layer deep stack mixing `relu`, `gelu`, `leaky_relu`, `tanh`, `softmax` |
| `custom` | `8 -> 24 -> 24 -> 4` | Freely editable via UI (`add/remove/resize` layers & cycle activations; save/load JSON) |

- **Built-in Synthetic Datasets (`dnn/datasets.py`):**
  - `clusters` — Nonlinear radial/angular spiral Gaussian multi-class classification
  - `rings` — Radial concentric ring classification shells
  - `waves` — Smooth nonlinear multi-target wave regression in `[0, 1]`
- **Default Training Config (`DNNTrainingConfig`):** `dataset = "clusters"`, `loss = "cce"`, `optimizer = "adam"`, `learning_rate = 0.006`, `batch_size = 32`, `epochs = 40`, `val_ratio = 0.25`

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+** (tested cleanly on Windows)
- Packages in [requirements.txt](requirements.txt): `pygame>=2.6.0`, `numpy>=1.26.0`, `neat-python>=2.0.0`, `pytest>=8.0.0`

### 1. Create Environment & Install Dependencies (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch Options (`main.py`)

```powershell
# Launch the Main Menu (default)
python main.py

# Jump straight into Neural Evolution Studio (starts a Fresh Experiment automatically)
python main.py --studio

# Jump straight into the Independent Deep Neural Network Lab (Mode B)
python main.py --dnn
```

### 3. Keyboard & Mouse Controls

| Input | Action |
| :--- | :--- |
| `SPACE` / `UP ARROW` | Jump (in Human Simulation mode) |
| `ENTER` | Start / Confirm selection |
| `ESC` | Pause / Resume or Return |
| `R` | Restart current episode / run |
| `F11` | Toggle Fullscreen (`1280x720` logical scaling preserved without distortion) |
| **Mouse Drag + Scroll Wheel** | Pan & zoom inside Neural Network Visualizers |
| **Click Neuron / Connection** | Open mathematical inspector (`z`, `b`, `w`, `a`, activation, gradient update) |

### 4. Run Automated Tests

```powershell
pytest -v
```

---

## 💡 Common Misconceptions & Glossary

### 5 Common Beginner Myths (Cleared Up Right Here)

1. **"The AI looks at the screen pixels."**
   *Reality:* It doesn't read screenshots! It reads **5 normalized game-state floats** (`ObservationManager`) directly from physics coordinates—making training thousands of times faster and clearer to inspect.
2. **"Deep NN Lab (Mode B) controls the bird."**
   *Reality:* **Mode B is completely independent** and trains on synthetic datasets (`clusters`, `rings`, `waves`) using gradient descent. Flappy Bird is controlled strictly by **NEAT** (`ai/`) or **Studio DNN Neuroevolution** (`dnn/neuroevolution.py`).
3. **"If fitness drops in Generation 7, the code is broken."**
   *Reality:* Real evolutionary search explores risky mutations; some offspring perform worse than their parents, and average fitness fluctuates naturally across generations.
4. **"Activation functions are optional decoration."**
   *Reality:* Without nonlinear activations like `relu`, `tanh`, or `sigmoid`, deep layers mathematically collapse into one linear hyperplane and cannot solve curved problems like `rings` or tricky pipe sequences.
5. **"Faster FPS means the bird falls faster."**
   *Reality:* Physics uses a fixed $\Delta t = 1/60\text{ s}$ step (`core/clock.py`). Speed buttons (`1x`, `2x`, `5x`, `10x`, `MAX`) run *more deterministic steps per second* rather than warping gravity!

### Beginner's Glossary

| Term | Plain-English Definition |
| :--- | :--- |
| **Genome** | One candidate neural network blueprint in an evolutionary population (nodes, connections, weights, and biases) |
| **Species (NEAT)** | A cluster of genomes sharing similar network structure so novel mutations aren't crushed before fine-tuning their weights |
| **Fitness** | Honest numerical score measuring survival and pipe progress (`0.015/step + 10.0/pipe`) |
| **Weighted Sum ($z$)** | Raw pre-activation score inside a neuron: $\sum (w_i x_i) + b$ |
| **Activation ($a$)** | Final neuron output after applying activation $f(z)$ |
| **Forward Pass** | Evaluating inputs layer-by-layer from `Input` $\rightarrow$ `Hidden` $\rightarrow$ `Output` |
| **Backpropagation** | Applying the calculus chain rule backward from Loss to compute how much each weight contributed to an error |
| **Epoch** | One full pass through every training batch in Mode B's dataset |
| **Overfitting** | When **Train Loss** keeps falling but **Val Loss** stops improving or rises—meaning the network memorized training points instead of learning the general rule |

---

## 📚 Further Reading & Project Documentation

Ready to study the code or build this entire project yourself from an empty directory? Explore the full self-learning textbook and technical architecture guides included in this repository:

- 📘 **[NEURAL PLAYGROUND Complete Self-Learning Development Guide](NEURAL_PLAYGROUND_COMPLETE_DEVELOPMENT_GUIDE.md)** — Beginner-to-advanced step-by-step textbook explaining how to create every folder, file, math formula, and test from scratch
- 🏗️ **[System Architecture](docs/architecture.md)** — Module boundaries across simulation, AI, visualization, and storage
- 🎮 **[Game Mechanics & Physics](docs/game_mechanics.md)** — Fixed timestep updates, pipe spawning rules, collisions, and scoring
- 🧬 **[NEAT Architecture](docs/neat_architecture.md)** — Config validation, genome controllers, and observation integration
- 🔄 **[Training System](docs/training_system.md)** — Background workers, multi-agent lifecycles, and speed control
- 🏆 **[Fitness Function](docs/fitness_function.md)** — Reward shaping rationale and anti-exploit guards
- 💾 **[Checkpoint & Genome Storage](docs/checkpoint_system.md)** — Saving/loading populations and champion recovery
- 🕸️ **[Neural Visualization Architecture](docs/neural_visualization_architecture.md)** — Visualization pipeline and separation of concerns
- ⚡ **[Network Activation Tracking](docs/network_activation_tracking.md)** — Capturing intermediate activations faithfully
- 🗺️ **[Network Layout Engine](docs/network_layout.md)** — Node layering and clean spatial coordinates
- 🎛️ **[Visualization Controls](docs/visualization_controls.md)** — Camera controls, selection, and live inspection tools
