# 🧠 Phase 07: Giving the Goat a Brain (Neural Networks from Scratch)

> *«Up until now, our goats only had 6 physical sliders. Now, we give them an artificial brain made of volume knobs so they can make real decisions: dodging tigers, hunting grass, and conserving energy.»*

---

## 1. Why Our 6 Sliders Hit a Dead End

In **Phases 01 through 06**, our goats were controlled by 6 simple genetic sliders:
* Speed, Turning Agility, Eyesight Range, Grass Attraction, Tiger Fear, and Stamina.

### The Tiger-Grass Dilemma (Where Simple Sliders Break):
Imagine a goat standing in the field:
* There is a juicy clump of **Grass** 50 pixels ahead.
* But a hungry **Tiger** is standing 40 pixels ahead, right in front of the grass!

```
                  🌿 GRASS
                     ▲
                     │ (Attraction pulls FORWARD)
                  🐅 TIGER
                     │
                     │ (Fear pushes BACKWARD)
                     ▼
                  🐐 GOAT
```

Because our old goat only used a simple tug-of-war formula:
$$\text{Steering} = (\text{Grass Attraction} \times \text{Grass Angle}) - (\text{Tiger Fear} \times \text{Tiger Angle})$$

The two forces cancel out! The goat freezes in panic or stumbles right into the tiger's jaws.

### What We Actually Need:
A smart goat needs to do something non-linear, like:
> *"If the tiger is close, circle 80 pixels around to the left, wait until the tiger looks away, then sprint for the grass!"*

You cannot write a formula for that with 6 static sliders. **The goat needs a brain.**

---

## 2. What Is an Artificial Brain (Neural Network)?

A neural network is not magic. It is simply a **board of adjustable volume knobs** connecting the goat's **senses** to its **muscles**.

```
 SENSORY ORGANS (Eyes & Ears)           BRAIN CLUSTERS (Hidden Layer)          LEG MUSCLES (Actions)
 ┌──────────────────────────┐           ┌──────────────────────────┐          ┌──────────────────────────┐
 │ [1] Grass Distance       ├──(Knob)──►│                          ├──(Knob)─►│ [1] Steering Wheel       │
 │ [2] Grass Angle          ├──(Knob)──►│   Nerve Node A (Sneak)   ├──(Knob)─►│     (-1 Left to +1 Right)│
 │ [3] Tiger Distance       ├──(Knob)──►│                          │          ├──────────────────────────┤
 │ [4] Tiger Angle          ├──(Knob)──►│   Nerve Node B (Flee)    ├──(Knob)─►│ [2] Speed Throttle       │
 │ [5] Stomach Energy       ├──(Knob)──►│                          ├──(Knob)─►│     (0 Slow to 1 Sprint) │
 │ [6] Left/Right Wall Dist ├──(Knob)──►│   Nerve Node C (Pounce)  ├──(Knob)─►│                          │
 └──────────────────────────┘           └──────────────────────────┘          └──────────────────────────┘
```

---

## 3. How a Single Brain Cell (Neuron) Works

Think of a single artificial neuron as a tiny listening station:

```
Inputs (Sensory Signals)      Volume Knobs (Weights)
   Signal 1 (Tiger Distance) ────► [ × (+2.5) ] ───┐
                                                   │
   Signal 2 (Stomach Energy) ────► [ × (-1.2) ] ───┼──► Sum Signals + Threshold (Bias) ──► Squash Signal ──► Muscle Action
                                                   │
   Signal 3 (Grass Angle)    ────► [ × (+0.8) ] ───┘
```

### The Three Simple Steps:

#### 1. The Volume Knobs (Weights $w$):
* **Turned to $+3.0$ (Strong Excitement)**: *"When you see grass, pump maximum power to the legs!"*
* **Turned to $-3.0$ (Strong Inhibition)**: *"When a tiger is near, shut off forward motion immediately!"*
* **Turned to $0.0$ (Ignored)**: *"This sensor doesn't matter for this muscle."*

#### 2. The Baseline Mood (Bias $b$):
* Even if all sensors are zero, the bias sets the default state.
* A high positive bias means: *"I am hyperactive by default—keep moving unless told otherwise."*
* A negative bias means: *"I stay calm by default—only move when a strong signal arrives."*

#### 3. The Squashing Valve (Activation Functions):
If signals add up to $+500$, the goat's legs would spin at lightspeed and crash. We need a valve to **smoothly squash** the numbers into safe ranges:

* **`Tanh` (Steering Valve)**: Squashes any number into $[-1.0, +1.0]$.
  * $-1.0$ = Hard Left Turn
  * $0.0$ = Go Straight
  * $+1.0$ = Hard Right Turn
* **`Sigmoid` (Throttle Valve)**: Squashes any number into $[0.0, 1.0]$.
  * $0.0$ = Stop / Rest
  * $1.0$ = Maximum Sprint
* **`ReLU` (Hidden Nerve Valve)**: $\max(0, x)$
  * If the signal is positive, let it pass through! If negative, block it completely. This simple one-way gate gives the brain the power to learn non-linear `IF / ELSE` logic!

---

## 4. The 90-Knob Brain Genome

Let's count how many volume knobs our goat's brain has:
* **8 Sensory Inputs** connected to **8 Hidden Nerve Nodes** $= 8 \times 8 = 64\text{ knobs}$
* **8 Hidden Thresholds (Biases)** $= 8\text{ knobs}$
* **8 Hidden Nodes** connected to **2 Leg Muscle Outputs** $= 8 \times 2 = 16\text{ knobs}$
* **2 Output Thresholds (Biases)** $= 2\text{ knobs}$
* **Total = 90 Volume Knobs!**

```
                 ┌──────────────────────────────────────────────┐
                 │ 90-NUMBER GENOME VECTOR                      │
                 │ [Knob 1, Knob 2, Knob 3, ... Knob 90]        │
                 └──────────────────────┬───────────────────────┘
                                        │  Reshape into Brain Matrices
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │ 🐐 GOAT'S ARTIFICIAL BRAIN                   │
                 │ Senses (Eyes) ──► 90 Knobs ──► Legs (Muscles)│
                 └──────────────────────┬───────────────────────┘
                                        │  Survives, eats grass, dodges tigers
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │ 🏆 NATURAL SELECTION (Genetic Algorithm)     │
                 │ Breeds the goats whose knobs worked best!    │
                 └──────────────────────────────────────────────┘
```

---

## 5. What We Are Building in Phase 07:

In Phase 07, we build the clean, pure **NumPy Neural Brain**:
1. **The Brain Class (`neural_net.py`)**: Matrix multiplication $(\mathbf{W}\mathbf{x} + \mathbf{b})$ and squashing functions in pure Python/NumPy.
2. **Vector Flattening & Loading**: Packing the 90 brain knobs into a genome vector and unpacking them back into the brain.
3. **Interactive Brain Inspector (`inspect_brain.py`)**: 
   * A visual tool where you can manually feed sensory inputs (e.g. *"Grass on Left, Tiger on Right, Low Energy"*) and watch the nerve activations and leg muscles react in real time!
