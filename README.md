
# Performance Modelling in LLM Inference Serving

## 1. Introduction

This project investigates the performance of Large Language Model (LLM) inference serving systems, particularly focusing on Time to First Token (TTFT), a key performance metric in LLM inference.

We approach this problem through two complementary methods:

- **Mathematical Analysis:** Using queueing theory to investigate the impact of service-time variability on expected TTFT.
- **Machine Learning Analysis:** Using an XGBoost regression model (XGBRegressor) to predict TTFT based on inference workload characteristics.

## 2. LLM Inference Serving

### What is LLM Inference Serving?

LLM inference refers to the process of using a trained language model to generate a response to a given input prompt.

LLM inference serving refers to the system responsible for receiving, scheduling, processing, and responding to inference requests from multiple users while managing shared computational resources.

### Why is LLM Inference Serving Important?

With the increasing adoption of LLM applications, companies are increasingly shifting their attention towards improving inference serving performance alongside developing more powerful models.

Once a model is trained and deployed, it must continuously process requests from potentially millions of users. This introduces challenges related to:

- Increasing inference demand and concurrent user requests.
- High computational and operational costs.
- Efficient utilization of GPU resources.
- Maintaining low response latency and quality of service.
- Scaling inference infrastructure to accommodate dynamic workloads.

Therefore, developing powerful models alone is not sufficient. Serving these models efficiently, cost-effectively, and at scale is equally important.

Performance modelling helps us understand and predict inference system behaviour, enabling better resource allocation and workload scheduling decisions.

## 3. LLM Inference Phases and Architecture

### 3.1 Inference Phases

The LLM inference process consists of two main phases:

| Phase | Description |
|---|---|
| Prefill | Processes the input tokens, constructs the KV cache, and generates the first output token. |
| Decoding | Generates the remaining output tokens sequentially until a stopping condition is reached. |

The KV cache can be thought of as a set of notes the model keeps from previous tokens to avoid repeating the same computations when generating subsequent tokens.

### 3.2 Performance Metrics

The performance of LLM inference serving is measured using two key metrics:

- **Time to First Token (TTFT):** The time between the arrival of an inference request and the generation of its first output token.
- **Time Per Output Token (TPOT):** The average time taken to generate each subsequent output token during the decoding phase.

In a simplified queueing model:

**TTFT ≈ Queueing Delay + Prefill Service Time**

Both metrics must satisfy defined performance targets known as Service Level Objectives (SLOs).

### 3.3 Traditional Inference Serving Architecture

Traditionally, both prefill and decoding phases share the same GPU resources.

```mermaid
flowchart LR
    A[Incoming Requests] --> B[Request Queue]
    B --> C

    subgraph GPU[Shared GPU Resources]
        C[Prefill] --> D[Decoding]
    end

    D --> E[Response]
```

This creates competition for computational resources and introduces interference between the two phases:

- Large prefill workloads can slow down decoding, increasing TPOT.
- Decoding workloads can delay incoming prefill requests, increasing TTFT.

### 3.4 Disaggregated Inference Serving — DistServe

To address this problem, DistServe [1], published in 2024, proposes separating the prefill and decoding phases onto different GPU resources.

```mermaid
flowchart LR
    A[Incoming Requests] --> B[Request Queue]

    B --> C[Prefill GPU]
    C -->|KV Cache Transfer| D[Decoding GPU]
    D --> E[Response]
```

This architecture reduces interference between the two phases and allows their computational resources to be allocated and optimized more independently.

DistServe aims to maximize goodput, which represents the rate of requests served while satisfying the specified TTFT and TPOT service level objectives.

## 4. Motivation and Introduction to Our Work

### 4.1 Limitations of the Simplified Analytical Model

In reviewing the mathematical analysis presented in DistServe [1], we identified two simplifying assumptions.

| Analytical Assumption | Real-World Inference Serving |
|---|---|
| Deterministic service time | Requests have varying input token lengths, resulting in variable prefill service times. |
| Single-server queueing model | Large-scale inference systems often distribute concurrent user requests across multiple inference instances. |

The simplified prefill analysis in DistServe uses an M/D/1 queueing model. However, assuming constant service times does not fully capture the variability of real-world inference workloads.

### 4.2 Mathematical Analysis

Inspired by the queueing framework presented in *A Queueing Theoretic Perspective on Low-Latency LLM Inference with Variable Token Length* [2], we extend the M/D/1 analytical model to an M/G/1 queueing model.

| Model | Arrival Process | Service Time | Servers |
|---|---|---|---|
| M/D/1 | Poisson | Deterministic | 1 |
| M/G/1 | Poisson | General distribution | 1 |
| M/G/c | Poisson | General distribution | c |

The primary objective of our mathematical analysis is to investigate how variability in prefill service times influences expected TTFT under different workload conditions.

For the scope of this project, we focus on service-time variability while maintaining a single-server assumption. Extending the analysis to a multi-server queueing model remains a potential direction for future work.

### 4.3 Machine Learning Analysis

In addition to mathematical analysis, we investigate a data-driven approach to predicting TTFT using an Extreme Gradient Boosting regression model (XGBRegressor).

While mathematical analysis helps explain how service-time variability influences expected TTFT, machine learning enables us to predict TTFT based on multiple workload characteristics.

Together, these approaches provide complementary perspectives on LLM inference serving performance.

## References

[1] **DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving**

USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2024.

https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf

[2] **A Queueing Theoretic Perspective on Low-Latency LLM Inference with Variable Token Length**

arXiv, 2024.

https://arxiv.org/abs/2407.05347
