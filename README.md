# rec-llm-user-simulation

LLM-based user simulation for short-video recommender systems using the KuaiRand-1K dataset.

## Overview

This project investigates whether Large Language Models (LLMs) can simulate or forecast user behavior in recommender systems. The focus is short-video recommendation, where user behavior is represented through signals such as **click / valid play** and **long view**.

The project combines exploratory analysis of KuaiRand-1K with LLM-based forecasting experiments and interpretable statistical baselines.

## Main Research Questions

- Can an LLM predict a user's next interaction from their previous behavior?
- How does the amount of user history affect prediction quality?
- Does chronological ordering of interaction history matter?
- How do different LLMs behave under the same forecasting setup?
- Can simple category-based statistical baselines compete with LLM-based predictions?
- How does the LLM perform in a dynamic nowcasting setting where the user history is updated after each interaction?

## Dataset

The experiments use **KuaiRand-1K**, a short-video recommendation dataset containing standard and randomized recommendation logs together with video captions, hierarchical categories, video features, user features, and multiple behavioral feedback signals.

The main prediction targets used in this project are:

- **Click / valid play**
- **Long view**

Raw dataset files are not included in this repository.

## Experiments

The repository contains code and results for:

- Exploratory analysis of standard and random recommendation logs
- LLM-based sequential behavior forecasting
- Prompt-design experiments
- Fixed-candidate evaluation
- Mistral and Qwen model comparisons
- User-history length comparisons
- Blind LLM baseline without personalized history
- Ordered vs. shuffled interaction histories
- First-level category statistical baseline
- Hierarchical category baseline
- Smoothed category baseline
- Validation-based threshold optimization
- Feature-vector baselines
- Dynamic multi-step nowcasting

## Models and Tools

The project was developed in Python and uses tools including:

- Python 3.10
- Pandas
- NumPy
- Jupyter Notebook
- scikit-learn
- Ollama
- OpenAI-compatible API
- Mistral models
- Qwen models

The experiments were run on a remote Linux server with deterministic decoding settings where applicable.

## Key Findings

Some of the main observations from the experiments were:

- More user history did not consistently improve forecasting performance.
- Click behavior was generally easier for the LLM to predict than long-view behavior.
- Shuffling user history had little effect on click prediction but reduced long-view performance, suggesting that temporal information may be more important for deeper engagement.
- LLMs showed a tendency to overpredict positive engagement in several settings.
- Simple category-based statistical baselines were highly competitive and outperformed the LLM in the final nowcasting comparison.

## Repository Structure

The repository currently contains experiment scripts, Jupyter notebooks, trained lightweight baseline models, and CSV files with experiment outputs. Important scripts include:

- `standard_llm_experiment.py` — standard-log LLM forecasting experiments
- `standard_forecasting_experiment.py` — forecasting and history-based evaluation
- `standard_nowcasting_experiment.py` — dynamic nowcasting experiments
- `standard_llm_experiment_smoothed_baseline.py` — smoothed baseline comparison
- `compare_category_baselines.py` — comparison of category-based baselines
- `optimize_category_thresholds.py` — validation-based threshold selection
- `optimize_prior_strength.py` — smoothing/prior-strength tuning
- `standard_feature_vector_dataset.py` — feature-vector dataset preparation
- `train_feature_vector_models.py` — feature-vector model training
- `train_feature_vector_linear_regression.py` — linear-regression baseline experiments
- `random_llm_experiment.py` — experiments based on the random recommendation log

## Notes

This repository contains research code developed as part of an internship project on **Using LLMs to Simulate Users of Recommender Systems**. The code is experimental and reflects an iterative research workflow rather than a production-ready software package.
