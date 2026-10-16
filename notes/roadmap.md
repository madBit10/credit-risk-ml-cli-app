---
name: Learning Roadmap
description: Full 7-8 month agile roadmap to become a world-class ML Engineer + Data Engineer + AI Engineer
type: project
---

## Goals
- ML Engineer + Data Engineer + AI Engineer
- Target: all company types (startups, big tech, consulting) — Canada job market
- Timeline: 7-8 months (agile — adjust as needed)
- Time: 2-4 hrs weekdays, 6-8 hrs weekends

## This is a living roadmap — changes are expected and welcome.

---

## Month 1 — ML Foundations ✅ COMPLETE

### Week 1: Python, Git, EDA, Classification Basics ✅
```
Day 1 ✅ Python basics, Git setup, project structure, CLI
Day 2 ✅ EDA — 5 questions, df.info(), df.describe(), missing values
Day 3 ✅ Preprocessing — median imputation, label encoding, one hot encoding, scaling
Day 4 ✅ Train/test split, Random Forest — concepts + code
Day 5 ✅ class_weight='balanced', confusion matrix, recall vs accuracy
```

### Week 2: Logistic Regression, XGBoost, Model Comparison ✅
```
Day 1 ✅ Logistic Regression — sigmoid, coefficients, when to use
Day 2 ✅ XGBoost — boosting vs bagging, scale_pos_weight, learning_rate
Day 3 ✅ Compare all 3 models — metrics table, false alarms, missed defaulters
Day 4 ✅ Logging, pickle, JSON, file paths, project structure
Day 5 ✅ Project 1 — polish, push to GitHub ✅
```

### Week 3: Cross Validation, GridSearchCV, Sklearn Pipelines ✅
```
Day 1 ✅ Cross Validation — KFold vs StratifiedKFold, why CV beats single split
Day 2 ✅ GridSearchCV — param grid, n_jobs, best_params_, best_estimator_
Day 3 ✅ Sklearn Pipelines — what, why, data leakage prevention
Day 4 ✅ Apply CV + GridSearch + Pipeline to Project 1
Day 5 ✅ Revision + interview Q&A
```

### Week 4: Regression ✅
```
Day 1 ✅ Linear Regression — classification vs regression, MAE, RMSE, R²
Day 2 ✅ Ridge Regression — regularization, alpha, penalty for large weights
Day 3 ✅ Lasso Regression — zero out weights, feature selection
Day 4 ✅ ElasticNet concept — combines Ridge + Lasso
Day 5 ✅ Project 2 training pipeline — push to GitHub 🔶 (prediction pipeline pending)
```

Project 1 ✅ Credit Risk Classification (Finance)
Project 2 🔶 Loan Amount Prediction (Finance — prediction pipeline pending)

---

## Month 2 — Advanced ML + Unsupervised Learning

**Approach: Learn concept → apply to project same day**

### Week 1: Overfitting, Underfitting, Bias-Variance, SVM, Naive Bayes
```
Day 1 ✅ Learn: Overfitting + Underfitting + Bias-Variance
         Apply: Add SVM to Project 1 — compare with RF, XGBoost, LR
Day 2:   Learn: SVM deep dive (kernel trick, math, code)
         Apply: Tune SVM on credit risk dataset, add to model comparison
Day 3:   Learn: Naive Bayes deep dive (math, code, text classification)
         Apply: Add Naive Bayes to Project 1 — full 4-model comparison table
Day 4:   Practice questions + interview Q&A on all Week 1 concepts
Day 5:   Push Project 1 updates + revision + prep for Week 2
```

### Week 2: Outliers, Feature Engineering, SMOTE
```
Day 1:   Learn: Outliers — what, why, IQR, Z-score detection
         Apply: Detect outliers in Project 2 (loan amount dataset)
Day 2:   Learn: Outlier removal techniques
         Apply: Remove outliers from Project 2 — retrain, compare metrics
Day 3:   Learn: Feature Engineering — new features, binning, interactions
         Apply: Engineer features for Project 2 + setup Project 3 dataset
Day 4:   Learn: SMOTE — imbalanced datasets, how it works, code
         Apply: Apply SMOTE to Project 3 dataset
Day 5:   Finish Project 2 — prediction_pipeline.py + --predict CLI + push
```

### Week 3: Clustering — K-Means, DBSCAN
```
Day 1:   Learn: Unsupervised learning + K-Means layman + concepts
         Apply: Setup Project 3 structure + preprocessing pipeline
Day 2:   Learn: K-Means deep dive — centroids, Elbow Method + code
         Apply: Run K-Means on Project 3 — customer segmentation
Day 3:   Learn: DBSCAN + Silhouette Score
         Apply: Compare K-Means vs DBSCAN on Project 3 data
Day 4:   Learn: Revision + interview Q&A on clustering
         Apply: Train RF, XGBoost, Naive Bayes on Project 3 — compare models
Day 5:   Push Project 3 progress + prep for Week 4
```

### Week 4: SHAP Values + Finish Project 3
```
Day 1:   Learn: SHAP — model explainability layman + concepts
         Apply: Add SHAP to Project 1 (credit risk) — generate plots
Day 2:   Learn: SHAP deep dive — force plots, summary plots
         Apply: Add SHAP to Project 3 (customer churn)
Day 3:   Apply: Project 3 — add prediction pipeline + --predict CLI
Day 4:   Apply: Project 3 — polish, READMEs, test everything
Day 5:   Push Project 3 complete ✅ + full Month 2 revision
```

Project 3: Customer Churn (E-commerce)
- Adds: outlier detection, feature engineering, SMOTE, SHAP values
- Bonus: K-Means customer segmentation as an extra analysis layer
- SVM + Naive Bayes covered as concepts (no dedicated project needed)

---

## Month 3 — SQL + Databases + Data Engineering

**Approach: Learn concept → apply to Project 4 dataset same day**

### Week 1: SQL Fundamentals
```
Day 1:   Learn: What is SQL, setup PostgreSQL, SELECT, WHERE, ORDER BY
         Apply: Query Project 4 (disease risk) dataset in PostgreSQL
Day 2:   Learn: JOINs — INNER, LEFT, RIGHT, FULL
         Apply: Join patient tables in Project 4 database
Day 3:   Learn: GROUP BY, HAVING, aggregate functions
         Apply: Aggregate disease stats from Project 4 data
Day 4:   Learn: Subqueries — nested queries
         Apply: Write subqueries on Project 4 dataset
Day 5:   Revision + interview Q&A + push SQL scripts to GitHub
```

### Week 2: Advanced SQL + SQLAlchemy
```
Day 1:   Learn: CTEs — cleaner than subqueries
         Apply: Rewrite Project 4 queries using CTEs
Day 2:   Learn: Window functions — ROW_NUMBER, RANK, LAG, LEAD
         Apply: Rank patients by risk score using window functions
Day 3:   Learn: Indexes — speed up queries
         Apply: Add indexes to Project 4 database tables
Day 4:   Learn: SQLAlchemy — connect Python to PostgreSQL
         Apply: Replace CSV loading in Project 4 with SQLAlchemy
Day 5:   Revision + interview Q&A + push changes
```

### Week 3: Replace CSV with PostgreSQL
```
Day 1:   Learn: Database schema design for ML
         Apply: Design full schema for Project 4
Day 2:   Learn: Data loading patterns
         Apply: Load full Project 4 dataset into PostgreSQL — no more CSV
Day 3:   Learn: Reading from DB in Python pipeline
         Apply: Update Project 4 train pipeline — reads from PostgreSQL
Day 4:   Learn: Storing predictions in DB
         Apply: Update Project 4 predict pipeline — stores results in PostgreSQL
Day 5:   Test full pipeline — DB → train → predict → store → push
```

### Week 4: Apache Airflow + Finish Project 4
```
Day 1:   Learn: Airflow — orchestration, DAGs, tasks, concepts
         Apply: Setup Airflow for Project 4
Day 2:   Learn: Airflow deep dive — operators, scheduling, triggers
         Apply: Build retraining DAG for Project 4
Day 3:   Learn: Airflow scheduling — cron expressions
         Apply: Schedule Project 4 to retrain every week automatically
Day 4:   Apply: Project 4 — add all models (RF, XGBoost, SVM, Naive Bayes)
Day 5:   Apply: Project 4 — polish, test, push to GitHub ✅
```

Project 4: Disease Risk Prediction (Healthcare + PostgreSQL + Airflow)

---

## Month 4 — MLOps + Development

**Approach: Learn concept → immediately apply to existing projects + build Project 5**

### Week 1: FastAPI
```
Day 1:   Learn: What is API, REST, FastAPI — concepts
         Apply: Setup FastAPI project structure for Project 1
Day 2:   Learn: FastAPI deep dive — endpoints, Pydantic, request/response
         Apply: Build /train, /predict, /health for Project 1
Day 3:   Learn: FastAPI testing — pytest, test client
         Apply: Convert Project 2 to FastAPI + test both
Day 4:   Apply: Start Project 5 — Sports Performance — FastAPI structure from day one
Day 5:   Test Projects 1, 2, 5 APIs — all endpoints working + push
```

### Week 2: MLflow
```
Day 1:   Learn: MLflow — experiment tracking, runs, artifacts
         Apply: Add MLflow to Project 1
Day 2:   Learn: MLflow model registry — versioning, staging, production
         Apply: Add MLflow to Project 2
Day 3:   Learn: MLflow UI — compare experiments visually
         Apply: Convert Projects 3 + 4 to FastAPI + add MLflow
Day 4:   Apply: Add MLflow to Project 5 — track all Sports Performance experiments
Day 5:   Test all 5 projects — API + MLflow working + push
```

### Week 3: Docker + Docker Compose
```
Day 1:   Learn: Docker — containerization layman + concepts
         Apply: Write Dockerfile for Project 1
Day 2:   Learn: Docker deep dive — images, containers, commands
         Apply: Dockerize Projects 1 + 2
Day 3:   Learn: Docker Compose — multiple services together
         Apply: Dockerize Projects 3 + 4 (app + PostgreSQL together)
Day 4:   Apply: Dockerize Project 5 + Project 6 (NN)
Day 5:   Test all containers — runs on any machine + push
```

### Week 4: CI/CD + Finish Project 5
```
Day 1:   Learn: GitHub Actions — CI/CD, pipelines, triggers
         Apply: Add CI/CD to Project 1
Day 2:   Learn: GitHub Actions deep dive — workflows, jobs, steps
         Apply: Add CI/CD to Projects 2, 3, 4
Day 3:   Learn: Monitoring + drift detection
         Apply: Add monitoring to Project 5
Day 4:   Apply: Finish Project 5 — Sports Performance — all MLOps complete
Day 5:   Push Project 5 ✅ + test all projects deployable + push
```

Project 5: Sports Performance Prediction (Sports — full MLOps stack)

**By end of Month 4 — ALL projects are deployable:**
- Projects 1-4, 6: FastAPI + Docker + MLflow added
- Project 5: Built with full MLOps from day one
- Every project has /train, /predict, /health endpoints
- Every project is containerized and trackable

---

## Month 5 — Deep Learning + Neural Networks

**Approach: Learn DL concept → immediately build Project 6 or Project 8**

### Week 1: Neural Network Fundamentals
```
Day 1:   Learn: Neural Networks — neurons, layers, activation functions
         Apply: Setup Project 6 — NN Risk Detection — PyTorch project structure
Day 2:   Learn: Forward pass + loss functions
         Apply: Build first NN layer in Project 6 — forward pass working
Day 3:   Learn: Backpropagation + gradient descent
         Apply: Train loop in Project 6 — model learns for first time
Day 4:   Learn: Dropout, batch normalization, early stopping
         Apply: Add regularization to Project 6 — prevent overfitting
Day 5:   Revision + interview Q&A + push Project 6 progress
```

### Week 2: Build + Finish Project 6
```
Day 1:   Learn: PyTorch datasets, dataloaders, train/val split
         Apply: Full training pipeline in Project 6
Day 2:   Learn: Hyperparameter tuning for NNs — learning rate, batch size, layers
         Apply: Tune Project 6 — find best architecture
Day 3:   Apply: Compare Project 6 NN vs RF vs XGBoost — same metrics
         Understand when DL wins and when it doesn't
Day 4:   Apply: Project 6 — prediction pipeline + CLI + FastAPI + Docker
Day 5:   Push Project 6 ✅ + revision
```

### Week 3: CNN — Convolutional Neural Networks
```
Day 1:   Learn: CNN layman — convolutions, pooling, feature maps
         Apply: Setup Project 8 — Image Classification — PyTorch structure
Day 2:   Learn: CNN architecture — filters, stride, padding
         Apply: Build CNN architecture in Project 8
Day 3:   Learn: Training CNNs — data augmentation, normalization
         Apply: Train Project 8 on image dataset
Day 4:   Learn: Evaluating CNNs — accuracy, confusion matrix, visualize filters
         Apply: Evaluate + tune Project 8
Day 5:   Push Project 8 progress + revision
```

### Week 4: RNN/LSTM + Transformer Overview + Finish Project 8
```
Day 1:   Learn: RNN — sequence data, time series
         Apply: Note where RNN would improve Project 8 (concept only)
Day 2:   Learn: LSTM — fixes RNN memory problem
         Apply: Understand LSTM architecture (concept + code reading)
Day 3:   Learn: Transformer overview — attention mechanism
         Apply: Understand why transformers replaced RNNs for NLP
Day 4:   Apply: Project 8 — add transfer learning, polish, prediction pipeline
Day 5:   Push Project 8 ✅ + full Month 5 revision + interview Q&A
```

Project 5.5 ✅ CONFIRMED: Neural Network Fraud/Risk Detection
- Feedforward NN on tabular data (finance domain — connects to Project 1)
- Compare: NN vs RF vs XGBoost — which wins and why
- Framework: PyTorch
Project 7 ✅ CONFIRMED: Image Classification (CNN — moved here from bonus)

---

## Month 6 — NLP + AI Engineering + Stack Overflow Part 1

**Approach: Learn NLP/AI concept → immediately apply to Project 7 (Stack Overflow)**

### Week 1: NLP Basics
```
Day 1:   Learn: NLP concepts + text preprocessing (stopwords, stemming, lemmatization)
         Apply: Setup Project 7 — Stack Overflow — load data + EDA
Day 2:   Learn: TF-IDF — how text becomes numbers
         Apply: Apply TF-IDF to Stack Overflow questions
Day 3:   Learn: Naive Bayes text classifier
         Apply: Train Naive Bayes baseline on Stack Overflow — first predictions
Day 4:   Apply: Full preprocessing pipeline for Project 7 + push
Day 5:   Revision + interview Q&A on NLP basics
```

### Week 2: Embeddings + LLMs
```
Day 1:   Learn: Word embeddings — Word2Vec, GloVe — how words become vectors
         Apply: Replace TF-IDF with embeddings in Project 7 — compare results
Day 2:   Learn: Sentence embeddings — semantic similarity
         Apply: Use sentence embeddings for better question representation
Day 3:   Learn: LLMs — how they work + Claude API + prompt engineering
         Apply: Add LLM explanation layer to Project 7
Day 4:   Apply: Test LLM integration — does quality explanation improve?
Day 5:   Revision + push Project 7 progress
```

### Week 3: RAG
```
Day 1:   Learn: RAG — why LLMs need it, how retrieval works
         Apply: Setup ChromaDB for Project 7
Day 2:   Learn: Vector databases — similarity search
         Apply: Embed Stack Overflow questions into ChromaDB
Day 3:   Learn: RAG pipeline — embed, store, retrieve
         Apply: Build full RAG pipeline in Project 7
Day 4:   Apply: Connect RAG to LLM — retrieve similar questions + explain
Day 5:   Test RAG + push Project 7 progress
```

### Week 4: AI Agents
```
Day 1:   Learn: AI Agents — tool use, function calling
         Apply: Design agent for Project 7 — what tools does it need?
Day 2:   Learn: Build simple agent with Claude API
         Apply: Build Project 7 agent — classify + explain + find similar
Day 3:   Apply: Test full Project 7 pipeline — NLP + LLM + RAG + Agent
Day 4:   Apply: Fix issues, improve pipeline
Day 5:   Push Project 7 progress + revision + prep for Month 7 deployment
```

---

## Month 7 — Stack Overflow Full Deployment

**Approach: Learn deployment concept → immediately apply to Project 7**

### Week 1: FastAPI for Stack Overflow
```
Day 1:   Learn: API design for NLP systems
         Apply: Design + build /predict endpoint for Project 7
Day 2:   Learn: Serving LLM responses via API
         Apply: Build /explain endpoint — LLM explanation of prediction
Day 3:   Learn: RAG via API
         Apply: Build /similar endpoint — RAG similar questions
Day 4:   Apply: Add input validation + error handling to all endpoints
Day 5:   Test all endpoints + push
```

### Week 2: MLflow + Docker
```
Day 1:   Learn: MLflow for NLP — tracking text experiments
         Apply: Add MLflow to Project 7 — log all experiments
Day 2:   Apply: Log TF-IDF vs embeddings vs LLM — compare in MLflow UI
Day 3:   Learn: Dockerizing NLP apps + vector databases
         Apply: Dockerize Project 7 — app + ChromaDB + PostgreSQL
Day 4:   Learn: Docker Compose for complex systems
         Apply: Docker Compose — all Project 7 services together
Day 5:   Test full containerized Project 7 + push
```

### Week 3: CI/CD + Monitoring + Deploy
```
Day 1:   Learn: CI/CD for NLP systems
         Apply: GitHub Actions for Project 7 — automated tests + deploy
Day 2:   Learn: Monitoring NLP models — quality tracking
         Apply: Add monitoring to Project 7
Day 3:   Learn: Drift detection for text data
         Apply: Add drift detection to Project 7
Day 4:   Apply: Deploy Project 7 publicly — Hugging Face Spaces or cloud
Day 5:   Full end-to-end test — live system working + push
```

### Week 4: Polish + Buffer
```
Day 1:   Apply: Fix any issues across Project 7
Day 2:   Apply: Improve model performance — tune embeddings
Day 3:   Apply: Project 7 final polish — README, model card, architecture diagram
Day 4:   Push Project 7 ✅ COMPLETE
Day 5:   Review all 7 projects — note what needs polish in Month 8
```

Project 7: Stack Overflow Question Quality (NLP + Multi-class + Full MLOps + LLM + RAG)

---

## Month 8 — Polish + System Design + Jobs

### Week 1: Code Quality Polish
```
Day 1: Add type hints + proper logging to Projects 1, 2
Day 2: Add type hints + proper logging to Projects 3, 4
Day 3: Add type hints + proper logging to Projects 5, 6, 7, 8
Day 4: Add pre-commit hooks (black, flake8, isort) to all projects
       Write unit tests for all pipelines
Day 5: Write integration tests + clean Git history across all projects
```

### Week 2: Documentation + Explainability
```
Day 1: Write strong READMEs for Projects 1, 2, 3
Day 2: Write strong READMEs for Projects 4, 5, 6, 7, 8
Day 3: Add architecture diagrams to all 8 projects
Day 4: Add model cards (metrics, limitations, fairness) to all projects
Day 5: Add SHAP plots + confusion matrix + ROC-AUC + EDA notebooks
```

### Week 3: Demo Layer + Tuning
```
Day 1: Build Streamlit UI for Projects 1, 2
Day 2: Build Streamlit UI for Projects 3, 4
Day 3: Build Streamlit UI for Projects 5, 6, 7, 8
Day 4: Deploy all UIs on Hugging Face Spaces or Streamlit Cloud
Day 5: Add Optuna tuning to all projects + input validation + model versioning
```

### Week 4: System Design + Portfolio
```
Day 1: System design for ML — scalability, latency, queues, caching
Day 2: System design practice — design a recommendation system
Day 3: Build portfolio website — all 8 projects with links + demos
Day 4: Polish GitHub profile — pinned repos, profile README, contribution graph
Day 5: Review entire portfolio — everything working, everything looks professional
```

### Week 5: Mock Interviews + Apply
```
Day 1: Mock interview — ML concepts (bias-variance, model selection, metrics)
Day 2: Mock interview — SQL (joins, CTEs, window functions)
Day 3: Mock interview — system design + MLOps
Day 4: Mock interview — coding + DL concepts
Day 5: Apply — startups first (faster feedback) → mid-size → big tech
       Buffer — handle callbacks, prep for specific companies
```

**By end of Month 8 every project will have:**
- Clean, tested, production-grade code
- Strong README + architecture diagram + model card
- SHAP plots + evaluation charts
- Streamlit/Gradio UI deployed publicly
- Optuna tuning + MLflow versioning
- FastAPI + Docker + CI/CD

---

## All Projects
```
1 ✅   Credit Risk Classification        Finance       RF, XGBoost, LR, SVM
2 🔶   Loan Amount Prediction             Finance       Linear, Ridge, Lasso, ElasticNet
3      Customer Churn                     E-commerce    RF, XGBoost, Naive Bayes + K-Means Clustering + SHAP + SMOTE
4      Disease Risk Prediction            Healthcare    RF, XGBoost, SVM, Naive Bayes + PostgreSQL + Airflow
5      Sports Performance                 Sports        RF, XGBoost, LR + Full MLOps
6      Neural Network Risk Detection      Finance       Feedforward NN vs RF vs XGBoost (PyTorch)
7      Stack Overflow Question Quality    Tech          Naive Bayes baseline + NLP + LLM + RAG + Agents
8      Image Classification               CV            CNN + Transfer Learning (PyTorch)
```

---

## Project Details

**Project 1 ✅ — Credit Risk Classification:**
- Models: RF, XGBoost, LR ✅ — add SVM in Month 2 when concept is taught
- Compare all 4 models, pick best performer

**Project 2 🔶 — Loan Amount Prediction:**
- Models: Linear, Ridge, Lasso + add ElasticNet (combines Ridge + Lasso)
- Outlier removal + feature engineering → better model
- prediction_pipeline.py + --predict CLI
- Then convert to FastAPI in Month 4

**Project 3 — Customer Churn:**
- Models: RF, XGBoost, Naive Bayes (classification baseline)
- Adds: outlier detection, feature engineering, SMOTE, SHAP values
- K-Means clustering for customer segmentation — extra analysis layer
- Full prediction pipeline from day one

**Project 4 — Disease Risk Prediction:**
- Models: RF, XGBoost, SVM, Naive Bayes — all compared
- Medical domain — Naive Bayes is a natural fit (probabilistic diagnosis)
- Same structure + PostgreSQL (no more CSV)
- SQLAlchemy to connect Python to DB
- Store predictions in DB
- Apache Airflow for scheduled retraining

**Project 5 — Sports Performance:**
- Full MLOps: FastAPI + MLflow + Docker + CI/CD + Monitoring + Drift Detection
- First fully deployed, monitored production ML system

**Project 6 — Neural Network Risk/Fraud Detection (CONFIRMED — standalone project):**
- Feedforward Neural Network on tabular data
- Concepts: neurons, layers, activation functions, backpropagation, dropout
- Framework: PyTorch
- Key learning: compare NN vs RF vs XGBoost — understand when each wins
- Builds foundation for CNN in Project 7

**Project 7 — Stack Overflow Question Quality:**
- Flagship project — everything combined
- NLP + LLMs (Claude API) + RAG (ChromaDB) + AI Agents
- Naive Bayes as baseline text classifier before moving to embeddings
- Multi-class classification (High/Medium/Low quality)
- Full MLOps deployment

**Project 8 — Image Classification (CONFIRMED — not bonus):**
- CNN — Convolutional Neural Network (PyTorch)
- Completely different domain — images not tabular data
- Gateway to computer vision roles
- Concepts: convolutions, pooling, feature maps, transfer learning basics

---

## Algorithms Coverage (Complete)
```
Supervised — Classification:
  Logistic Regression, Random Forest, XGBoost, SVM (concept), Naive Bayes, Neural Networks

Supervised — Regression:
  Linear Regression, Ridge, Lasso, Neural Networks (tabular)

Unsupervised:
  K-Means Clustering, DBSCAN, Hierarchical Clustering (concept)

Deep Learning:
  Feedforward NN, CNN, RNN/LSTM (basics), Transformer overview

NLP:
  TF-IDF, Embeddings, Naive Bayes text classifier, LLMs, RAG, Agents

Ensemble Methods:
  Random Forest (bagging), XGBoost (boosting), model comparison
```

---

## Full Skills By End
```
ML:          Classification, Regression, Clustering, SVM, Naive Bayes, Tuning, SHAP, SMOTE
DL:          Feedforward NN, CNN, RNN basics, Transformer overview (PyTorch)
Code:        Python, CLI, Testing, Git, Clean Architecture
Database:    SQL, PostgreSQL, SQLAlchemy
Data Eng:    Airflow, DAGs, scheduling
Development: FastAPI, REST APIs
MLOps:       Docker, MLflow, CI/CD, Monitoring, Drift Detection
AI Eng:      LLMs, RAG, Vector DBs, Agents, Prompt Engineering
System:      Scalability, Latency, Design Patterns
CV:          CNN, Image Classification
NLP:         Text preprocessing, TF-IDF, embeddings, multi-class classification
```

---

## Weekly Rhythm
- Monday-Friday (2-4 hrs): learn concept → code it → apply to project
- Saturday-Sunday (6-8 hrs): finish week's work → polish → push → preview next week

## Agile Rule
This roadmap is a direction, not a contract.
Adjust freely — if a concept takes longer, take longer.
If something new and important comes up, add it.
Depth always beats speed.
