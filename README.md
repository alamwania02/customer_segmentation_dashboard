# Customer Segmentation Dashboard

## Project Overview

Customer segmentation is a business intelligence technique used to group customers based on similar characteristics and purchasing behavior. This project uses Machine Learning clustering algorithms to identify customer segments and visualize them through an interactive Streamlit dashboard.

The dashboard enables users to explore customer groups, analyze spending patterns, evaluate clustering performance, and generate business recommendations for targeted marketing strategies.

---

# Objective

The objective of this project is to:

* Apply Principal Component Analysis (PCA) for dimensionality reduction and visualization.
* Identify meaningful customer groups based on customer demographics and spending behavior.
* Compare K-Means Clustering and Hierarchical Clustering techniques.
* Visualize customer segments through interactive dashboards.
* Generate actionable business insights from clustering results.

---

# Dataset Description

The project uses the Mall Customers Dataset.

### Dataset Features

| Feature                | Description                                        |
| ---------------------- | -------------------------------------------------- |
| CustomerID             | Unique customer identifier                         |
| Gender                 | Customer gender                                    |
| Age                    | Customer age                                       |
| Annual Income (k$)     | Annual income in thousands of dollars              |
| Spending Score (1-100) | Score assigned based on customer spending behavior |

### Dataset Size

* Rows: 200
* Columns: 5

---

# Data Cleaning Process

The following preprocessing steps were performed:

### 1. Duplicate Removal

Duplicate customer records were identified and removed using:

```python
df.drop_duplicates()
```

### 2. Missing Value Handling

Missing values in numerical columns were replaced using the median value of each column.

```python
df[col].fillna(df[col].median())
```

### 3. Feature Scaling

Selected numerical features were standardized using StandardScaler to ensure equal contribution during clustering.

Features scaled:

* Age
* Annual Income (k$)
* Spending Score (1-100)

---

# Exploratory Data Analysis (EDA) Methodology

The following exploratory analysis techniques were used:

### Dataset Overview

* Dataset dimensions
* Sample records
* Average customer age
* Average annual income

### Correlation Analysis

A correlation heatmap was generated to identify relationships between customer attributes.

### Cluster Exploration

Customer distributions were analyzed using:

* K-Means Clustering
* Hierarchical Clustering

### Interactive Filtering

Users can filter and inspect individual customer segments directly within the dashboard.

---

# Clustering Methodology

## K-Means Clustering

K-Means was used to group customers into distinct segments.

## Principal Component Analysis (PCA)

Principal Component Analysis (PCA) was applied to reduce the scaled customer features into two principal components while preserving most of the dataset's variance. This enables clear two-dimensional visualization of customer segments and makes cluster separation easier to interpret.

### Explained Variance

The explained variance ratio was used to measure how much information from the original dataset is preserved by the principal components.

### Elbow Method

The optimal number of clusters was determined using the Elbow Method by analyzing Within Cluster Sum of Squares (WCSS).

### Silhouette Score

Clustering quality was evaluated using the Silhouette Score.

---

## Hierarchical Clustering

Hierarchical clustering was implemented using Agglomerative Clustering.
---

# Dashboard Features

### Dataset Overview

* Customer metrics
* Dataset preview

### Data Cleaning Summary

* Missing value analysis

### Elbow Method Visualization

* Optimal cluster selection

### PCA Visualization

* Two-dimensional visualization of customer segments using Principal Component Analysis

### Explained Variance

* Displays the percentage of variance preserved by the principal components

### K-Means Cluster Visualization

* Customer segmentation scatter plot

### Clustering Performance

* Silhouette Score evaluation

### Interactive Cluster Filter

* Explore customers by segment

### Customer Insights

* Average feature values per cluster

### Correlation Heatmap

* Relationship analysis among features

### Hierarchical Clustering Visualization

* Segment comparison

### Dendrogram

* Hierarchical cluster structure

### 3D Cluster Visualization

* Interactive customer segmentation view

### Business Recommendations

* Segment-specific marketing suggestions

### Dataset Export

* Download clustered customer data

---

# Key Insights

### High Income + High Spending Customers

* Premium membership opportunities
* Loyalty reward programs
* Upselling and exclusive offers

### High Income + Low Spending Customers

* Personalized promotions
* Engagement improvement campaigns

### Low Income + High Spending Customers

* Discount bundles
* Referral incentives

### Low Income + Low Spending Customers

* Awareness campaigns
* Entry-level product targeting

---

# Technologies Used

### Programming Language

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-Learn

### Data Visualization

* Matplotlib
* Seaborn
* Plotly

### Dashboard Development

* Streamlit

### Clustering Techniques

* K-Means Clustering
* Agglomerative Hierarchical Clustering

---

# Installation Guide

## Clone Repository

```bash
git clone https://github.com/yourusername/customer-segmentation-dashboard.git
```

## Navigate to Project Folder

```bash
cd customer-segmentation-dashboard
```

## Create Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate:

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# GitHub Repository

Repository Link:

```text
https://github.com/alamwania02/customer_segmentation_dashboard
```

Replace the placeholder link with your actual GitHub repository URL.

---

# Future Improvements

* Dynamic cluster selection recommendations
* Additional clustering algorithms (DBSCAN, Gaussian Mixture Models)
* Customer persona generation
* Advanced business insight reporting
* Deployment on Streamlit Community Cloud

---

# Author

Wania

Aspiring Data Professional | Python | Data Analytics | Machine Learning | Data Engineering
