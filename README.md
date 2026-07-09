Instructor Effectiveness Modeling — EdTech ML Analysis
Project Overview
This project analyzes batch-level EdTech data to estimate instructor effectiveness using learner outcomes, engagement, and feedback metrics.
The dataset contains course batch records where each row represents one batch taught by an instructor. Since instructors may teach multiple batches and courses, the data is first analyzed at the batch level and then aggregated to the instructor level.
The main objective is to define an Instructor Effectiveness Score, convert it into effectiveness tiers, and build a machine learning model to predict whether an instructor belongs to the Low, Medium, or High effectiveness category.
Problem Statement
An EdTech platform runs the same or different courses across multiple batches taught by different instructors. The company wants to better understand instructor effectiveness using available data from:
Learner outcomes
Learner engagement
Learner feedback
There is no predefined target column in the dataset. Therefore, this project defines a custom effectiveness score using available metrics and then trains a machine learning model to predict instructor effectiveness tiers.
Dataset Description
Each row in the dataset represents one course batch.
Identifier Columns
Column
Description
batch_id
Unique ID for a course batch
instructor_id
Unique instructor identifier
course_id
Course identifier
Learner Outcome Metrics
Column
Description
completion_rate
Fraction of learners who completed the course
dropout_rate
Fraction of learners who dropped out
avg_score_improvement
Average improvement from pre-assessment to post-assessment
avg_quiz_score
Average quiz score for the batch
Engagement Metrics
Column
Description
avg_watch_time
Normalized average video watch time
assignment_submission_rate
Fraction of learners submitting assignments
forum_activity_rate
Fraction of learners active on discussion forums
Feedback Metrics
Column
Description
avg_feedback_score
Average learner feedback rating
feedback_response_rate
Fraction of learners who submitted feedback
Dataset Summary
The dataset used in this project contains:
2,000 batch records
120 unique instructors
25 unique courses
12 columns
No missing values
Project Workflow
The project follows these major steps:
Load and inspect the dataset
Perform exploratory data analysis
Check missing values and data quality
Analyze feature distributions
Analyze correlations between numerical variables
Define an Instructor Effectiveness Score
Normalize metrics using Min-Max Scaling
Reverse dropout rate because lower dropout is better
Create outcome, engagement, and feedback component scores
Create final batch-level effectiveness score
Aggregate batch-level data to instructor-level data
Convert instructor scores into Low, Medium, and High tiers
Train a Random Forest classification model
Evaluate the model using classification metrics
Interpret feature importance
Discuss limitations, confounding variables, and ethical considerations
Exploratory Data Analysis
EDA was performed to understand the behavior of numerical features.
Distribution Analysis
Histograms were used to study the distribution of:
Completion rate
Dropout rate
Score improvement
Quiz score
Watch time
Assignment submission rate
Forum activity rate
Feedback score
Feedback response rate
Key observations:
Completion rate was centered around moderate values.
Dropout rate was treated as a negative indicator.
Feedback scores were generally high.
Forum activity was lower compared to other engagement metrics.
No major data quality issues were found.
Correlation Analysis
A correlation heatmap was used to understand relationships between numerical variables.
Key observation:
completion_rate and dropout_rate had a strong negative correlation.
This confirmed that dropout rate should be reversed while calculating effectiveness.
Instructor Effectiveness Score
Since the dataset does not provide a predefined target variable, a custom score was created.
Instructor effectiveness was defined using three components:
1. Learner Outcomes
Learner outcomes were given the highest importance because they directly reflect learning success.
Features used:
Completion rate
Reversed dropout rate
Average score improvement
Average quiz score
2. Learner Engagement
Engagement was included because active learners are more likely to complete and benefit from the course.
Features used:
Average watch time
Assignment submission rate
Forum activity rate
3. Learner Feedback
Feedback was included to capture learner satisfaction, but with lower weight because it can be subjective.
Features used:
Average feedback score
Feedback response rate
Scoring Formula
Final Batch Effectiveness Score
Batch Effectiveness Score =
0.50 × Outcome Score
+ 0.30 × Engagement Score
+ 0.20 × Feedback Score
​
Why Dropout Rate Was Reversed
Dropout rate is a negative indicator.
Higher dropout means weaker learner outcomes. Therefore, it was converted using:
dropout_inverse_scaled = 1 - dropout_rate_scaled
​
This ensures that lower dropout contributes positively to the effectiveness score.
Instructor-Level Aggregation
The original dataset is batch-level.
To estimate instructor effectiveness, the data was aggregated by:
instructor_id
​
For each instructor, the following aggregations were used:
Mean values to capture average performance
Standard deviation values to capture consistency
Number of batches taught
Number of unique courses taught
After aggregation:
2,000 batch rows → 120 instructor rows
​
Each row in the final dataset represents one instructor.
Effectiveness Tiers
The continuous instructor effectiveness score was converted into three tiers:
Low
Medium
High
Quantile-based binning was used:
pd.qcut()
​
This was chosen because there were no predefined business thresholds, and quantile binning creates roughly balanced classes.
Machine Learning Model
A Random Forest Classifier was used to predict instructor effectiveness tiers.
Why Random Forest?
Random Forest was selected because:
It works well with tabular numerical data
It can capture non-linear relationships
It is robust to outliers
It provides feature importance for interpretation
It is suitable for classical machine learning tasks
Model Evaluation
The model was evaluated using:
Accuracy
Macro F1-score
Classification report
Confusion matrix
Data Leakage Handling
The first model achieved perfect accuracy, which suggested possible target-derived leakage.
Although instructor_effectiveness_score was removed, component score features such as:
outcome_score_mean
engagement_score_mean
feedback_score_mean
were derived from the same scoring logic used to create the target.
To make evaluation more realistic, these target-derived features were removed and a cleaner model was trained.
Final Clean Model Performance
Metric
Score
---
---:
Accuracy
95.83%
Macro F1-score
95.82%
The clean model performed strongly across all three classes, with only slight confusion between adjacent tiers such as Low and Medium.
Feature Importance
Feature importance was used to understand which instructor-level metrics contributed most to the model predictions.
Important feature categories included:
Learner outcome metrics
Engagement metrics
Feedback metrics
This supports the idea that instructor effectiveness should be evaluated using multiple dimensions rather than a single metric.
Key Insights
Instructor effectiveness is best understood as a combination of outcomes, engagement, and feedback.
Dropout rate should be treated as a negative indicator.
Aggregating batch-level data to instructor-level is necessary for this problem.
Mean values capture average performance.
Standard deviation values help capture consistency.
Perfect model accuracy should be checked carefully for possible data leakage.
The model should be interpreted as a decision-support tool, not an automatic evaluation system.
Limitations
Some variables may be misleading or confounded.
For example:
Completion rate may depend on course difficulty or learner motivation.
Dropout rate may be affected by external learner constraints.
Quiz scores may depend on assessment difficulty.
Feedback scores may be subjective.
Forum activity may depend on course design.
Therefore, the model does not prove causal instructor impact.
Ethical Considerations
This model should not be used as the sole basis for instructor performance evaluation.
It can help identify patterns and support instructor development, but final decisions should include:
Human judgment
Peer review
Course difficulty
Learner background
Qualitative feedback
Additional contextual data
Using the model alone for promotions, penalties, or salary decisions could be unfair.
Additional Data That Could Improve the Model
Useful additional data would include:
Learner background
Prior knowledge level
Batch size
Course difficulty
Quiz difficulty
Live session attendance
Doubt resolution time
Instructor experience
Qualitative feedback comments
Peer review scores
Placement or career outcome data
Tech Stack
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Jupyter Notebook
How to Run the Project
Clone or download the project folder.
Place the dataset file in the same folder as the notebook.
Open Jupyter Notebook.
Run the notebook from top to bottom.
jupyter notebook
​
Then open:
Instructor_Effectiveness_Modeling.ipynb
​
Run:
Kernel → Restart & Run All
​
Project Files
Instructor_Effectiveness_Modeling/
│
├── Instructor_Effectiveness_Modeling.ipynb
├── instructor_effectiveness_dataset_2000_rows.csv
└── README.md
​
Conclusion
This project demonstrates an end-to-end data science workflow for an EdTech instructor effectiveness problem.
It includes data inspection, exploratory data analysis, feature engineering, score definition, instructor-level aggregation, classification modeling, model evaluation, interpretation, and ethical analysis.
The final clean Random Forest model achieved strong performance, but the most important part of the project is the structured reasoning behind the effectiveness definition, aggregation strategy, leakage handling, interpretation, and responsible use of the model.

