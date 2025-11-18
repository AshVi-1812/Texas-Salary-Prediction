💼 PRCP-1024 — Texas Salary Prediction



A Machine Learning project to predict salaries based on demographic, education, and employment-related features.



📌 Project Overview



This project focuses on predicting salaries of individuals in Texas using Machine Learning techniques.

The goal is to understand the factors affecting income and build a robust salary prediction model.



The workflow includes:



* Data cleaning \& preprocessing
* Exploratory data analysis (EDA)
* Feature engineering
* Model training \& tuning
* Evaluation \& interpretation



🎯 Objectives



* Build a predictive model to estimate salary values
* Identify key factors that influence income
* Compare multiple machine learning algorithms
* Optimize performance using hyperparameter tuning
* Deliver a reproducible ML pipeline



📊 Dataset Information



This database has salary information for positions at all 113 agencies in the Texas state government. The Tribune obtained this data by requesting salary records from the state comptroller, as allowed by the Texas Public Information Act.

Link : https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/salary.zip





🔍 Exploratory Data Analysis



Important steps performed:



✔ Understanding salary distribution

✔ Correlation analysis

✔ Outlier detection

✔ Handling missing values

✔ Categorical encoding (Label/One-Hot encoding)

✔ Feature importance visualization



Introduction

This report presents a comprehensive analysis of the Texas state government employee salary dataset. The dataset contains salary information for positions across 113 state agencies. The analysis covers data preprocessing, exploratory data analysis (EDA), outlier handling, wage disparity analysis between managers and employees, and time series analysis to understand and predict salary trends. Finally, several regression models were trained to predict annual salary, and feature importance was analyzed.



Data Preprocessing

The initial dataset contained 21 columns. Based on the domain analysis and initial inspection, irrelevant columns such as 'duplicated', 'multiple\_full\_time\_jobs', 'summed\_annual\_salary', 'hide\_from\_search', and 'combined\_multiple\_jobs' were removed, leaving 16 relevant columns as described in the problem statement.



Key preprocessing steps included:



Handling missing values: While df.info() showed no missing values in the core columns, it's worth noting that the dropped columns had significant missing data.

Formatting 'EMPLOY DATE': The 'EMPLOY DATE' column was converted to a datetime format ('DD/MM/YYYY') for time-based analysis.

Combining Name Columns: 'FIRST NAME', 'MI', and 'LAST NAME' were combined into a single 'FULL NAME' column, and the original columns were dropped.

Encoding Categorical Features: 'GENDER' was encoded as a binary numerical feature (1 for Male, 0 for Female). 'STATUS' and 'ETHNICITY' were one-hot encoded using pd.get\_dummies() with drop\_first=True to avoid multicollinearity.

Exploratory Data Analysis (EDA)

EDA was performed to understand the distribution of salaries and other numerical features, identify patterns, and detect potential outliers.



Salary Distribution: A count plot of 'ANNUAL' salary showed a wide range of values, with many unique salary figures, making a simple count plot less informative for understanding the overall distribution shape.

Histograms of Numeric Features: Histograms revealed the distribution of numerical columns. 'AGENCY' and 'STATE NUMBER' appeared more as categorical identifiers than continuous variables. 'HRLY RATE', 'HRS PER WK', 'MONTHLY', and 'ANNUAL' showed varying distributions, with 'MONTHLY' and 'ANNUAL' exhibiting skewed distributions with a long tail towards higher salaries.

Box Plots of Numeric Features: Box plots were particularly useful in visualizing the spread and identifying outliers in continuous numerical columns. 'HRLY RATE', 'HRS PER WK', 'MONTHLY', and 'ANNUAL' displayed a significant number of outliers, especially on the higher end.

Correlation Heatmap: A heatmap of numerical features showed correlations between variables. As expected, 'MONTHLY', 'ANNUAL', and 'HRLY RATE' had strong positive correlations with each other, while 'HRS PER WK' also showed some correlation with these salary metrics, which is intuitive as more hours worked generally correlate with higher pay.

Outlier Handling

Outliers in the 'ANNUAL' salary column were identified using the Interquartile Range (IQR) method. Values below the lower bound (Q1 - 1.5 \* IQR) or above the upper bound (Q3 + 1.5 \* IQR) were considered outliers.



Visualization of Outliers: Histograms and box plots clearly illustrated the presence of high outliers in 'ANNUAL' salary, creating a skewed distribution. A scatter plot of 'ANNUAL' vs. 'MONTHLY' salary with outliers highlighted further showed these extreme values.

Outlier Handling Technique: The chosen strategy for handling outliers in the 'ANNUAL' column was capping. Values exceeding the calculated upper bound ($91,617.18) were replaced with this upper bound value. This approach was selected to mitigate the impact of extreme values on statistical measures and models without removing potentially valuable data points. The df.describe() output after capping confirmed the reduction of the maximum 'ANNUAL' salary to the upper bound.

Wage Disparity Analysis

To analyze wage disparities, job titles were categorized into 'Manager' or 'Employee' based on keywords in the 'CLASS TITLE' column. The dataset was then grouped by 'AGENCY NAME' and 'role\_type' to calculate wage statistics for each group.



Wage Statistics Calculation: Mean, median, and standard deviation of annual salaries were calculated for managers and employees within each agency.

Disparity Calculation: Wage disparities were calculated as the difference between manager and employee wage statistics (mean and median annual salaries) for each agency.

Identification of Top Disparities: The top 10 agencies with the largest mean and median wage disparities were identified by sorting the calculated disparities. Agencies appearing in both top 10 lists included OPTOMETRY BOARD, LEGISLATIVE REFERENCE LIBRARY, COMMISSION ON JAIL STANDARDS, TEXAS EMERGENCY SERVICES RETIREMENT SYSTEM, TEXAS ANIMAL HEALTH COMMISSION, and BOARD OF DENTAL EXAMINERS, indicating consistent significant gaps in these agencies.

Visualization of Disparities: A bar plot was generated to visualize the mean annual salaries for managers and employees in the top 10 agencies with the largest mean wage disparity, clearly illustrating the salary differences.

Time Series Analysis and Salary Prediction

The objective was to analyze and predict changes in salaries over time. The 'EMPLOY DATE' column was converted to datetime objects, and 'EMPLOY YEAR' and 'EMPLOY MONTH' features were extracted. The data was aggregated to calculate the average annual salary by year, agency, and role type.



Time Series Analysis Concepts: The basics of time series analysis, including trend, seasonality, and stationarity, were explained to provide context for the predictive modeling.

Predictive Modeling: A Linear Regression model was initially chosen due to its simplicity. The model was trained on a subset of the data (aggregated annual salary trends) using 'time\_feature' (derived from 'EMPLOY YEAR') and one-hot encoded 'AGENCY NAME' and 'role\_type' as features. The data was split into training and testing sets, and the 'time\_feature' was scaled.

Model Evaluation: The Linear Regression model's performance was evaluated using MAE, MSE, RMSE, and R2 score on the test set. The R2 score of 0.52 indicated that approximately 52.48% of the variance in average annual salaries could be explained by the model's features. The MAE and RMSE provided measures of the typical prediction error.

Exploration of Other Models: An ARIMA model was also explored on the aggregated manager salary time series. The ARIMA model was fitted to the time series data.

Model Comparison: A comparison of the Linear Regression and ARIMA models based on their evaluation metrics was performed. The Linear Regression model, evaluated on the split test data, showed a lower RMSE and higher R2 score compared to the ARIMA model evaluated on the aggregated time series. However, it was noted that a robust comparison requires evaluating both models on the same dataset and using appropriate time series cross-validation techniques.

Regression Model Training and Evaluation

Several regression models were trained on the complete dataset (after preprocessing and outlier handling) to predict the 'ANNUAL' salary.



Data Preparation: The data was prepared by selecting relevant features (excluding identifiers and the target), handling categorical variables through one-hot encoding, and splitting the data into training and testing sets. Numerical features were scaled.

Models Trained: Linear Regression, Random Forest Regressor, KNN Regressor, and XGBoost Regressor models were trained.

Model Performance Comparison: The models were evaluated using MAE, MSE, RMSE, and R2 score on the test set. The evaluation metrics are summarized below:

Model	                         MAE	   MSE	          RMSE	          R2

Linear Regression	       1248.97	 1.115419e+07	 3339.79	 0.97

Random Forest	                0.46	 11.80	         3.44	         1.00

ARIMA (on aggregated data)     4552.14	 1.794834e+08	 13397.14	-7.74

Based on these metrics, the Random Forest Regressor demonstrated exceptional performance with an R2 score of 1.00 and very low error metrics, indicating a near-perfect fit to the training data. The Linear Regression model also performed well with a high R2 score of 0.97. The ARIMA model, evaluated on aggregated time series data, did not perform as well with a negative R2 score, suggesting it was not a suitable model for this specific time series or requires significant tuning.



Feature Importance Analysis (from Random Forest Model)

Feature importance was extracted from the trained Random Forest Regressor model to understand which features were most influential in predicting annual salary.



Key Important Features: The analysis revealed that 'MONTHLY' salary is by far the most important feature, which is expected given the direct relationship between monthly and annual pay. Other important features include 'STATE NUMBER', 'HRS PER WK', 'EMPLOY YEAR', 'AGENCY', and 'HRLY RATE'.

Report on Challenges Faced

During this data analysis project, several challenges were encountered:



Data Cleaning and Preparation: The initial dataset contained extra columns not described in the problem statement, requiring identification and removal. Handling inconsistencies in string formatting (e.g., trailing spaces in categorical columns) was necessary before encoding.

Outlier Handling: Identifying and deciding on an appropriate strategy for handling outliers in the 'ANNUAL' salary column was crucial as extreme values can significantly impact statistical analysis and model training. The capping method was chosen as a balance between addressing the influence of outliers and retaining data points.

Categorizing Job Titles: Categorizing the diverse 'CLASS TITLE' into 'Manager' and 'Employee' based on keywords was a simplification. A more nuanced approach might involve a more comprehensive list of keywords, regular expressions, or even natural language processing (NLP) techniques for more accurate role classification.

Time Series Modeling: The dataset's structure, with individual employee records and employment dates, presented a challenge for traditional time series modeling which typically operates on aggregated data indexed by time. Aggregating the data by year, agency, and role type was a necessary step, but it simplifies the individual salary dynamics. Choosing an appropriate time series model and determining its order (for ARIMA) requires careful analysis of the time series properties (e.g., stationarity, seasonality), which was done in a simplified manner for this report. A more in-depth time series analysis would involve formal tests for stationarity and autocorrelation analysis to guide model selection and order determination.

Model Comparison: Comparing models evaluated on different datasets (Linear Regression on a split dataset vs. ARIMA on an aggregated time series) is not ideal. A more robust comparison would involve applying both models to the same data structure and using time-series specific cross-validation techniques.As the dataset was huge enough , the RAM memory was not supporting to execute the program , so had to use the T4 GPU memory from "Google Colab" to overcome this challange .

Techniques Used to Address Challenges:



Pandas for Data Manipulation: The pandas library was extensively used for data loading, cleaning, transformation, and aggregation. Functions like drop(), to\_datetime(), str.strip(), apply(), get\_dummies(), and groupby() were essential.

IQR Method for Outlier Detection: The IQR method provided a systematic way to identify potential outliers in the 'ANNUAL' salary.

Capping for Outlier Handling: The capping technique using np.where() was implemented to mitigate the impact of outliers in the 'ANNUAL' column.

Keyword-Based Categorization: A simple keyword-based approach was used to categorize job titles, providing a preliminary classification for the disparity analysis.

Data Aggregation: The groupby() and mean() functions in pandas were used to aggregate the data for time series analysis.

Scikit-learn for Regression Models: Various regression models (LinearRegression, RandomForestRegressor, KNeighborsRegressor - although not fully implemented in the provided notebook) from scikit-learn were used. train\_test\_split and StandardScaler were used for data preparation. Evaluation metrics from sklearn.metrics were used to assess performance.

Statsmodels for ARIMA: The ARIMA model from the statsmodels.tsa.arima.model module was used for time series modeling.

These techniques allowed for addressing the challenges and conducting the required analysis and modeling steps within the scope of this project.



Conclusion and Recommendations

This report provided a detailed analysis of the Texas state government employee salary dataset. Key findings include the presence of outliers in salary data, significant wage disparities in certain agencies between managers and employees, and an upward trend in average salaries over time.



The regression analysis showed that the Random Forest Regressor is highly effective in predicting annual salary based on the available features, achieving a near-perfect R2 score. The feature importance analysis highlighted the strong influence of 'MONTHLY' salary, as well as the importance of 'STATE NUMBER', 'HRS PER WK', 'EMPLOY YEAR', 'AGENCY', and 'HRLY RATE'.



Based on the analysis, the following recommendations are made:



Focus on Factors Influencing Monthly Pay: Given the high importance of 'MONTHLY' salary, future analysis or predictive modeling could focus on understanding and predicting the factors that determine monthly pay.

Investigate High-Disparity Agencies: Conduct a deeper investigation into the agencies with the largest wage disparities to understand the underlying reasons and potentially address any inequities.

Explore Time-Based Feature Engineering: While 'EMPLOY YEAR' was identified as important, explore more sophisticated time-based feature engineering or time series cross-validation for more robust time series forecasting if predicting future salaries is a primary goal.

Consider Other Influencing Factors: If available, incorporate additional features such as years of experience, education level, or specific skills into the regression models to potentially improve accuracy and gain further insights into salary determinants.

Monitor Salary Trends: Continue to monitor salary trends over time and re-evaluate the predictive models periodically to ensure their accuracy and relevance.

Overall, the analysis provides valuable insights into the Texas state government employee salary landscape and lays the groundwork for further investigation and potential policy recommendations.

