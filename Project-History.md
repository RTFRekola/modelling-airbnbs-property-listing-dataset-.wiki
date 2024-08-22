### Set Up the Environment
Created a new repository in GitHub called <b>modelling-airbnbs-property-listing-dataset</b> and added the URL for the remote repository where to push the local repository.

### Data Preparation
Load, clean and prepare input data for further work. 

Loaded in a tabular dataset as a large zip file. Unzipped the tabular dataset and read in the file <i>listing.csv</i> as a Pandas DataFrame. The tabular dataset contains these columns:

- ID: Unique identifier for the listing
- Category: The category of the listing
- Title: The title of the listing
- Description: The description of the listing
- Amenities: The available amenities of the listing
- Location: The location of the listing
- guests: The number of guests that can be accommodated in the listing
- beds: The number of available beds in the listing
- bathrooms: The number of bathrooms in the listing
- Price_Night: The price per night of the listing
- Cleanliness_rate: The cleanliness rating of the listing
- Accuracy_rate: How accurate the description of the listing is, as reported by previous guests
- Location_rate: The rating of the location of the listing
- Check-in_rate: The rating of check-in process given by the host
- Value_rate: The rating of value given by the host
- amenities_count: The number of amenities in the listing
- url: The URL of the listing
- bedrooms: The number of bedrooms in the listing

Performed data cleaning by removing rows with missing ratings values, rows with missing descriptions, and unnecessary text in the beginning of each description. Further removed empty elements from descriptions and converted newline characters into single whitespaces. Merged list elements in descriptions into a single string. Replaced empty values with a "1" in guests, beds, bathrooms, and bedrooms. Saved the improved dataset into <i>clean_tabular_data.csv</i>.

Extracted all numerical values (columns with numbers) into a Pandas DataFrame without column headers. Created a tuple with this data frame as the first element and the list of column headers as the second element. 

### Regression Model Creation

Read the numerical values data in as the data for machine learning models, using column "Price_Night" as the label. Used four different sklearn regression models to analyse the Airbnb data with: SGDRegressor, DecisionTreeRegressor, RandomForestRegressor, and GradientBoostingRegressor. Analysed the quality of SGDRegressor with RMSE and R-squared methods, and a specific function that manually performs a grid search over a range of hyperparameter values in order to find the ones that provide highest performance metrics value. Furthermore, analysed each of the models with the sklearn built-in GridSearchCV. 

Best models and the hyperparameters used to get them (values rounded to 2-4 decimal places):

| Estimator                   | Training RMSE | Validation RMSE | Test RMSE | Training R^2 | Validation R^2 | Test R^2 | 
| ---------                   | ------------- | --------------- | --------- | ------------ | -------------- | -------- | 
| SGD Regressor               | 114.57        | 114.61          |  98.47    |  -1.7894     |  -1.1957       |  -0.3784 | 
| Decision Tree Regressor     | 139.17        | 137.18          | 111.15    | -54.8174     | -53.7399       | -35.2976 | 
| Random Forest Regressor     | 112.32        | 111.06          |  95.57    |  -3.0079     |  -2.2673       |  -1.3387 | 
| Gradient Boosting Regressor | 126.68        | 123.91          |  99.49    | -24.8444     | -23.0115       | -12.8056 | 

| Estimator                   | Hyperparameters for the best model results given above                                                       |
| ---------                   | ------------------------------------------------------                                                       |
| SGD Regressor               | "alpha": 0.00001, "eta0": 0.0001, "learning_rate": "constant", "max_iter": 1000, "penalty": "l1", "power_t": 0.3                                                                                  |
| Decision Tree Regressor     | "ccp_alpha": 0.3, "criterion": "friedman_mse", "max_depth": 2, "max_features": 2, "min_impurity_decrease": 0.5, "min_samples_leaf": 15, "min_samples_split": 3, "min_weight_fraction_leaf": 0.3 |
| Random Forest Regressor     | "bootstrap": true, "ccp_alpha": 0.99, "criterion": "squared_error", "max_depth": 2, "max_features": 2, "min_samples_leaf": 2, "min_samples_split": 20, "n_estimators": 10                   |
| Gradient Boosting Regressor | "learning_rate": 0.05, "loss": "squared_error", "max_depth": 2, "max_features": 2, "min_impurity_decrease": 0.2, "min_samples_leaf": 6, "min_samples_split": 20, "n_estimators": 10              |

Previous best models and the hyperparameters used to get them (values rounded to 2-4 decimal places):

| Estimator                   | Training RMSE | Validation RMSE | Test RMSE | Training R^2 | Validation R^2 | Test R^2 | 
| ---------                   | ------------- | --------------- | --------- | ------------ | -------------- | -------- | 
| SGD Regressor               | 88.61         | 108.28          | 112.72    | -0.6859      | -1.3880        | -1.4913  | 
| Decision Tree Regressor     | 67.68         | 113.86          | 120.11    |  0.4607      | -1.5248        | -2.4404  | 
| Random Forest Regressor     | 69.03         | 103.55          | 106.87    |  0.2218      | -0.6386        | -1.2231  | 
| Gradient Boosting Regressor | 70.71         | 110.77          | 113.84    |  0.0397      | -1.1241        | -1.7023  | 

| Estimator                  | Hyperparameters for the best model results given above                                                        |
| ---------                  | ------------------------------------------------------                                                        |
| SGD Regressor              | "alpha": 10.0, "eta0": 0.001, "learning_rate": "constant", "max_iter": 5000, "penalty": "l1", "power_t": 0.05 |
| Decision Tree Regressor    | "criterion": "squared_error", "max_depth": 2, "min_samples_leaf": 2, "min_samples_split": 8                   |
| Random Forest Regressor    | "bootstrap": true, "criterion": "friedman_mse", "min_samples_leaf": 4, "n_estimators": 50                     |
| Gradient Boosting Regressor | "learning_rate": 0.5, "loss": "absolute_error", "min_samples_leaf": 4, "n_estimators": 50                    |

Negative R squared values indicate a non-linear x on y dependence or possibly some other problem, which is likely to be tied together with the fact that the number of data points used in this study was very limited to begin with. Given this constraint, results for these regression models are acceptable and expected. 

### Classification Model Creation

Imported Airbnb data with column "Category" as the label. Trained sklearn LogisticRegressor to predict the category from the data. Calculated the F1 score, precision score, recall score and accuracy score for both the training and test set. Performed grid search over a range of hyperparameters to find the best combination, with output consisting of the best model, the best hyperparameter values and the validation accuracy. Expanded the same to three more classifiers: DecisionTreeClassifier, RandomForestClassifier, and GradientBoostingClassifier. Implemented search for the best overall classification model. 

Best models and the hyperparameters used to get them (values rounded to 4 decimal places):

| Estimator              | Training Accuracy | Validation Accuracy | Test Accuracy | Training F1 score | Validation F1 Score | Test F1 Score | 
| ---------              | ----------------- | ------------------- | ------------- | ----------------- | ------------------- | ------------- | 
| Logistic Regression    | 0.4303            | 0.3705              | 0.3494        | 0.4583            | 0.3858              | 0.3843        | 
| Decision Tree Classifier | 0.4485          | 0.3072              | 0.2982        | 0.4958            | 0.3923              | 0.3734        |
| Random Forest Classifier | 0.9515          | 0.3464              | 0.3464        | 0.9513            | 0.3562              | 0.3591        |
| Gradient Boosting Classifier | 0.7455      | 0.3163              | 0.3554        | 0.7439            | 0.3292              | 0.3693        |

| Estimator                 | Training Recall | Validation Recall | Test Recall | Training Precision | Validation Precision | Test Precision | 
| ---------                 | --------------- | ----------------- | ----------- | -----------------  | -------------------  | -------------- | 
| Logistic Regression       | 0.3954          | 0.3544            | 0.3255      | 0.4453             | 0.3851               | 0.3300         | 
| Decision Tree Classifier  | 0.3826          | 0.2974            | 0.2764      | 0.5235             | 0.2565               | 0.2464         |
| Random Forest Classifier  | 0.9450          | 0.3413            | 0.3296      | 0.9664             | 0.3671               | 0.3622         |
| Gradient Boosting Classifier | 0.7368       | 0.3059            | 0.3393      | 0.8047             | 0.3150               | 0.3701         |

| Estimator                    | Hyperparameters for the best model results given above                                           |
| ---------                    | ------------------------------------------------------                                           |
| Logistic Regression          | "C": 0.5, "max_iter": 2, "solver": "newton-cholesky"}                                            |
| Decision Tree Classifier     | "criterion": "gini", "max_depth": 2, "min_samples_leaf": 1, "min_samples_split": 2               |
| Random Forest Classifier     | "bootstrap": true, "criterion": "gini", "min_samples_leaf": 2, "n_estimators": 1000              |
| Gradient Boosting Classifier | "criterion": "friedman_mse", "learning_rate": 0.005, "min_samples_leaf": 16, "n_estimators": 500 |

Results for test and validation sets were quite similar through all tested classifiers - all somewhat low. For training sets the results were significantly higher for random forest and gradient boosting classifiers. Results for the random forest classifier are even suspiciously high, with the assumption that the results are quite unlikely to be good due to the challenges of running machine learning algorithms with very limited data sets. In each case the tested range of hyperparameters was extended sufficiently wide that neither extreme produced the best results, unless it seemed otherwise appropriate. 

### Future Improvements

Before delving into any deeper analysis, the fact remains that the initial dataset is quite small in the sense of what is commonly used and what machine learning is needed for. Overfitting or underfitting may also be a result of incomplete choice of hyperparameters or too sparse spacing of their values. Here we tried to give a wide range of meaningful hyperparameters and tested all the combinations of them. However, some unexpected hyperparameter or combination of them may have been overlooked. 

Both classification and regression models could potentially be improved by going through even more hyperparameters and adding more values in each to test. Overall, a better model could be found by testing also more models, besides the ones tested here. The most obvious way to improve results, in this case, would, however, be to harvest more data to analyse. 

### Configurable Neural Network Creation

Initiated a PyTorch dataset with a tuple of <b><i>features</i></b> - the numerical values of the Airbnb data - and <b><i>label</i></b>. Created a data shuffling dataloader for the train and test sets. Split the training set into train and validation sets. Defined a PyTorch model class for the neural network and a function to train the model. The model, the data loader and the number of epochs were fed into the training function, which then iterates through every batch in the dataset for the given number of epochs and optimises the model parameters. 

Set up TensorBoard to visualise the behaviour of the tests. 

Modified the code to read operational test parameters from a YAML file (see the image below). 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/nn_config_yaml.png?raw=true "Configuration file.")

These parameters include a set of optimisers, learning rates, hidden layer widths and model depths.
Added functionality to save each of the tests in a separate folder of its own. The save data includes the RMSE loss, R^2 score, model training time, and average prediction making time. 

Ran through tests with a range of parameters and saved each in its own folder and the best separately in a specific folder reserved for the best model. The input parameters tested the neural networks with three different depths (1, 3 and 6) and three different widths (4, 12 and 24). For simplicity each of the hidden layers had the same width. Each of these variations was fed into three optimisers (SGD, Adagrad and Adam). Additionally three values of learning rate were tested (0.0001, 0.001 and 0.01). All the test values combined produced altogether 81 different variations. The neural network architecture schematics of the tested variations are shown graphically below. 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/NNarchitecture.png?raw=true "Neural network architecture for all tested variations with one, three or six hidden layers, each with a width of either 4, 12 or 24.")

#### First model - price per night as the label

The test setting described above was first run with Price_Night as the label. Loss function behaviour in each of the tests was monitored with TensorBoard in VSC. The combined graphs of ten representative variations are shown below. TensorBoard smoothing was set to value 0.95.

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/TB-Price_Night.png?raw=true "Loss functions of the best 15 tests.")

The best prediction was produced with Adagrad, using three hidden layers, each with a width of 24, and learning rate of 0.01. See the image below for the neural network architecture, which produced the best results. 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/Price_Night-3x24.png?raw=true "Best neural network for 'Price_Night'.")

#### Second model - number of bedrooms as the label

The same code as above was run again, but this time the label was changed from the price per night to the number of bedrooms. A group of ten representative results are shown again as a TensorBoard graph below. 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/TB-bedrooms.png?raw=true "Loss functions of the best 15 tests.")

The best prediction was produced with Adam, using three hidden layers, each with a width of 12, and learning rate of 0.01. See the image below for the neural network architecture, which produced the best results. 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/bedrooms-3x12.png?raw=true "Best neural network for 'bedrooms'.")

#### Third model - category as the label

The same code as above was run one more time. This time the label was set to the category. A group of ten representative results results are shown again as a TensorBoard graph below. 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/TB-Category.png?raw=true "Loss functions of the best 15 tests.")

The best prediction was produced with Adam, using 1 hidden layer, with a width of 4, and learning rate of 0.01. See the image below for the neural network architecture, which produced the best results. 

![modelling-airbnbs-property-listing-dataset-](https://raw.githubusercontent.com/RTFRekola/modelling-airbnbs-property-listing-dataset-/main/img/Category-1x4.png?raw=true "Best neural network for 'Category'.")

Best optimisers and the hyperparameters used to get the best results in each of the three aforementioned cases (values rounded to 4 significant decimal places):

| Label  | Optimiser | RMSE     | R^2 score | Hyperparameters |
| -----  | --------- | ----     | --------- | ----------------| 
| Price_Night | Adam | 108.5084 | 0.2280    | "hidden_layer_width": 24, "model_depth": 3, "learning_rate": 0.01 |
| bedrooms | Adam    | 0.4745   | 0.7725    | "hidden_layer_width": 12, "model_depth": 3, "learning_rate": 0.01 |

| Label  | Optimiser | Cross Entropy | Accuracy | Hyperparameters |
| -----  | --------- | ------------- | -------- | ----------------| 
| Category | Adam    | 1.5961        | 0.2399   | "hidden_layer_width": 12, "model_depth": 24, "learning_rate": 0.01 |

The low values of the R^2 score and accuracy are a result of the high variation, but - as seen in the graphs above - the smoothed curves show that the overall evolution of the values finds a fairly constant level, which is at a reasonable value considering the input data. Although Adam came up as the best optimiser in each case, the individual results for each run show that for otherwise identical test parameters, Adagrad was often very close to the results obtained with Adam. In general SGD performed less well, but a small number of results were close to the best obtained with Adam and Adagrad. For the regression analysis three hidden layers gave the best results, and six layers were not present in any of the best results, they still produced results nearly as good as those with three hidden layers. Results obtained with only one hidden layer were often comparable with those of more layers, but generally always a little worse. For the classification analysis the situation was very different with 24 hidden layers giving the best results. For the price per night results, the hidden layer width of 24 produced clearly the best results. Otherwise there was not significant difference between layer widths of 4, 12 and 24. Best results for each of the three tested labels were obtained with learning rate of 0.01, but results with learning rate of 0.001 were better for some combinations of parameters and in a small number of cases learning rate of 0.0001 was better than either 0.01 or 0.001, but never better than both of them. 