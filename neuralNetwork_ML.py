###------------------------------------Problem Statement------------------------------###
###'''You are tasked to creat a neural network model to predict wheather the student pass or fail,
### An exam based on two feature:
### No. of houre study And previus exam score.
###the data set should countain hours of studiny and previous exam scores for a group of student,
###Along with their Exam out comes(PASS/FAIL)
###------------------STEP 1
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
###-----------------STEP 2
hours_studies=[2.5,1.5,3.4,1.9,6.1,2.8,3.1,5.2]
previour_exam_score=[75,65,80,69,95,78,79,85]
exam_outcome=['pass','fail','pass','fail','pass','fail','pass','fail']
###-----------------STEP 3
label_encoder= LabelEncoder()
encode_exam_outcome= label_encoder.fit_transform(exam_outcome)
###-----------------STEP 4
x= np.column_stack((hours_studies,previour_exam_score))
y= encode_exam_outcome
###-------------------STEP 5
clf= MLPClassifier(hidden_layer_sizes=(4,) , activation='logistic', max_iter=1000,random_state=42)
clf.fit(x,y)
###--------------------STEP 6 "INPUTING some example in new data"
new_student_data= np.array([[2.0,78]])    ##hours exam score
###--------------------STEP 7
predicted_outcome= clf.predict(new_student_data)
###--------------------STEP 8
predicted_outcome_decode= label_encoder.inverse_transform(predicted_outcome)
###--------------------STEP 9
print('Predicted exam outcome for new student: {}'.format(predicted_outcome_decode[0]))