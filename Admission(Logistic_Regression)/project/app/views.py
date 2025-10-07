from django.shortcuts import render
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score  # As used in the provided code (note: for classification, accuracy_score is more appropriate, but keeping r2_score for fidelity)

def home(request):
    # Load and preprocess data for admission prediction
    # Update the path to your local admission_dataset_100_rows.xlsx file
    data = pd.read_csv(r'C:\Users\roky\Desktop\PROJECTS(COACHIG)\Admission(Logistic_Regression)\Copy of admission_dataset_100_rows.xlsx - Sheet1.csv')  # Replace with actual local path
    
    # Select features and target
    x = data[['Exam1', 'Exam2']]
    y = data['Admission']
    
    # Train-test split
    x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.7, test_size=0.3, random_state=42)
    
    # Train logistic regression model
    model = LogisticRegression()
    model.fit(x_train, y_train)
    
    # Predict on test set and calculate score (using r2_score as in the provided code)
    y_pred = model.predict(x_test)
    score = r2_score(y_test, y_pred)
    print("Model score:", score)
    
    # Initialize context
    context = {
        'score': round(score, 4),  # Pass score to template
        'prediction_result': None,
        'input_summary': None,
        'error_message': None,
    }
    
    # Only process POST for prediction
    if request.method == 'POST':
        try:
            Exam1 = int(request.POST['Exam1'])
            Exam2 = int(request.POST['Exam2'])
            
            input_data = pd.DataFrame([[Exam1, Exam2]], columns=['Exam1', 'Exam2'])
            predicted_admission = model.predict(input_data)
            predicted_admission = int(predicted_admission[0])  # 0 or 1
            
            # Map to readable text
            admission_text = "Admitted" if predicted_admission == 1 else "Not Admitted"
            
            # Update context
            context['prediction_result'] = admission_text
            context['input_summary'] = {
                'Exam1': Exam1,
                'Exam2': Exam2,
            }
            
            print("Predicted Admission:", admission_text)
            
        except Exception as e:
            context['error_message'] = f'Error: {str(e)}'  # Basic error handling
    
    return render(request, 'home.html', context)