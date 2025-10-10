from django.shortcuts import render
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def home(request):
    # Load and preprocess data (your exact code)
    data = pd.read_csv(r'C:\Users\roky\Desktop\PROJECTS(COACHIG)\Insurance(LinearRegression)\insurance.csv')  # Raw string for Windows path
    data['sex'].replace(to_replace=['male', 'female'], value=[1, 0], inplace=True)
    data['smoker'].replace(to_replace=['yes', 'no'], value=[1, 0], inplace=True)
    data['region'].replace(to_replace=['southwest', 'southeast', 'northwest', 'northeast'], value=[1, 2, 3, 4], inplace=True)
    
    x = data.drop('charges', axis=1)
    y = data['charges']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_train)
    score = model.score(x_train, y_pred)
    print("score is ",score)
    y_pred = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    
    # Initialize context (add MSE if you want to display it)
    context = {
        'mse': round(mse, 2),  # Optional: Pass MSE to template if needed
        'prediction_result': None,
        'input_summary': None,
        'error_message': None,
    }
    
    # Only process POST (your prediction logic)
    if request.method == 'POST':
        try:
            age = int(request.POST['age'])
            sex = int(request.POST['sex'])
            bmi = float(request.POST['bmi'])
            children = int(request.POST['children'])
            smoker = int(request.POST['smoker'])
            region = int(request.POST['region'])
            
            input_data = pd.DataFrame([[age, sex, bmi, children, smoker, region]], columns=x.columns)
            predicted_charges = model.predict(input_data)
            predicted_charges = round(predicted_charges[0], 2)
            
            # Update context (your exact code)
            context['prediction_result'] = predicted_charges
            context['input_summary'] = {
                'age': age,
                'sex': 'Male' if sex == 1 else 'Female',
                'bmi': bmi,
                'children': children,
                'smoker': 'Yes' if smoker == 1 else 'No',
                'region': {1: 'Southwest', 2: 'Southeast', 3: 'Northwest', 4: 'Northeast'}[region]
            }
            
            print("Predicted charges:", predicted_charges)  # Your print statement
            
        except Exception as e:
            context['error_message'] = f'Error: {str(e)}'  # Basic error handling
    
    return render(request, 'home.html', context)
    


def housing(request):
    render(request,"housing.html")