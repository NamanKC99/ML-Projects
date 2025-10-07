from django.shortcuts import render
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor  # Changed to KNN Regressor
from sklearn.metrics import mean_squared_error  # Optional, if you want MSE
# Optional: For better KNN performance, add scaling (distances matter in KNN)
# from sklearn.preprocessing import StandardScaler

def home(request):
    try:
        # Load and preprocess data for restaurant rating prediction
        # Update the path to your local swiggy.csv file
        data = pd.read_csv(r'C:\Users\roky\Desktop\PROJECTS(COACHIG)\Swiggy (Knn)\swiggy - swiggy.csv')  # Replace with actual local path (e.g., 'swiggy.csv' if in project folder)
        print("Data loaded successfully. Shape:", data.shape)  # Debug print
        
    except FileNotFoundError:
        context = {'error_message': 'Dataset file not found. Please check the file path.'}
        return render(request, 'home.html', context)
    except Exception as e:
        context = {'error_message': f'Error loading data: {str(e)}'}
        return render(request, 'home.html', context)
    
    # Preprocess City column if it's categorical (strings)
    city_mapping = {
        'Kolkata': 1, 'Mumbai': 2, 'Delhi': 3, 'Bangalore': 4, 'Hyderabad': 5,
        'Chennai': 6, 'Pune': 7, 'Banglore': 8, 'Surat': 9, 'Ahmedabad': 10
    }
    if 'City' in data.columns and data['City'].dtype == 'object':
        data['City'] = data['City'].map(city_mapping)
        # Handle any unmapped cities (optional: drop or assign default)
        data = data.dropna(subset=['City'])
    
    x = data[['ID', 'Price', 'Total ratings', 'Delivery time', 'City']]
    y = data['Avg ratings']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    
    # Optional: Scale features for better KNN performance (uncomment if needed)
    # scaler = StandardScaler()
    # x_train = scaler.fit_transform(x_train)
    # x_test = scaler.transform(x_test)
    
    model = KNeighborsRegressor(n_neighbors=5)  # KNN Regressor (k=5; adjust as needed)
    model.fit(x_train, y_train)
    score = model.score(x_test, y_test)
    print("Model score (R²):", score)
    
    # Optional: Calculate MSE if needed
    y_pred = model.predict(x_test)
    mse = mean_squared_error(y_test, y_pred)
    
    # Initialize context
    context = {
        'score': round(score, 4),  # Pass score to template
        'mse': round(mse, 2),  # Optional: Pass MSE if you want to display it
        'prediction_result': None,
        'input_summary': None,
        'error_message': None,
    }
    
    # Only process POST for prediction
    if request.method == 'POST':
        try:
            ID = int(request.POST['ID'])
            Price = int(request.POST['Price'])
            Total_ratings = int(request.POST['Total_ratings'])
            Delivery_time = int(request.POST['Delivery_time'])
            City = int(request.POST['City'])
            
            input_data = pd.DataFrame([[ID, Price, Total_ratings, Delivery_time, City]],
                                      columns=['ID', 'Price', 'Total ratings', 'Delivery time', 'City'])
            
            # Optional: Apply the same scaling to input data (if using scaler above)
            # input_data_scaled = scaler.transform(input_data)
            # predicted_rating = model.predict(input_data_scaled)
            # Else, use unscaled:
            predicted_rating = model.predict(input_data)
            predicted_rating = round(predicted_rating[0], 2)
            
            # Update context
            context['prediction_result'] = predicted_rating
            context['input_summary'] = {
                'ID': ID,
                'Price': Price,
                'Total_ratings': Total_ratings,
                'Delivery_time': Delivery_time,
                'City': {1: 'Kolkata', 2: 'Mumbai', 3: 'Delhi', 4: 'Bangalore', 5: 'Hyderabad',
                         6: 'Chennai', 7: 'Pune', 8: 'Banglore', 9: 'Surat', 10: 'Ahmedabad'}[City]
            }
            
            print("Predicted average rating:", predicted_rating)
            
        except Exception as e:
            context['error_message'] = f'Error: {str(e)}'  # Basic error handling
    
    return render(request, 'home.html', context)