from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import pandas as pd
import numpy as np
import os
import json
from werkzeug.utils import secure_filename
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

app = Flask(__name__)
app.secret_key = 'loan_predictor_secret_key'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


df = None
model = None
model_type = None
label_encoders = {}

ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def clean_data_automatically(df):
    """Automatically clean the loan dataset with optimal preprocessing"""
    df_clean = df.copy()
    
    
    for column in df_clean.columns:
        if df_clean[column].dtype in ['int64', 'float64']:
            
            median_val = df_clean[column].median()
            df_clean[column].fillna(median_val, inplace=True)
        else:
            
            mode_val = df_clean[column].mode()[0] if not df_clean[column].mode().empty else 'Unknown'
            df_clean[column].fillna(mode_val, inplace=True)
    
    
    for column in df_clean.select_dtypes(include=['object']).columns:
        if column == 'Education':
            df_clean[column] = df_clean[column].map({'Graduate': 1, 'Not Graduate': 0, 'graduate': 1, 'not graduate': 0})
        elif column == 'SelfEmployed':
            df_clean[column] = df_clean[column].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0})
        
        else:
            le = LabelEncoder()
            df_clean[column] = le.fit_transform(df_clean[column].astype(str))
            label_encoders[column] = le
    
    
    if 'LoanApproved' in df_clean.columns:
        
        unique_values = df_clean['LoanApproved'].unique()
        if len(unique_values) > 2 or set(unique_values) != {0, 1}:
            
            if df_clean['LoanApproved'].dtype == 'object':
                
                df_clean['LoanApproved'] = df_clean['LoanApproved'].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, '1': 1, '0': 0})
            else:
                
                df_clean['LoanApproved'] = (df_clean['LoanApproved'] > 0.5).astype(int)
    
    
    numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if col != 'LoanApproved':  
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            df_clean[col] = np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col])
            df_clean[col] = np.where(df_clean[col] > upper_bound, upper_bound, df_clean[col])
    
    return df_clean

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    global df
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            
            try:
                df = pd.read_csv(filepath)
                
                
                required_columns = ['ApplicantIncome', 'LoanAmount', 'CreditScore', 'Education', 'SelfEmployed', 'LoanApproved']
                missing_columns = [col for col in required_columns if col not in df.columns]
                
                if missing_columns:
                    flash(f'Error: Dataset missing required columns: {", ".join(missing_columns)}')
                    return redirect(request.url)
                
                flash('File successfully uploaded')
                return redirect(url_for('exploratory_data_analysis'))
            except Exception as e:
                flash(f'Error reading file: {str(e)}')
                return redirect(request.url)
    return render_template('upload.html')

@app.route('/eda')
def exploratory_data_analysis():
    global df
    if df is None:
        flash('Please upload a dataset first')
        return redirect(url_for('upload_file'))
    
    
    info = {}
    info['shape'] = df.shape
    info['columns'] = list(df.columns)
    info['dtypes'] = df.dtypes.to_dict()
    info['missing_values'] = df.isnull().sum().to_dict()
    info['description'] = df.describe().to_dict()
    
    
    target_info = {}
    if 'LoanApproved' in df.columns:
        target_info['unique_values'] = df['LoanApproved'].unique().tolist()
        target_info['value_counts'] = df['LoanApproved'].value_counts().to_dict()
        target_info['dtype'] = str(df['LoanApproved'].dtype)
    
    
    plots = {}
    
    
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        correlation = numeric_df.corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm')
        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        plots['correlation'] = base64.b64encode(img.getvalue()).decode()
        plt.close()
    
    
    if 'LoanApproved' in df.columns:
        plt.figure(figsize=(8, 6))
        df['LoanApproved'].value_counts().plot(kind='bar')
        plt.title('Distribution of Loan Approval')
        plt.xlabel('Loan Approved')
        plt.ylabel('Count')
        img = io.BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        plots['target_dist'] = base64.b64encode(img.getvalue()).decode()
        plt.close()
    
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        plots['feature_dists'] = {}
        for col in numerical_cols:
            if col != 'LoanApproved':  
                plt.figure(figsize=(8, 6))
                df[col].hist(bins=20)
                plt.title(f'Distribution of {col}')
                plt.xlabel(col)
                plt.ylabel('Frequency')
                img = io.BytesIO()
                plt.savefig(img, format='png')
                img.seek(0)
                plots['feature_dists'][col] = base64.b64encode(img.getvalue()).decode()
                plt.close()
    
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        plots['categorical_dists'] = {}
        for col in categorical_cols:
            plt.figure(figsize=(8, 6))
            df[col].value_counts().plot(kind='bar')
            plt.title(f'Distribution of {col}')
            plt.xlabel(col)
            plt.ylabel('Count')
            img = io.BytesIO()
            plt.savefig(img, format='png')
            img.seek(0)
            plots['categorical_dists'][col] = base64.b64encode(img.getvalue()).decode()
            plt.close()
    
    return render_template('eda.html', info=info, plots=plots, target_info=target_info, data_preview=df.head().to_html())

@app.route('/clean', methods=['GET', 'POST'])
def data_cleaning():
    global df
    if df is None:
        flash('Please upload a dataset first')
        return redirect(url_for('upload_file'))
    
    if request.method == 'POST':
        if 'auto_clean' in request.form:
            
            df = clean_data_automatically(df)
            flash('Data automatically cleaned using optimal preprocessing')
            return redirect(url_for('train_model'))
        else:
            
            for column in df.columns:
                strategy = request.form.get(f'strategy_{column}')
                if strategy == 'mean' and df[column].dtype in ['int64', 'float64']:
                    df[column].fillna(df[column].mean(), inplace=True)
                elif strategy == 'median' and df[column].dtype in ['int64', 'float64']:
                    df[column].fillna(df[column].median(), inplace=True)
                elif strategy == 'mode':
                    df[column].fillna(df[column].mode()[0], inplace=True)
                elif strategy == 'drop':
                    df.dropna(subset=[column], inplace=True)
            
            
            for column in df.select_dtypes(include=['object']).columns:
                if request.form.get(f'encode_{column}') == 'yes':
                    if column == 'Education':
                        df[column] = df[column].map({'Graduate': 1, 'Not Graduate': 0, 'graduate': 1, 'not graduate': 0})
                    elif column == 'SelfEmployed':
                        df[column] = df[column].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0})
                    else:
                        le = LabelEncoder()
                        df[column] = le.fit_transform(df[column].astype(str))
                        label_encoders[column] = le
            
            
            if 'LoanApproved' in df.columns:
                unique_values = df['LoanApproved'].unique()
                if len(unique_values) > 2 or set(unique_values) != {0, 1}:
                    if df['LoanApproved'].dtype == 'object':
                        df['LoanApproved'] = df['LoanApproved'].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0})
                    else:
                        
                        df['LoanApproved'] = (df['LoanApproved'] > 0.5).astype(int)
            
            flash('Data cleaning completed successfully')
            return redirect(url_for('train_model'))
    
    
    missing_info = df.isnull().sum().to_dict()
    
    
    target_info = {}
    if 'LoanApproved' in df.columns:
        target_info['unique_values'] = df['LoanApproved'].unique().tolist()
        target_info['value_counts'] = df['LoanApproved'].value_counts().to_dict()
        target_info['dtype'] = str(df['LoanApproved'].dtype)
    
    return render_template('clean.html', missing_info=missing_info, columns=df.columns, 
                          dtypes=df.dtypes.to_dict(), target_info=target_info)

@app.route('/train', methods=['GET', 'POST'])
def train_model():
    global df, model, model_type
    
    if df is None:
        flash('Please upload a dataset first')
        return redirect(url_for('upload_file'))
    
    
    if 'LoanApproved' in df.columns:
        unique_values = df['LoanApproved'].unique()
        if len(unique_values) > 2 or set(unique_values) != {0, 1}:
            flash('Error: Target variable must be binary (0 and 1). Please clean your data first.')
            return redirect(url_for('data_cleaning'))
    
    if request.method == 'POST':
        
        model_type = request.form.get('model_type')
        test_size = float(request.form.get('test_size', 0.2))
        
        
        X = df.drop('LoanApproved', axis=1).copy()
        y = df['LoanApproved'].astype(int)

        from sklearn.preprocessing import LabelEncoder

        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        X = X.apply(pd.to_numeric, errors='coerce')
        X.fillna(0, inplace=True)
  
        
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        
        if model_type == 'logistic':
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            model = LogisticRegression()
        else:
            model = DecisionTreeClassifier()
        
        model.fit(X_train, y_train)
        
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        flash(f'Model trained successfully with {accuracy:.2f} accuracy')
        return render_template('train.html', accuracy=accuracy, report=report, model_type=model_type)
    
    return render_template('train.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global model, model_type
    
    if model is None:
        flash('Please train a model first')
        return redirect(url_for('train_model'))
    
    if request.method == 'POST':
        
        applicant_income = float(request.form.get('applicant_income'))
        loan_amount = float(request.form.get('loan_amount'))
        credit_score = float(request.form.get('credit_score'))
        education = request.form.get('education')
        self_employed = request.form.get('self_employed')
        
        
        education_num = 1 if education.lower() in ['graduate', 'g', '1'] else 0
        self_employed_num = 1 if self_employed.lower() in ['yes', 'y', 'true', '1'] else 0
        
        
        features = np.array([[applicant_income, loan_amount, credit_score, education_num, self_employed_num]])
        prediction = model.predict(features)
        probability = model.predict_proba(features)
        
        result = {
            'prediction': 'Approved' if prediction[0] == 1 else 'Not Approved',
            'probability': float(probability[0][1]) if prediction[0] == 1 else float(probability[0][0]),
            'model_type': model_type
        }
        
        return render_template('predict.html', result=result)
    
    return render_template('predict.html')

if __name__ == '__main__':
    app.run(debug=True)
