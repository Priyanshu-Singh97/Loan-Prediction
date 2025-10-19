from flask import Flask, render_template,request
import numpy as np
import pickle

f= open("model.pkl","rb")
saved = pickle.load(f)
f.close()

model = saved["model"]
scaler = saved["scaler"]

app = Flask(__name__)

@app.route('/',methods = ['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods =['GET'])
def predict():
    return render_template('predict.html')

@app.route('/predict_loan',methods = ['POST'])
def predict_loan():
    income_raw = float(request.form['income'])
    credit_score_raw = float(request.form['credit_score'])
    # if income_raw > 500000 and credit_score_raw > 700:
    #     prediction = 1
    #     probability = 0.85
    # else:
    #     prediction = 0
    #     probability = 0.15
    # return f"Your Income is {income_raw} And your Credit Score is {credit_score_raw}. /n Prediction : {prediction}"
  
    X = np.array([[income_raw, credit_score_raw]])
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]
    return render_template('result.html', income = income_raw, credit_score = credit_score_raw, prediction = prediction, probability = probability)
if __name__ == '__main__':
    app.run(debug = True)