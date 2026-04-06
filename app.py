from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# ===== 1. 加载模型 =====
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


# ===== 2. 定义预测函数 =====
def predict(text):
    X = vectorizer.transform([text])
    prob = model.predict_proba(X)[0][1]
    return prob


# ===== 3. API接口 =====
@app.route("/")
def home():
    return "Server is running"
    
@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.json
    text = data.get("text", "")

    prob = predict(text)

    return jsonify({
        "input": text,
        "ai_probability": prob,
        "result": "AI" if prob > 0.5 else "Human"
    })


# ===== 4. 启动服务 =====
if __name__ == "__main__":
    app.run(debug=True)