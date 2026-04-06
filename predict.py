print("程序运行")
import pickle

print("1. 开始加载模型")

# ===== 1. 加载模型 =====
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

print("2. 模型加载完成")


# ===== 2. 定义预测函数 =====
def predict(text):
    X = vectorizer.transform([text])
    prob = model.predict_proba(X)[0][1]
    return prob


# ===== 3. 测试 =====
if __name__ == "__main__":
    test_text = "This article is written by AI."
    
    result = predict(test_text)
    
    print("输入文本:", test_text)
    print("AI概率:", result)

    if result > 0.5:
        print("判断：AI生成")
    else:
        print("判断：人类写的")